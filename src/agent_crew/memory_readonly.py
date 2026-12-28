"""Open a live SQLite store without writing it or its sidecars (#1493).

``mode=ro`` and ``query_only`` guard SQL, not the file lifecycle: SQLite still
creates a missing ``-wal``/``-shm``, and truncates an index nobody is attached
to. ``immutable`` creates nothing but ignores the log. Which one is right
depends on files a writer may add or remove at any moment, so looking first and
opening afterwards proves nothing.

Here the look and the read happen under a *pin*: a shared lock on the bytes
SQLite itself locks (``os_unix.c``), held from before the first look until after
the connection closes. SQLite deletes a log or its index, or changes the journal
mode, only under the exclusive form of that lock. So, while pinned, a sidecar
can appear but never disappear, which leaves four cases:

* rollback journal: an ordinary ``mode=ro`` read; it cannot turn into WAL.
* log and index in use by a live connection: ``mode=ro``. The attachment is
  pinned too, so SQLite joins the index instead of truncating it.
* no index and no log content: ``immutable``, then *sealed* on close. Every WAL
  connection creates the index before it can change anything, so an index that
  is still absent proves nobody wrote; one that appeared voids the read.
* anything else (a crashed writer's leftovers, a log without its index): refused.

A refusal, on open or on close, is :class:`MemoryReadUnproven`. It is a
``sqlite3.OperationalError``, so ranked retrieval degrades to its typed PARTIAL.

The pin is a normal reader to other connections. A WAL writer is never blocked;
if it is the last to close, it leaves its sidecars for the next writer, as it
does beside any open reader. A rollback writer waits for it to commit.
"""
from __future__ import annotations

import errno
import fcntl
import os
import sqlite3
import struct
import threading
import time
import weakref
from pathlib import Path

# Byte ranges SQLite locks: the database file, then the WAL index.
_PENDING = (0x40000000, 1)
_SHARED = (0x40000002, 510)
_ATTACHED = (128, 1)
_FLOCK = struct.Struct("hhqqi0q")
_INDEX_HEADER = 48  # Two copies, back to back; they differ during an update.
_POLL_SECONDS = .001


class MemoryReadUnproven(sqlite3.OperationalError):
    """The store could not be read both unmodified and current."""


class _Busy(MemoryReadUnproven):
    """Another connection is mid-transition; worth retrying until the timeout."""


class _LockFile:
    """One descriptor per file, shared by every pin of this process.

    Closing any descriptor of a file drops all POSIX locks the process holds on
    it, which would silently unlock a SQLite writer in another thread. So it
    stays open, and the lock is an open-file-description one: independent of
    SQLite's own, yet in conflict with them even inside this process.
    """

    def __init__(self, fd: int):
        self.fd = fd
        self.pins = 0

    def _fcntl(self, command: str, kind: int, span) -> int:
        code = getattr(fcntl, command, None)
        if code is None:
            raise MemoryReadUnproven("this platform has no open-file-description locks")
        flock = _FLOCK.pack(kind, os.SEEK_SET, *span, 0)
        return _FLOCK.unpack(fcntl.fcntl(self.fd, code, flock))[0]

    def held(self, wanted: int, span) -> bool:
        """Whether somebody else's lock conflicts with ``wanted``."""
        return self._fcntl("F_OFD_GETLK", wanted, span) != fcntl.F_UNLCK

    def pin(self, span) -> None:
        self.pins += 1  # Counted first: a finalizer running here must not unlock.
        if self.pins > 1:
            return
        try:
            self._fcntl("F_OFD_SETLK", fcntl.F_RDLCK, span)
        except BaseException as exc:
            self.pins -= 1
            if isinstance(exc, OSError) and exc.errno in (errno.EAGAIN, errno.EACCES):
                raise _Busy("the store is locked exclusively") from exc
            raise

    def unpin(self, span) -> None:
        self.pins -= 1
        if not self.pins:
            self._fcntl("F_OFD_SETLK", fcntl.F_UNLCK, span)


_FILES: dict[tuple[int, int, int], _LockFile] = {}
_GUARD = threading.RLock()  # Reentrant: a finalizer may run while it is held.


def _identity(path: str) -> tuple[int, int]:
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino


def _lock_file(path: str) -> _LockFile:
    # Keyed by process: a forked child shares the parent's lock description.
    key = (os.getpid(), *_identity(path))
    if key not in _FILES:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        stat = os.fstat(fd)
        key = (os.getpid(), stat.st_dev, stat.st_ino)
        # Lost a race with a replacement of the file: keep both descriptors.
        _FILES.setdefault(key, _LockFile(fd))
    return _FILES[key]


def _drop_deleted_indexes() -> None:
    """Every WAL lifecycle makes a new index; nobody can hold locks on a deleted one."""
    for key, file in list(_FILES.items()):
        if (key[0] == os.getpid() and isinstance(file, _IndexFile) and not file.pins
                and not os.fstat(file.fd).st_nlink):
            del _FILES[key]
            os.close(file.fd)


class _IndexFile(_LockFile):
    def ready(self) -> bool:
        """An index SQLite will join as it is, without rebuilding it."""
        header = os.pread(self.fd, 2 * _INDEX_HEADER, 0)
        return (len(header) == 2 * _INDEX_HEADER and header[12] != 0
                and header[:_INDEX_HEADER] == header[_INDEX_HEADER:])


def _index_file(path: str) -> _IndexFile:
    _drop_deleted_indexes()
    key = (os.getpid(), *_identity(path))
    if key not in _FILES:
        # No replacement race here: the caller's pin keeps the index in place.
        _FILES[key] = _IndexFile(os.open(path, os.O_RDONLY | os.O_CLOEXEC))
    return _FILES[key]


def _size(path: str):
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return None


class _Pin:
    """Holds the store's file lifecycle still, and knows how to read it."""

    def __init__(self, path: str):
        self.path = path
        self.locks: list[tuple[_LockFile, tuple[int, int]]] = []
        self.sealed = False
        with _GUARD:
            try:
                self._take()
            except BaseException:
                self.release()
                raise

    def _hold(self, file: _LockFile, span) -> None:
        file.pin(span)
        self.locks.append((file, span))

    def _take(self) -> None:
        store = _lock_file(self.path)
        if store.held(fcntl.F_RDLCK, _PENDING):
            raise _Busy("a writer is waiting for readers to leave")  # Do not starve it.
        self._hold(store, _SHARED)
        self.identity = (os.fstat(store.fd).st_dev, os.fstat(store.fd).st_ino)
        self._same_file()
        log, index = _size(self.path + "-wal"), _size(self.path + "-shm")
        if os.pread(store.fd, 2, 18) != b"\x02\x02":
            if log is not None:
                raise MemoryReadUnproven("a log lies beside a store that is not in WAL mode")
            return
        if index is None:
            if log:
                raise MemoryReadUnproven("WAL index is missing; reading would create it")
            self.sealed = True
            return
        if log is None:
            raise MemoryReadUnproven("WAL log is missing; reading would create it")
        attachment = _index_file(self.path + "-shm")
        # Only join an attachment that exists. Pinning one that does not would
        # make the next writer trust a stale index instead of recovering it.
        if not attachment.pins and not attachment.held(fcntl.F_WRLCK, _ATTACHED):
            raise MemoryReadUnproven("WAL index is not in use; reading would rebuild it")
        self._hold(attachment, _ATTACHED)
        if not attachment.ready():
            raise _Busy("WAL index is being updated")

    @property
    def uri(self) -> str:
        return Path(self.path).as_uri() + "?mode=ro" + ("&immutable=1" if self.sealed else "")

    def _same_file(self) -> None:
        if _identity(self.path) != self.identity:
            raise MemoryReadUnproven("the store file was replaced")

    def verify(self) -> None:
        """Raise unless everything read under this pin was the current store."""
        try:
            self._same_file()
            if self.sealed and (_size(self.path + "-shm") is not None
                                or _size(self.path + "-wal")):
                raise MemoryReadUnproven("a writer opened the store during the read")
        except OSError as exc:
            raise MemoryReadUnproven(f"the store file is gone: {exc}") from exc

    def release(self) -> None:
        with _GUARD:
            while self.locks:
                file, span = self.locks.pop()
                file.unpin(span)


class _PinnedConnection(sqlite3.Connection):
    """Closing proves the read, so results used after ``closing()`` are proven."""
    _pin = None

    def close(self) -> None:
        pin, self._pin = self._pin, None
        try:
            super().close()
            if pin is not None:
                pin.verify()
        finally:
            if pin is not None:
                pin.release()


def _pin(path: str, timeout: float) -> _Pin:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return _Pin(path)
        except _Busy:
            if time.monotonic() >= deadline:
                raise
        except OSError as exc:
            raise MemoryReadUnproven(f"unable to open the store: {exc}") from exc
        time.sleep(_POLL_SECONDS)


def connect_read_only(path: str, *, timeout: float = 5.0, **kwargs) -> sqlite3.Connection:
    """A connection that reads ``path`` as it is now and changes no file.

    Keep it short-lived, and use the rows only once ``close()`` has returned.
    """
    pin = _pin(str(Path(path).resolve()), timeout)
    try:
        kwargs.update(uri=True, factory=_PinnedConnection)
        db = sqlite3.connect(pin.uri, timeout=timeout, **kwargs)
        db._pin = pin
        weakref.finalize(db, pin.release)  # A connection dropped without close().
    except BaseException:
        pin.release()
        raise
    try:
        db.execute("PRAGMA query_only=ON")
    except BaseException:
        db.close()
        raise
    return db
