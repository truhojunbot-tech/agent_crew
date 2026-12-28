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

* rollback journal: the pinned file alone is the store; it cannot turn into WAL.
* no index and no log content: the pinned file alone, then *sealed* on close.
  Every WAL connection creates the index before it can change anything, so an
  index that is still absent proves nobody wrote; one that appeared voids the read.
* log and index in use by a live connection: ``mode=ro`` on hard links to the
  pinned files. The attachment is pinned too, so SQLite joins the index instead
  of truncating it.
* anything else (a crashed writer's leftovers, a log without its index): refused.

SQLite never opens the store's own name: that may lead to another file by the
time it does, and SQLite would then create that file's sidecars. It cannot be
handed a descriptor either (it resolves ``/proc/self/fd/N`` back to the name and
opens with ``O_NOFOLLOW``). So "the pinned file alone" is a private mapping of the
descriptor, read as an in-memory database (``sqlite3_deserialize``). A live log
needs names, so the three pinned descriptors are hard-linked into a private
directory beside the store (see :class:`_Links`): whatever happens to the
original names, those links are the pinned files. Where either is unavailable the
read is refused before SQLite opens anything.

A refusal, on open or on close, is :class:`MemoryReadUnproven`. It is a
``sqlite3.OperationalError``, so ranked retrieval degrades to its typed PARTIAL.

The pin is a normal reader to other connections. A WAL writer is never blocked;
if it is the last to close, it leaves its sidecars for the next writer, as it
does beside any open reader. A rollback writer waits for it to commit.

SQLite shares one WAL index per process and removes it by the name it was first
opened under. If that was one of our links, a writer that joined it in this process
and is the last to close leaves the ``-shm`` behind. Nothing is lost: reads are
refused until the next writer, which rebuilds it.
"""
from __future__ import annotations

import _sqlite3
import ctypes
import errno
import fcntl
import mmap
import os
import shutil
import sqlite3
import struct
import tempfile
import threading
import time
import weakref
from pathlib import Path

# Byte ranges SQLite locks: the database file, then the WAL index.
_PENDING = (0x40000000, 1)
_RESERVED = (0x40000001, 1)
_SHARED = (0x40000002, 510)
_ATTACHED = (128, 1)
_FLOCK = struct.Struct("hhqqi0q")
_INDEX_HEADER = 48  # Two copies, back to back; they differ during an update.
_POLL_SECONDS = .001
_STALE_LINKS_SECONDS = 60


class MemoryReadUnproven(sqlite3.OperationalError):
    """The store could not be read both unmodified and current."""


class _Busy(MemoryReadUnproven):
    """Another connection is mid-transition; worth retrying until the timeout."""


class _LockFile:
    """One descriptor per file, shared by every pin of this process.

    Closing any descriptor of a file drops all POSIX locks the process holds on
    it, which would silently unlock a SQLite writer in another thread. So it
    stays open while the file has any name (see :func:`_retire`), and the lock
    is an open-file-description one: independent of SQLite's own, yet in conflict
    with them even inside this process.
    """

    def __init__(self, fd: int):
        self.fd = fd
        self.fds = [fd]  # More than one only after a lost race in _lock_file.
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


def _identity(file: str | int) -> tuple[int, int]:
    stat = os.stat(file)
    return stat.st_dev, stat.st_ino


def _descriptors(identity: tuple[int, int]):
    """How many descriptors of this process refer to that file; None if unknown."""
    count = 0
    try:
        for name in os.listdir("/proc/self/fd"):
            try:
                count += _identity(f"/proc/self/fd/{name}") == identity
            except FileNotFoundError:
                pass  # Closed since the listing, or the listing's own.
    except OSError:
        return None
    return count


def _retire() -> None:
    """Close unpinned files that have no name left, so replacements do not pile up.

    Counting descriptors alone cannot make the close safe: a connection could open
    the file, and lock it, right after the count. Without a name nothing can open it
    any more, so the count, taken afterwards, can only fall. A connection that is
    already there keeps ours open too, because the close would drop its locks. A
    replaced file that still has a name (moved aside, linked elsewhere) stays cached.
    """
    for key, file in list(_FILES.items()):
        if key[0] != os.getpid() or file.pins or os.fstat(file.fd).st_nlink:
            continue
        if _descriptors(key[1:]) == len(file.fds):
            del _FILES[key]
            for fd in file.fds:
                os.close(fd)


def _lock_file(path: str, kind=_LockFile) -> _LockFile:
    _retire()
    # Keyed by process: a forked child shares the parent's lock description.
    key = (os.getpid(), *_identity(path))
    if key not in _FILES:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        key = (os.getpid(), *_identity(fd))
        if key in _FILES:  # The path was swapped back to a file already cached.
            _FILES[key].fds.append(fd)
        else:
            _FILES[key] = kind(fd)
    return _FILES[key]


class _IndexFile(_LockFile):
    def ready(self) -> bool:
        """An index SQLite will join as it is, without rebuilding it."""
        header = os.pread(self.fd, 2 * _INDEX_HEADER, 0)
        return (len(header) == 2 * _INDEX_HEADER and header[12] != 0
                and header[:_INDEX_HEADER] == header[_INDEX_HEADER:])


def _size(path: str):
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return None


def _library(path=None) -> ctypes.CDLL:
    return ctypes.CDLL(path, use_errno=True)


_ON_OPEN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
_READONLY_IMAGE = 4  # SQLITE_DESERIALIZE_READONLY


class _Image:
    """The bytes behind a descriptor, as SQLite's in-memory form of a database.

    Not ``mmap.mmap``: that duplicates the descriptor, and closing the duplicate
    would drop the process's locks on the file (see :class:`_LockFile`).
    """

    def __init__(self, fd: int):
        self.size, self.address = os.fstat(fd).st_size, None
        if not self.size:
            return  # An empty file is an empty database.
        self._libc = _library()
        self._libc.mmap.restype = ctypes.c_void_p
        self._libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        address = self._libc.mmap(None, self.size, mmap.PROT_READ | mmap.PROT_WRITE,
                                  mmap.MAP_PRIVATE, fd, 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "cannot map the store")
        self.address = address
        # In memory there is no WAL mode. Private: the file keeps its own header.
        if self.size > 20 and ctypes.string_at(address + 18, 2) == b"\x02\x02":
            ctypes.memmove(address + 18, b"\x01\x01", 2)

    def attach(self, handle: int) -> None:
        if self.address is None:
            return
        load = _library(_sqlite3.__file__).sqlite3_deserialize
        load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p,
                         ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        code = load(handle, b"main", self.address, self.size, self.size, _READONLY_IMAGE)
        if code:
            raise MemoryReadUnproven(f"SQLite refused the pinned store (error {code})")

    def free(self) -> None:
        address, self.address = self.address, None
        if address is not None:
            self._libc.munmap(address, self.size)


class _Links:
    """Private names for the pinned store, log and index.

    The directory is beside the store because hard links cannot cross file systems.
    Its lock tells a directory in use from one left by a killed process; a later
    read removes the latter.
    """

    def __init__(self, path: str, store: int, log: int, index: int):
        parent, name = os.path.split(path)
        prefix = f".{name}.read-only-"
        self._sweep(parent, prefix)
        self.directory = tempfile.mkdtemp(prefix=prefix, dir=parent)
        self.fd = None
        try:
            self.fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for fd, suffix in ((store, ""), (log, "-wal"), (index, "-shm")):
                # linkat(AT_SYMLINK_FOLLOW): links the open file itself, not its name.
                os.link(f"/proc/self/fd/{fd}", "store" + suffix,
                        dst_dir_fd=self.fd, follow_symlinks=True)
        except BaseException as exc:
            self.remove()
            if isinstance(exc, (OSError, NotImplementedError)):
                raise MemoryReadUnproven(f"cannot link the pinned store: {exc}") from exc
            raise
        self.store = os.path.join(self.directory, "store")

    @staticmethod
    def _sweep(parent: str, prefix: str) -> None:
        for name in os.listdir(parent):
            if not name.startswith(prefix):
                continue
            try:
                fd = os.open(os.path.join(parent, name),
                             os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                # The age spares one that was just made and is about to be locked.
                if time.time() - os.fstat(fd).st_mtime > _STALE_LINKS_SECONDS:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    shutil.rmtree(os.path.join(parent, name), ignore_errors=True)
            except OSError:
                pass  # In use.
            finally:
                os.close(fd)

    def remove(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
        fd, self.fd = self.fd, None
        if fd is not None:
            os.close(fd)


def _starts_nonzero(path: str) -> bool:
    """SQLite's own test for a journal that still counts."""
    try:
        with open(path, "rb") as file:
            return file.read(1) not in (b"", b"\0")
    except FileNotFoundError:
        return False


class _Pin:
    """Holds the store's file lifecycle still, and knows how to read it."""

    def __init__(self, path: str):
        self.path = path
        self.locks: list[tuple[_LockFile, tuple[int, int]]] = []
        self.sealed = False
        self.image = None
        self.links = None
        self.names: dict[str, tuple[int, int]] = {}  # What each name must still lead to.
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
        self.names[self.path] = _identity(store.fd)
        self.same_files()
        log, index = _size(self.path + "-wal"), _size(self.path + "-shm")
        if os.pread(store.fd, 2, 18) != b"\x02\x02":
            if log is not None:
                raise MemoryReadUnproven("a log lies beside a store that is not in WAL mode")
            self._alone(store)
            return
        if index is None:
            if log:
                raise MemoryReadUnproven("WAL index is missing; reading would create it")
            self.sealed = True
            self._alone(store)
            return
        if log is None:
            raise MemoryReadUnproven("WAL log is missing; reading would create it")
        attachment = _lock_file(self.path + "-shm", _IndexFile)
        # Only join an attachment that exists. Pinning one that does not would
        # make the next writer trust a stale index instead of recovering it.
        if not attachment.pins and not attachment.held(fcntl.F_WRLCK, _ATTACHED):
            raise MemoryReadUnproven("WAL index is not in use; reading would rebuild it")
        self._hold(attachment, _ATTACHED)
        if not attachment.ready():
            raise _Busy("WAL index is being updated")
        self._no_crashed_journal(store)
        # SQLite never locks the log, so this descriptor may be closed again.
        log_fd = os.open(self.path + "-wal", os.O_RDONLY | os.O_CLOEXEC)
        try:
            self.names[self.path + "-wal"] = _identity(log_fd)
            self.names[self.path + "-shm"] = _identity(attachment.fd)
            self.same_files()  # The three were opened one by one: they belong together.
            self.links = _Links(self.path, store.fd, log_fd, attachment.fd)
        finally:
            os.close(log_fd)

    def _alone(self, store: _LockFile) -> None:
        """Read the pinned descriptor by itself."""
        self._no_crashed_journal(store)
        self.image = _Image(store.fd)

    def _no_crashed_journal(self, store: _LockFile) -> None:
        journal = self.path + "-journal"
        # A live writer's journal is harmless: it cannot touch the file while pinned.
        if (_starts_nonzero(journal) and not store.held(fcntl.F_RDLCK, _RESERVED)
                and _starts_nonzero(journal)):
            raise MemoryReadUnproven("a crashed writer's journal must be rolled back first")

    def same_files(self) -> None:
        for name, identity in self.names.items():
            if _identity(name) != identity:
                raise MemoryReadUnproven(f"{os.path.basename(name)} was replaced")

    def verify(self) -> None:
        """Raise unless everything read under this pin was the current store."""
        try:
            self.same_files()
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
            if self.image is not None:
                self.image.free()
            if self.links is not None:
                self.links.remove()
                self.links = None


class _HandleOfNextOpen:
    """Learn the ``sqlite3*`` this thread opens, through SQLite's public hook.

    Other threads' connections may run the hook too, even just after it was
    removed; so it lives as long as the module and only notes its own thread's.
    """
    _thread = threading.local()
    _users = 0

    @_ON_OPEN
    def _opened(handle, _error, _api):
        handles = getattr(_HandleOfNextOpen._thread, "handles", None)
        if handles is not None:
            handles.append(handle)
        return 0

    def __enter__(self):
        library = _library(_sqlite3.__file__)
        self._add, self._cancel = library.sqlite3_auto_extension, library.sqlite3_cancel_auto_extension
        with _GUARD:
            self._add(self._opened)  # Registering twice is the same as once.
            _HandleOfNextOpen._users += 1
        self.handles = self._thread.handles = []
        return self

    def __exit__(self, *_exc):
        self._thread.handles = None
        with _GUARD:
            _HandleOfNextOpen._users -= 1
            if not _HandleOfNextOpen._users:
                self._cancel(self._opened)


class _PinnedConnection(sqlite3.Connection):
    """Closing proves the read, so results used after ``closing()`` are proven."""
    _pin = None

    def __init__(self, pin: _Pin, *args, **kwargs):
        if pin.image is None:
            super().__init__(*args, **kwargs)
        else:
            try:
                with _HandleOfNextOpen() as opened:
                    super().__init__(*args, **kwargs)
                if len(opened.handles) != 1:
                    raise MemoryReadUnproven("SQLite did not report its connection")
                pin.image.attach(opened.handles[0])
            except AttributeError as exc:
                raise MemoryReadUnproven(f"SQLite cannot read a descriptor: {exc}") from exc
        self._pin = pin
        # For a connection dropped without close(). Not at exit: it may be in use.
        weakref.finalize(self, pin.release).atexit = False

    def close(self) -> None:
        super().close()  # If this raises, the connection is open and needs its pin.
        pin, self._pin = self._pin, None
        if pin is not None:
            try:
                pin.verify()
            finally:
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
    """A connection that reads ``path`` as it is now and changes none of its files.

    Keep it short-lived, and use the rows only once ``close()`` has returned.
    """
    pin = _pin(str(Path(path).resolve()), timeout)
    try:
        kwargs.update(uri=True, timeout=timeout,
                      factory=lambda *a, **k: _PinnedConnection(pin, *a, **k))
        if pin.links is not None:
            uri = Path(pin.links.store).as_uri() + "?mode=ro"
            db = sqlite3.connect(uri, **kwargs)
        else:
            db = sqlite3.connect(":memory:", **kwargs)
    except OSError as exc:
        pin.release()
        raise MemoryReadUnproven(f"unable to open the store: {exc}") from exc
    except BaseException:
        pin.release()
        raise
    try:
        db.execute("PRAGMA query_only=ON")
    except BaseException:
        db.close()
        raise
    return db
