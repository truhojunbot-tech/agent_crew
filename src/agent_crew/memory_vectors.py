"""Local producer authority and persistent serving lease for ADR-001 vectors.

SQL vector rows are caches, not publication grants. An admission belongs only to
one held lease and one model binding; every new owner starts with none.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass, replace, asdict
from enum import Enum
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import weakref


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class StorageRole(str, Enum):
    WORKER = 'WORKER'
    SERVING = 'SERVING'


@dataclass(frozen=True)
class ProducerContract:
    model_id: str
    model_file_sha256: str
    tokenizer_sha256: str
    query_prefix: str = ''
    passage_prefix: str = ''
    schema_version: int = 1
    pooling: str = 'attention_mask_mean'
    normalization: str = 'l2_unit'
    max_tokens: int = 256

    @property
    def id(self):
        return sha(json.dumps(asdict(self), sort_keys=True, separators=(',', ':'), ensure_ascii=False))


@dataclass(frozen=True)
class ServingModel:
    model_id: str = ''
    dimension: int | None = None
    contract_id: str = ''
    query_prefix: str = ''
    passage_prefix: str = ''
    state: str = 'UNKNOWN'
    epoch: int = 0
    binding: int = 0

    @property
    def is_known(self):
        return (self.state == 'KNOWN' and bool(self.model_id and self.contract_id)
                and type(self.dimension) is int and self.dimension > 0 and self.epoch >= 1)


@dataclass(frozen=True)
class ProducedVector:
    producer_kind: str
    model_id: str
    contract_id: str
    actual_prefix: str
    actual_input_sha: str
    vector: object


def decode(blob):
    try:
        if isinstance(blob, (bytes, bytearray, memoryview)):
            result = array('f')
            result.frombytes(bytes(blob))
        else:
            result = array('f', blob)
        norm = sum(x*x for x in result)
        return result if result and math.isfinite(norm) and norm > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def usable_vector(row, model, expected_sha):
    """Pure byte/identity predicate; never observes dimension authority."""
    try:
        vector = decode(row['vec'])
        return (model.is_known and row['model_id'] == model.model_id
                and row['producer_contract_id'] == model.contract_id
                and row['content_sha'] == expected_sha and vector is not None
                and len(vector) == model.dimension)
    except (KeyError, IndexError, TypeError):
        # Legacy/read-only schema has no producer contract and is never trusted.
        return False



class ModelRegistry:
    def __init__(self, embedder):
        self._lock = threading.RLock()
        dims = []
        for name in ('dimension', 'embedding_dim', 'dim'):
            value = getattr(embedder, name, None)
            if value is not None:
                dims.append(value)
        outputs = embedder.session.get_outputs()
        shape = outputs[0].shape if outputs else None
        if shape and len(shape) == 3 and type(shape[-1]) is int:
            dims.append(shape[-1])
        valid = {d for d in dims if type(d) is int and d > 0}
        invalid = any(type(d) is not int or d <= 0 for d in dims)
        state = 'CONFLICT' if len(valid) > 1 or (invalid and valid) else 'KNOWN' if valid else 'UNKNOWN'
        c = embedder.contract
        self.model = ServingModel(embedder.model_id, next(iter(valid)) if state == 'KNOWN' else None,
                                  c.id, c.query_prefix, c.passage_prefix, state, 1)

    def observe(self, output):
        if isinstance(output, (bytes, bytearray, memoryview)):
            raise ValueError('STORED_BLOB_FORBIDDEN')
        vector = decode(output)
        with self._lock:
            m = self.model
            if m.state == 'CONFLICT':
                return m
            if vector is not None:
                if m.is_known and len(vector) != m.dimension:
                    self.model = replace(m, dimension=None, state='CONFLICT', epoch=m.epoch + 1)
                elif m.state == 'UNKNOWN':
                    self.model = replace(m, dimension=len(vector), state='KNOWN', epoch=m.epoch + 1)
            return self.model


_REGISTRIES = weakref.WeakKeyDictionary()
_REGISTRY_LOCK = threading.Lock()


def registry_for(embedder):
    if type(embedder) is not OnnxMiniLMEmbedder:
        return None
    with _REGISTRY_LOCK:
        if embedder not in _REGISTRIES:
            _REGISTRIES[embedder] = ModelRegistry(embedder)
        return _REGISTRIES[embedder]


class OnnxMiniLMEmbedder:
    """The single local single/batch inference implementation."""
    def __init__(self, model_path, tokenizer_path, model_id):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model_path, tokenizer_path = Path(model_path), Path(tokenizer_path)
        # Verify the bytes before and after loading, including external weights.
        paths = [model_path]
        # Keep optional model-format tooling outside the portable runtime.
        # The configured_embedder boundary handles missing optional dependencies.
        from importlib import import_module
        artifacts = import_module('agent_crew_optional.onnx_artifacts')
        paths.extend(artifacts.external_weight_paths(model_path))
        paths = list(dict.fromkeys(paths))
        def hashes():
            model_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
            model_hash = model_hashes[0] if len(paths) == 1 else sha(''.join(model_hashes))
            return model_hash, hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        before = hashes()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if hashes() != before:
            raise ValueError('producer files changed during load')
        self.model_id = model_id
        e5 = model_id == 'intfloat/multilingual-e5-small'
        self.contract = ProducerContract(model_id, *before, 'query: ' if e5 else '',
                                         'passage: ' if e5 else '')
        self.timings_ms = []

    def _embed_batch(self, texts, kind='passage'):
        import numpy as np
        if not texts:
            return []
        prefix = self.contract.query_prefix if kind == 'query' else self.contract.passage_prefix
        encoded = [self.tokenizer.encode(prefix + text) for text in texts]
        width = min(256, max(len(e.ids) for e in encoded))
        ids = np.zeros((len(encoded), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, e in enumerate(encoded):
            length = min(width, len(e.ids))
            ids[i, :length] = e.ids[:length]
            mask[i, :length] = e.attention_mask[:length]
        feeds = {m.name: mask if 'mask' in m.name else np.zeros_like(ids)
                 if 'token_type' in m.name else ids for m in self.session.get_inputs()}
        started = time.perf_counter()
        output = self.session.run(None, feeds)[0]
        if output.ndim != 3 or output.shape[:2] != ids.shape or not mask.sum(axis=1).all():
            raise ValueError('invalid token-pooling output/mask')
        vectors = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError('unusable local output')
        vectors = (vectors / norms).astype(np.float32)
        registry = registry_for(self)
        for vector in vectors:
            registry.observe(vector)
        self.timings_ms.append((time.perf_counter() - started) * 1000)
        return vectors

    def embed_kind(self, text, kind):
        return self._embed_batch([text], kind)[0]

    def __call__(self, text):
        return self.embed_kind(text, 'passage')

    def embed_many(self, texts):
        return self._embed_batch(texts)

    def produce(self, text, kind='passage'):
        prefix = self.contract.query_prefix if kind == 'query' else self.contract.passage_prefix
        return ProducedVector('ONNX', self.model_id, self.contract.id, prefix,
                              sha(prefix + text), self.embed_kind(text, kind))


class EndpointEmbedder:
    """Configuration sentinel: endpoint identity is deliberately unproven."""
    def __init__(self, endpoint, model_id='', **kwargs):
        self.endpoint, self.model_id = endpoint, model_id

    def __call__(self, text):
        raise ValueError('ENDPOINT_UNPROVEN')


class ServingLease:
    """Persistent flock with short lifetime pins; no PID or age reclamation."""
    def __init__(self, path):
        self.path = os.path.realpath(path) + '.ingest_owner.lock'
        self.pid = os.getpid()
        self.fd = None
        self.inode = None
        self.closing = False
        self.revoked = False
        self.active = 0
        self.condition = threading.Condition()
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            s = os.fstat(fd)
            self.inode = (s.st_dev, s.st_ino)
            self.fd = fd
            if not self.valid():
                self.close()
        except (BlockingIOError, OSError):
            os.close(fd)
        ref = weakref.ref(self)
        def child():
            lease = ref()
            if lease is not None:
                # Close, never LOCK_UN: fork shares the parent's description.
                if lease.fd is not None:
                    os.close(lease.fd)
                lease.fd = None
                lease.revoked = True
                lease.active = 0
                lease.condition = threading.Condition()
        os.register_at_fork(after_in_child=child)

    def valid(self):
        if self.pid != os.getpid() or self.fd is None or self.closing or self.revoked:
            return False
        try:
            held, path = os.fstat(self.fd), os.stat(self.path)
            valid = self.inode == (held.st_dev, held.st_ino) == (path.st_dev, path.st_ino)
        except OSError:
            valid = False
        if not valid:
            self.revoked = True
        return valid

    @contextmanager
    def pin(self, deadline=None, *, clock=None):
        now = clock or time.monotonic
        timeout = max(0, deadline - now()) if deadline is not None else .05
        acquired = self.condition.acquire(timeout=timeout)
        issued = False
        if acquired:
            try:
                if self.fd is not None and not self.closing and not self.revoked and self.pid == os.getpid():
                    self.active += 1
                    issued = True
            finally:
                self.condition.release()
        try:
            yield self if issued and self.valid() else None
        finally:
            if issued:
                with self.condition:
                    self.active -= 1
                    self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closing = True
            while self.active:
                self.condition.wait()
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None


def vector_targets_for_row(layer, raw, body, model):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        value = None
    gloss = value.get('gloss_en') if isinstance(value, dict) else None
    gloss = gloss.strip() if isinstance(gloss, str) else ''
    primary = value.get('text') if gloss and isinstance(value.get('text'), str) else body
    targets = [('adr001_vec', primary)]
    if gloss:
        targets.append(('adr001_vec_gloss', gloss))
    return [(table, text, sha(model.passage_prefix + text)) for table, text in targets]


def ensure_vector_schema(db):
    db.execute('CREATE TABLE IF NOT EXISTS adr001_vec '
               '(rowid INTEGER PRIMARY KEY,model_id TEXT,content_sha TEXT,vec BLOB)')
    db.execute('CREATE TABLE IF NOT EXISTS adr001_vec_gloss '
               '(rowid INTEGER PRIMARY KEY,model_id TEXT,content_sha TEXT,vec BLOB)')
    if 'producer_contract_id' not in {r[1] for r in db.execute('PRAGMA table_info(adr001_vec)')}:
        db.execute("ALTER TABLE adr001_vec ADD COLUMN producer_contract_id TEXT NOT NULL DEFAULT ''")
    if 'producer_contract_id' not in {r[1] for r in db.execute('PRAGMA table_info(adr001_vec_gloss)')}:
        db.execute("ALTER TABLE adr001_vec_gloss ADD COLUMN producer_contract_id TEXT NOT NULL DEFAULT ''")
    db.execute('''CREATE TABLE IF NOT EXISTS adr001_vec_staging (
        row_key TEXT NOT NULL,value_sha256 TEXT NOT NULL,contract_id TEXT NOT NULL,
        worker_run_id TEXT NOT NULL,layer TEXT NOT NULL,key TEXT NOT NULL,scope TEXT NOT NULL,
        model_id TEXT NOT NULL,primary_sha TEXT,primary_vec BLOB,gloss_sha TEXT,gloss_vec BLOB,
        payload_bytes INTEGER NOT NULL,staged_at REAL NOT NULL,expires_at REAL NOT NULL,
        PRIMARY KEY(row_key,value_sha256,contract_id,worker_run_id),
        CHECK(contract_id<>'' AND worker_run_id<>''),
        CHECK((primary_sha IS NULL)=(primary_vec IS NULL)),
        CHECK((gloss_sha IS NULL)=(gloss_vec IS NULL)),
        CHECK(primary_sha IS NOT NULL OR gloss_sha IS NOT NULL))''')
    db.execute('CREATE INDEX IF NOT EXISTS adr001_staging_contract '
               'ON adr001_vec_staging(contract_id,expires_at,staged_at)')
    db.execute('CREATE INDEX IF NOT EXISTS adr001_staging_expiry '
               'ON adr001_vec_staging(expires_at,payload_bytes)')


class VectorAuthority:
    """Storage mixin: all mutation is maintenance, never on retrieval threads."""
    def _init_vectors(self, role):
        self.role = StorageRole(role)
        self._lease = None
        self._binding = 0
        self._bound = (self.embedder, self.model_id)
        self._admission = frozenset()
        self._publication = 0
        self._authority_lock = threading.RLock()
        self._maintenance = threading.Lock()
        self._coverage_refresh_lock = threading.Lock()
        self._coverage_cache = None
        self._last_coverage_refresh_monotonic = 0.0
        self._change_lock = threading.Lock()
        self._change_db = None
        self._change_db_inode = None
        self._change_db_pid = None
        self._change_epoch = 0
        self._idle_ingest_marker = None
        self._maintenance_idle_marker = None
        self._backfill_in_progress = False
        self._backfill_cursor = None
        self._last_backfill_rowid = None
        self._last_backfill_eof = True
        self._last_ingest = {}
        self._last_stage = {}
        self._local = threading.local()
        self._retrieve_slot = threading.BoundedSemaphore(4)
        self.staging_row_cap = int(os.getenv('AGENT_CREW_MEMORY_STAGING_MAX_ROWS', '50000'))
        self.staging_byte_cap = int(os.getenv('AGENT_CREW_MEMORY_STAGING_MAX_BYTES', str(128*1024*1024)))
        self.staging_ttl = float(os.getenv('AGENT_CREW_MEMORY_STAGING_TTL_SECONDS', '86400'))
        self._lease = ServingLease(self.path) if self.role == StorageRole.SERVING else None

    def _close_change_db_locked(self):
        import sqlite3
        if self._change_db is not None and self._change_db_pid == os.getpid():
            try:
                self._change_db.close()
            except sqlite3.Error:
                pass
        self._change_db = None
        self._change_db_inode = None
        self._change_db_pid = None

    def _db_change_token(self):
        """Cheap O(1) DB mutation token via PRAGMA data_version on a persistent RO handle."""
        import sqlite3
        pid = os.getpid()
        with self._change_lock:
            try:
                st = os.stat(self.path)
                inode = (st.st_dev, st.st_ino)
            except OSError:
                self._close_change_db_locked()
                return None
            if (self._change_db is None or self._change_db_inode != inode
                    or self._change_db_pid != pid):
                self._close_change_db_locked()
                try:
                    uri = Path(self.path).resolve().as_uri() + '?mode=ro'
                    self._change_db = sqlite3.connect(
                        uri, uri=True, timeout=.05, check_same_thread=False)
                    self._change_db_inode = inode
                    self._change_db_pid = pid
                    self._change_epoch += 1
                except sqlite3.Error:
                    self._change_db = None
                    return None
            try:
                version = self._change_db.execute('PRAGMA data_version').fetchone()[0]
            except sqlite3.Error:
                self._close_change_db_locked()
                return None
            return (self._change_epoch, inode, version)

    def close(self):
        with self._change_lock:
            self._close_change_db_locked()
        if self._lease:
            self._lease.close()

    @property
    def retrieval_model_id(self):
        return self.model_id

    @retrieval_model_id.setter
    def retrieval_model_id(self, value):
        self.model_id = value

    def serving_model(self):
        registry = registry_for(self.embedder)
        if registry:
            with registry._lock:
                model = registry.model
        else:
            model = ServingModel(state='ENDPOINT_UNPROVEN' if self.embedder else 'UNKNOWN')
        with self._authority_lock:
            if self._bound != (self.embedder, self.model_id):
                self._binding += 1
                self._bound = (self.embedder, self.model_id)
                self._admission = frozenset()
                self._publication += 1
            if registry and self.model_id != model.model_id:
                model = replace(model, state='UNKNOWN', dimension=None)
            return replace(model, binding=self._binding)

    def _observe_local_output(self, embedder, output):
        registry = registry_for(embedder)
        if registry:
            registry.observe(output)
        return self.serving_model()

    @contextmanager
    def _vector_pin(self, deadline=None):
        if self.role != StorageRole.SERVING or self._lease is None:
            yield None
        else:
            clock = self._budget_clock().clock if hasattr(self, '_budget_clock') else None
            with self._lease.pin(deadline, clock=clock) as pin:
                yield pin

    def _denial(self, pin, snapshot=None):
        if self.role != StorageRole.SERVING or pin is None or pin is not self._lease or not pin.valid():
            return 'not_serving_owner'
        model = self.serving_model()
        if model.state == 'CONFLICT':
            return 'registry_conflict'
        if model.state == 'ENDPOINT_UNPROVEN':
            return 'ENDPOINT_UNPROVEN'
        if not model.is_known:
            return 'UNKNOWN_DIMENSION' if self.embedder else 'NO_SERVING_MODEL'
        if snapshot is not None and snapshot != self._snapshot(model):
            return 'AUTHORITY_EPOCH_CHANGED'
        return None

    @contextmanager
    def _publication_guard(self, pin, snapshot):
        """Filesystem first, then a short in-memory finalization fence."""
        denial = self._denial(pin, snapshot)
        registry = registry_for(self.embedder)
        if denial or registry is None:
            yield denial or 'NO_SERVING_MODEL'
            return
        with pin.condition, registry._lock:
            with self._authority_lock:
                if pin.closing or pin.revoked or pin.fd is None:
                    denial = 'not_serving_owner'
                elif registry.model.state == 'CONFLICT':
                    denial = 'registry_conflict'
                elif (self._bound != (self.embedder, self.model_id) or
                      (id(self.embedder), replace(registry.model, binding=self._binding),
                       self._publication, self._admission) != snapshot):
                    denial = 'AUTHORITY_EPOCH_CHANGED'
                yield denial

    def _snapshot(self, model=None):
        model = model or self.serving_model()
        with self._authority_lock:
            return (id(self.embedder), model, self._publication, self._admission)

    def _vector_db(self, deadline=None):
        import sqlite3
        now = self._budget_clock().clock if hasattr(self, '_budget_clock') else time.monotonic
        remaining = .05 if deadline is None else max(0, deadline - now())
        db = sqlite3.connect(self.path, timeout=min(.05, remaining))
        db.row_factory = sqlite3.Row
        return db

    def _universe(self, db, rowids=None, *, rowids_only=False):
        from .memory_hybrid import vector_universe_where_sql
        # Admission retention needs identities, not full-corpus payloads.
        projection = 'm.rowid' if rowids_only else 'm.rowid,m.layer,m.key,m.scope,m.value,f.body'
        sql = ('SELECT ' + projection + ' FROM adr001_memory m '
               'JOIN adr001_fts f ON f.rowid=m.rowid WHERE ' + vector_universe_where_sql())
        params = []
        if rowids is not None:
            sql += ' AND m.rowid IN (' + ','.join('?' for _ in rowids) + ')'
            params = list(rowids)
        return db.execute(sql, params).fetchall()

    def _iter_universe_cursor(self, db, *, after_rowid=None):
        """Stream universe rows in primary rowid B-tree order without full-corpus materialization."""
        from .memory_hybrid import vector_universe_where_sql
        where = vector_universe_where_sql()
        if after_rowid is None:
            sql = ('SELECT m.rowid,m.layer,m.key,m.scope,m.value,f.body '
                   'FROM adr001_memory m NOT INDEXED '
                   'CROSS JOIN adr001_fts f ON f.rowid=m.rowid '
                   'WHERE ' + where + ' ORDER BY m.rowid')
            return db.execute(sql)
        sql = ('SELECT m.rowid,m.layer,m.key,m.scope,m.value,f.body '
               'FROM adr001_memory m NOT INDEXED '
               'CROSS JOIN adr001_fts f ON f.rowid=m.rowid '
               'WHERE m.rowid>? AND ' + where + ' ORDER BY m.rowid')
        return db.execute(sql, (after_rowid,))

    @staticmethod
    def _identity(table, rowid, model, digest):
        return table, rowid, model.model_id, digest, model.contract_id

    def _admitted(self, db, row, table, digest, model, admission):
        identity = self._identity(table, row['rowid'], model, digest)
        if identity not in admission:
            return None
        if table == 'adr001_vec':
            cached = db.execute('SELECT * FROM adr001_vec WHERE rowid=?', (row['rowid'],)).fetchone()
        elif table == 'adr001_vec_gloss':
            cached = db.execute('SELECT * FROM adr001_vec_gloss WHERE rowid=?', (row['rowid'],)).fetchone()
        else:
            return None
        if cached and usable_vector(cached, model, digest):
            return decode(cached['vec'])
        return None

    def _stage_batch(self, batch):
        """Count retained payload and incoming data in one serialized transaction."""
        import sqlite3
        from contextlib import closing
        batch = list({tuple(row[:4]): row for row in batch}.values())
        incoming_bytes = sum(row[12] for row in batch)
        stats = dict(status='OK', staged=0, staged_vectors=0, expired_purged=0,
                     retained_rows=None, retained_bytes=None)
        try:
            with closing(self._vector_db()) as db:
                db.execute('BEGIN IMMEDIATE')
                def count():
                    return tuple(db.execute('SELECT count(*),coalesce(sum(payload_bytes),0) '
                                            'FROM adr001_vec_staging').fetchone())
                rows, size = count()
                until = time.perf_counter() + .025
                while (rows + len(batch) > self.staging_row_cap or
                       size + incoming_bytes > self.staging_byte_cap) and time.perf_counter() < until:
                    removed = db.execute('DELETE FROM adr001_vec_staging WHERE rowid IN '
                                         '(SELECT rowid FROM adr001_vec_staging WHERE expires_at<=? LIMIT 512)',
                                         (time.time(),)).rowcount
                    stats['expired_purged'] += removed
                    rows, size = count()
                    if not removed:
                        break
                if rows + len(batch) > self.staging_row_cap or size + incoming_bytes > self.staging_byte_cap:
                    stats['status'] = 'STAGING_FULL'
                else:
                    db.executemany('INSERT OR REPLACE INTO adr001_vec_staging VALUES '
                                   '(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', batch)
                    stats['staged'] = len(batch)
                    stats['staged_vectors'] = sum(int(r[9] is not None) + int(r[11] is not None) for r in batch)
                stats['retained_rows'], stats['retained_bytes'] = count()
                db.commit()
        except sqlite3.OperationalError:
            # Only acknowledged commits contribute mutations. A failed COMMIT
            # can also have an uncertain outcome; do not publish retained totals.
            stats.update(status='LOCKED', staged=0, staged_vectors=0, expired_purged=0,
                         retained_rows=None, retained_bytes=None)
        return stats

    def backfill_vectors(self, *, limit=None, batch_size=32, worker_run_id=None,
                         after_rowid=None, use_cursor=False, **kwargs):
        """Produce bounded durable staging only, even when called by an owner."""
        from contextlib import closing
        import uuid
        import sqlite3
        run = worker_run_id or uuid.uuid4().hex
        model = self.serving_model()
        stats = dict(role=self.role.value, worker_run_id=run, contract_id=model.contract_id,
                     status='OK', staged=0, staged_vectors=0, live_writes=0, finished=None,
                     coverage=None, remaining=None, locked=0, stale=0, unusable=0,
                     expired_purged=0, retained_rows=None, retained_bytes=None)
        self._last_stage = stats
        self._last_backfill_rowid = after_rowid
        self._last_backfill_eof = True
        if not model.is_known:
            if model.state == 'UNKNOWN' and type(self.embedder) is OnnxMiniLMEmbedder:
                self.embedder.embed_kind('probe', 'query')
                model = self.serving_model()
            if not model.is_known:
                stats['status'] = model.state
                return stats
        try:
            with closing(self._vector_db()) as db:
                admission = self._snapshot(model)[3] if self.role == StorageRole.SERVING else None
                source = (self._iter_universe_cursor(db, after_rowid=after_rowid)
                          if (use_cursor or after_rowid is not None) else self._universe(db))
                rows = []
                last_rowid = after_rowid
                hit_limit = False
                try:
                    for r in source:
                        last_rowid = r['rowid']
                        if admission is not None and all(
                            self._admitted(db, r, t, d, model, admission) is not None
                            for t, _, d in vector_targets_for_row(r['layer'], r['value'], r['body'], model)
                        ):
                            continue
                        rows.append(r)
                        if limit is not None and len(rows) >= limit:
                            hit_limit = True
                            break
                finally:
                    if hasattr(source, 'close'):
                        source.close()
                self._last_backfill_rowid = last_rowid
                self._last_backfill_eof = not hit_limit
        except sqlite3.OperationalError:
            stats.update(status='LOCKED', locked=1)
            return stats
        if limit is not None:
            rows = rows[:limit]
        for offset in range(0, len(rows), max(1, batch_size)):
            batch = []
            for row in rows[offset:offset + max(1, batch_size)]:
                targets = vector_targets_for_row(row['layer'], row['value'], row['body'], model)
                parts = {}
                for table, text, digest in targets:
                    produced = self.embedder.produce(text)
                    self._observe_local_output(self.embedder, produced.vector)
                    current = self.serving_model()
                    if current != model:
                        stats['status'] = current.state
                        return stats
                    packed = decode(produced.vector)
                    if (produced.producer_kind != 'ONNX' or produced.model_id != model.model_id
                        or produced.contract_id != model.contract_id or produced.actual_input_sha != digest
                        or packed is None or len(packed) != model.dimension):
                        stats['unusable'] += 1
                        break
                    parts[table] = (produced.actual_input_sha, packed.tobytes())
                if len(parts) != len(targets):
                    continue
                now = time.time()
                record = [json.dumps([row['layer'],row['key'],row['scope']], separators=(',', ':'), ensure_ascii=False),
                          sha(row['value']), model.contract_id, run, row['layer'],row['key'],row['scope'],
                          model.model_id, *parts['adr001_vec'], *parts.get('adr001_vec_gloss', (None, None))]
                # Account every retained UTF-8 field and BLOB, independent of SQL pages/WAL.
                size = sum(len(x.encode('utf-8')) if isinstance(x, str) else len(x) if isinstance(x, bytes)
                           else 0 for x in record)
                batch.append((*record, size, now, now + self.staging_ttl))
            result = self._stage_batch(batch)
            for name in ('staged', 'staged_vectors', 'expired_purged'):
                stats[name] += result[name]
            for name in ('status', 'retained_rows', 'retained_bytes'):
                stats[name] = result[name]
            if result['status'] != 'OK':
                stats['locked'] += int(result['status'] == 'LOCKED')
                break
        return stats

    def _commit_vectors(self, db):
        """Commit seam for deterministic crash/latency acceptance fixtures."""
        db.commit()

    def _after_materialize(self):
        pass

    def _after_admission(self):
        pass

    def _after_fence(self):
        pass

    def ingest_vectors(self, *, batch_size=32):
        from contextlib import closing
        import sqlite3
        stats = dict(status='OK', admitted=0, materialized_unpublished=0, refused=0,
                     cleanup_pending=0, fenced=0)
        with self._vector_pin() as pin:
            denial = self._denial(pin)
            if denial:
                stats['status'] = denial
                return stats
            if not self._maintenance.acquire(blocking=False):
                stats['status'] = 'LOCKED'
                return stats
            try:
                token_before = self._db_change_token()
                model = self.serving_model()
                snapshot = self._snapshot(model)
                if (token_before is not None
                        and self._idle_ingest_marker == (token_before, snapshot)):
                    return stats
                with closing(self._vector_db()) as db:
                    staged = db.execute('SELECT * FROM adr001_vec_staging WHERE contract_id=? '
                                        'AND expires_at>? ORDER BY staged_at LIMIT ?',
                                        (model.contract_id, time.time(), batch_size)).fetchall()
                    if not staged:
                        if self._admission:
                            live_rowids = {r['rowid'] for r in self._universe(db, rowids_only=True)}
                            with self._authority_lock:
                                retained = frozenset(i for i in self._admission
                                                     if i[1] in live_rowids)
                                if retained != self._admission:
                                    self._publication += 1
                                self._admission = retained
                        if token_before is not None and not self._denial(pin):
                            self._idle_ingest_marker = (token_before, self._snapshot(model))
                        return stats
                    self._idle_ingest_marker = None
                    live_rowids = {r['rowid'] for r in self._universe(db, rowids_only=True)}
                    db.execute('BEGIN IMMEDIATE')
                    pending, consumed, rejected = [], [], []
                    def reject(item):
                        stats["refused"] += 1
                        rejected.append(tuple(item[k] for k in
                            ("row_key","value_sha256","contract_id","worker_run_id")))
                    for item in staged:
                        rows = db.execute('SELECT m.rowid,m.layer,m.key,m.scope,m.value,f.body '
                                          'FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid '
                                          'WHERE m.layer=? AND m.key=? AND m.scope=?',
                                          (item['layer'], item['key'], item['scope'])).fetchall()
                        if not rows:
                            reject(item)
                            continue
                        row = rows[0]
                        effective = self._universe(db, [row['rowid']])
                        if (not effective or sha(row['value']) != item['value_sha256']
                            or item['expires_at'] <= time.time() or item['model_id'] != model.model_id):
                            reject(item)
                            continue
                        values = []
                        for table, text, digest in vector_targets_for_row(row['layer'], row['value'], row['body'], model):
                            prefix = 'primary' if table == 'adr001_vec' else 'gloss'
                            cached = dict(model_id=item['model_id'], content_sha=item[prefix+'_sha'],
                                          vec=item[prefix+'_vec'], producer_contract_id=item['contract_id'])
                            if not usable_vector(cached, model, digest):
                                break
                            values.append((self._identity(table, row['rowid'], model, digest), cached['vec']))
                        else:
                            pending.extend(values)
                            consumed.append(tuple(item[k] for k in ('row_key','value_sha256','contract_id','worker_run_id')))
                            continue
                        reject(item)
                    if self._denial(pin, snapshot):
                        db.rollback()
                        stats['status'] = self._denial(pin, snapshot)
                        return stats
                    pending = list(dict(pending).items())
                    affected = {(identity[0], identity[1]) for identity, _ in pending}
                    with self._authority_lock:
                        retained = frozenset(i for i in self._admission
                                             if i[:2] not in affected and i[1] in live_rowids)
                        if retained != self._admission or affected:
                            self._publication += 1
                        self._admission = retained
                    for identity, blob in pending:
                        table, rowid, model_id, digest, contract = identity
                        if table == 'adr001_vec':
                            db.execute('INSERT INTO adr001_vec(rowid,model_id,content_sha,vec,producer_contract_id) '
                                   'VALUES(?,?,?,?,?) ON CONFLICT(rowid) DO UPDATE SET model_id=excluded.model_id,'
                                   'content_sha=excluded.content_sha,vec=excluded.vec,'
                                   'producer_contract_id=excluded.producer_contract_id',
                                   (rowid,model_id,digest,blob,contract))
                        elif table == 'adr001_vec_gloss':
                            db.execute('INSERT INTO adr001_vec_gloss(rowid,model_id,content_sha,vec,producer_contract_id) '
                                   'VALUES(?,?,?,?,?) ON CONFLICT(rowid) DO UPDATE SET model_id=excluded.model_id,'
                                   'content_sha=excluded.content_sha,vec=excluded.vec,'
                                   'producer_contract_id=excluded.producer_contract_id',
                                   (rowid,model_id,digest,blob,contract))
                        else:
                            raise ValueError('unknown vector table')
                    # Expected publication generation changed only by our revocation.
                    snapshot = (snapshot[0], snapshot[1], self._publication, self._admission)
                    if self._denial(pin, snapshot):
                        db.rollback()
                        stats['status'] = self._denial(pin, snapshot)
                        return stats
                    db.executemany('DELETE FROM adr001_vec_staging WHERE row_key=? AND value_sha256=? '
                                   'AND contract_id=? AND worker_run_id=?', rejected)
                    self._commit_vectors(db)  # no registry/condition/cache mutex across I/O
                    stats['materialized_unpublished'] = len(pending)
                    self._after_materialize()
                    with self._publication_guard(pin, snapshot) as denial:
                        if not denial:
                            self._admission = self._admission.union(identity for identity, _ in pending)
                            if pending:
                                self._publication += 1
                    if denial:
                        stats.update(status='fenced_after_commit', fenced=len(pending))
                        self._after_fence()
                        return stats
                    stats.update(admitted=len(pending), materialized_unpublished=0)
                    self._after_admission()
                    try:
                        db.execute('BEGIN IMMEDIATE')
                        db.executemany('DELETE FROM adr001_vec_staging WHERE row_key=? AND value_sha256=? '
                                       'AND contract_id=? AND worker_run_id=?', consumed)
                        db.commit()
                    except sqlite3.Error:
                        stats['cleanup_pending'] = len(consumed)
                    return stats
            except sqlite3.OperationalError:
                stats['status'] = 'LOCKED'
                return stats
            finally:
                self._last_ingest = stats
                self._maintenance.release()

    def _write_vectors_if_current(self, *, batch_size=32):
        # Direct cache writes are never an alternate publication interface.
        return self.ingest_vectors(batch_size=batch_size)

    def vector_coverage(self, **kwargs):
        from contextlib import closing
        import sqlite3
        result = dict(status='UNKNOWN', covered=None, missing=None, total=None, finished=False)
        with self._vector_pin() as pin:
            denial = self._denial(pin)
            if denial:
                result['status'] = denial
                if denial == 'ENDPOINT_UNPROVEN':
                    result['covered'] = 0
                return result
            model = self.serving_model()
            snapshot = self._snapshot(model)
        # Coverage is observational: retain the immutable authority snapshot,
        # not a lease pin or publication/fallback lock, across the corpus walk.
        total = covered = 0
        try:
            with closing(self._vector_db()) as db:
                for row in self._universe(db):
                    for table, text, digest in vector_targets_for_row(row['layer'], row['value'], row['body'], model):
                        total += 1
                        covered += self._admitted(db, row, table, digest, model, snapshot[3]) is not None
        except sqlite3.Error:
            result['status'] = 'VECTOR_DB_BUSY'
            return result
        with self._vector_pin() as pin:
            denial = self._denial(pin, snapshot)
            if denial:
                result['status'] = denial
                return result
            with self._publication_guard(pin, snapshot) as denial:
                if denial:
                    result['status'] = denial
                    return result
                return dict(status='KNOWN', covered=covered, missing=total-covered, total=total,
                            finished=covered == total)

    def _vector_status_metadata(self, result):
        result.update(role=self.role.value, ingest=dict(self._last_ingest),
                      staging=dict(self._last_stage),
                      vector_schema_ms=getattr(self, 'vector_schema_ms', None))
        return result

    def vector_status(self):
        """Exact on-demand status for maintenance and non-HTTP callers."""
        return self._vector_status_metadata(self.vector_coverage())

    def _cached_coverage_denial(self, snapshot):
        """Validate historical evidence without waiting for authority locks."""
        lease = self._lease
        if self.role != StorageRole.SERVING or lease is None:
            return 'not_serving_owner'
        embedder = self.embedder
        if not _REGISTRY_LOCK.acquire(blocking=False):
            return 'UNKNOWN'
        try:
            registry = (_REGISTRIES.get(embedder)
                        if type(embedder) is OnnxMiniLMEmbedder else None)
        finally:
            _REGISTRY_LOCK.release()
        if registry is None:
            return 'AUTHORITY_EPOCH_CHANGED'
        acquired = []
        try:
            # Same lock order as publication, but never queue behind a writer.
            for lock in (lease.condition, registry._lock, self._authority_lock):
                if not lock.acquire(blocking=False):
                    return 'UNKNOWN'
                acquired.append(lock)
            if lease is not self._lease or not lease.valid():
                return 'not_serving_owner'
            if registry.model.state == 'CONFLICT':
                return 'registry_conflict'
            if (self._bound != (self.embedder, self.model_id)
                    or self.embedder is not embedder
                    or (id(self.embedder), replace(registry.model, binding=self._binding),
                        self._publication, self._admission) != snapshot):
                return 'AUTHORITY_EPOCH_CHANGED'
            return None
        finally:
            for lock in reversed(acquired):
                lock.release()

    def cached_vector_status(self):
        """Read only; never start or wait for a coverage walk."""
        cached = self._coverage_cache
        if cached is None:
            result = dict(status='PENDING', covered=None, missing=None,
                          total=None, finished=False, as_of=None, age_s=None)
        else:
            coverage, as_of, observed, snapshot = cached
            result = dict(coverage, as_of=as_of,
                          age_s=max(0.0, time.monotonic() - observed))
            if coverage['status'] == 'KNOWN':
                denial = self._cached_coverage_denial(snapshot)
                if denial:
                    result.update(status=denial, covered=None, missing=None,
                                  total=None, finished=False)
        return self._vector_status_metadata(result)

    def refresh_vector_status(self):
        """Publish a single-flight snapshot from the existing maintenance loop."""
        if not self._coverage_refresh_lock.acquire(blocking=False):
            return self.cached_vector_status()
        try:
            as_of, observed = time.time(), time.monotonic()
            snapshot = self._snapshot()
            coverage = self.vector_coverage()
            # Publish together only after completion. If the scan raises, leave
            # the previous timestamp intact so its age continues increasing.
            # Age includes the scan duration; the pre-scan authority snapshot
            # conservatively rejects any intervening authority change.
            self._coverage_cache = (dict(coverage), as_of, observed, snapshot)
            self._last_coverage_refresh_monotonic = observed
            return self.cached_vector_status()
        finally:
            self._coverage_refresh_lock.release()

    def maintain_vectors(self, *, backfill_limit=32, coverage_refresh_interval=60.0):
        """One bounded maintenance tick for the server background loop (#1431).

        Idle ticks with no DB writes (PRAGMA data_version unchanged) and no
        authority state change are an O(1) no-op: zero universe scans, zero
        staging reads, and zero write transactions. Bulk post-restart catch-up
        advances a bounded rowid cursor without rescanning the full corpus or
        recomputing full coverage on every 32-row batch.
        """
        with self._vector_pin() as pin:
            denial = self._denial(pin)
        if denial is not None and denial != 'UNKNOWN_DIMENSION':
            self._maintenance_idle_marker = None
            self._backfill_in_progress = False
            self._backfill_cursor = None
            cached = self._coverage_cache
            if cached is None or cached[0].get('status') != denial:
                self.refresh_vector_status()
            return {'action': 'denied', 'worked': False, 'in_progress': False,
                    'missing': None, 'status': denial}

        token_before = self._db_change_token()
        snapshot_before = self._snapshot()
        if (denial is None
                and not self._backfill_in_progress
                and token_before is not None
                and self._maintenance_idle_marker == (token_before, snapshot_before)
                and self._coverage_cache is not None):
            return {'action': 'idle', 'worked': False, 'in_progress': False,
                    'missing': 0, 'status': 'KNOWN'}

        self._maintenance_idle_marker = None
        if self._backfill_in_progress and denial is None:
            if (self._coverage_cache is None
                    or time.monotonic() - self._last_coverage_refresh_monotonic >= coverage_refresh_interval):
                self.refresh_vector_status()
            stage_result = self.backfill_vectors(
                limit=backfill_limit, after_rowid=self._backfill_cursor, use_cursor=True)
            if stage_result.get('status') == 'OK' and stage_result.get('staged', 0) > 0:
                if self._last_backfill_eof:
                    self._backfill_cursor = None
                    self._backfill_in_progress = False
                else:
                    self._backfill_cursor = self._last_backfill_rowid
                self.ingest_vectors()
            elif stage_result.get('status') == 'OK':
                self._backfill_cursor = None
                self._backfill_in_progress = False
                self.ingest_vectors()
                self.refresh_vector_status()
            else:
                self._backfill_in_progress = False
            return {'action': 'backfill', 'worked': True,
                    'in_progress': self._backfill_in_progress,
                    'missing': None, 'status': stage_result.get('status', '')}

        ingest_result = self.ingest_vectors()
        status = self.refresh_vector_status()
        if status.get('missing') or status.get('status') == 'UNKNOWN_DIMENSION':
            stage_result = self.backfill_vectors(
                limit=backfill_limit, after_rowid=self._backfill_cursor, use_cursor=True)
            if stage_result.get('status') == 'OK' and stage_result.get('staged', 0) > 0:
                if self._last_backfill_eof:
                    self._backfill_cursor = None
                    self._backfill_in_progress = False
                else:
                    self._backfill_cursor = self._last_backfill_rowid
                    self._backfill_in_progress = True
                self.ingest_vectors()
            else:
                self._backfill_cursor = None
                self._backfill_in_progress = False
            return {'action': 'backfill', 'worked': True,
                    'in_progress': self._backfill_in_progress,
                    'missing': status.get('missing'),
                    'status': stage_result.get('status', status.get('status', ''))}

        self._backfill_cursor = None
        self._backfill_in_progress = False
        snapshot_after = self._snapshot()
        cached = self._coverage_cache
        if (status.get('status') == 'KNOWN'
                and ingest_result.get('status') == 'OK'
                and ingest_result.get('admitted', 0) == 0
                and ingest_result.get('refused', 0) == 0
                and ingest_result.get('cleanup_pending', 0) == 0
                and token_before is not None
                and cached is not None
                and cached[3] == snapshot_after):
            self._maintenance_idle_marker = (token_before, snapshot_after)
        return {'action': 'refreshed', 'worked': True, 'in_progress': False,
                'missing': status.get('missing'), 'status': status.get('status', '')}

    def missing_vector_count(self):
        return self.vector_coverage()['missing']

    remaining_vector_count = missing_vector_count

    def _lazy_embed(self, candidates, deadline):
        # Maintenance owns inference/staging/commits. Never fsync on a response thread.
        return None
