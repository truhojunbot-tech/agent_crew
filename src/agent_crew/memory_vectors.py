"""Local producer authority and persistent serving lease for ADR-001 vectors.

SQL vector rows are caches, not publication grants. An admission belongs only to
one held lease and one model binding; every new owner starts with none.
"""
from __future__ import annotations

from array import array
from bisect import bisect_right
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
    db.execute('''CREATE TABLE IF NOT EXISTS adr001_vec_changes (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        mem_rowid INTEGER NOT NULL,
        kind TEXT NOT NULL)''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS adr001_vec_chg_ai
        AFTER INSERT ON adr001_memory BEGIN
        INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(new.rowid,'upsert');
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS adr001_vec_chg_au
        AFTER UPDATE ON adr001_memory BEGIN
        INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(new.rowid,'upsert');
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS adr001_vec_chg_ad
        AFTER DELETE ON adr001_memory BEGIN
        INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(old.rowid,'delete');
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS adr001_vec_chg_vd
        AFTER DELETE ON adr001_vec BEGIN
        INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(old.rowid,'vec_del');
        END''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS adr001_vec_chg_gd
        AFTER DELETE ON adr001_vec_gloss BEGIN
        INSERT INTO adr001_vec_changes(mem_rowid,kind) VALUES(old.rowid,'vec_del');
        END''')


_CHANGE_PRUNE_LIMIT = 128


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
        self._change_lock = threading.Lock()
        self._change_db = None
        self._change_db_inode = None
        self._change_db_pid = None
        self._change_epoch = 0
        self._idle_ingest_marker = None
        # Remember which DB owns the cursors even when a token probe fails.
        self._maintenance_db_identity = None
        self._maintenance_idle_marker = None
        self._last_maintenance_token = None
        self._backfill_in_progress = False
        self._backfill_cursor = None
        self._bulk_committed_cursor = None
        self._bulk_high_water = None
        self._live_high_water = None
        self._observed_max_rowid = None
        self._change_seq = None
        self._observed_change_seq = 0
        self._last_probe_change_seq = None
        self._live_dirty_rowids = set()
        self._baseline_ready = False
        self._pruned_change_seq = 0
        self._behind_scan_cursor = None
        self._bulk_scan_done = False
        self._catchup_model_key = None
        self._pending_staged_rowids = set()
        self._staging_drain_pending = False
        self._retry_rows = {}
        self._error_backoff_steps = 0
        self._error_backoff_until = 0.0
        self._last_error_status = ''
        self._reconcile_cursor = None
        self._procedural_expiries = {}
        self._admission_by_rowid_ref = None
        self._admission_by_rowid = {}
        self._last_backfill_rowid = None
        self._last_backfill_scanned_rowid = None
        self._last_backfill_eof = True
        self._last_backfill_scan_completed = False
        self._last_backfill_selected_rowids = []
        self._last_backfill_staged_rowids = []
        self._last_backfill_unusable_rowids = []
        self._last_backfill_unusable_shas = {}
        self._last_backfill_failed_rowids = []
        self._last_ingest_admitted_rowids = set()
        self._last_ingest_refused_rowids = set()
        self._last_ingest_staged_count = 0
        self._last_ingest_consumed_count = 0
        self._last_ingest_has_more_staged = False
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
        if self.read_only:  # Only maintenance, which writes, needs it.
            return None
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
                    self._change_db = self._connect(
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

    def _monotonic(self):
        return self._budget_clock().clock() if hasattr(self, '_budget_clock') else time.monotonic()

    def _has_expired_procedural(self):
        if not self._procedural_expiries:
            return False
        now_wall = time.time()
        return any(exp <= now_wall for exp in self._procedural_expiries.values())

    @staticmethod
    def _extract_procedural_expiry(layer, raw_value):
        if layer != 'procedural':
            return None
        try:
            parsed = json.loads(raw_value)
            exp = parsed.get('lifecycle', {}).get('procedure', {}).get('expires_at')
            if isinstance(exp, (int, float)) and not isinstance(exp, bool):
                return float(exp)
        except (ValueError, TypeError, AttributeError):
            pass
        return None

    def _vector_db(self, deadline=None):
        import sqlite3
        now = self._budget_clock().clock if hasattr(self, '_budget_clock') else time.monotonic
        remaining = .05 if deadline is None else max(0, deadline - now())
        db = self._connect(self.path, timeout=min(.05, remaining))
        db.row_factory = sqlite3.Row
        return db

    def _universe(self, db, rowids=None, *, rowids_only=False,
                  after_rowid=None, max_rowid=None, order=None,
                  limit=None, stream=False, missing_vec_for=None):
        from .memory_hybrid import vector_universe_where_sql
        if rowids is not None and not rowids:
            return iter(()) if stream else []
        # Admission retention needs identities, not full-corpus payloads.
        projection = 'm.rowid' if rowids_only else 'm.rowid,m.layer,m.key,m.scope,m.value,f.body'
        use_stream = (stream or after_rowid is not None or max_rowid is not None
                      or order is not None or limit is not None or missing_vec_for is not None)
        # With a multi-ID IN list SQLite can prefer the (layer,key,scope)
        # index and walk every eligible layer. Drive FTS from rowid seeks.
        if use_stream or rowids is not None:
            sql = ('SELECT ' + projection + ' FROM adr001_memory m NOT INDEXED '
                   'CROSS JOIN adr001_fts f ON f.rowid=m.rowid ')
        else:
            sql = ('SELECT ' + projection + ' FROM adr001_memory m '
                   'JOIN adr001_fts f ON f.rowid=m.rowid ')
        params = []
        if missing_vec_for is not None:
            sql += ('LEFT JOIN adr001_vec v ON v.rowid=m.rowid '
                    'AND v.model_id=? AND v.producer_contract_id=? ')
            params.extend(missing_vec_for)
        sql += 'WHERE ' + vector_universe_where_sql()
        if missing_vec_for is not None:
            sql += ' AND v.rowid IS NULL'
        if rowids is not None:
            sql += ' AND m.rowid IN (' + ','.join('?' for _ in rowids) + ')'
            params.extend(rowids)
        if after_rowid is not None:
            sql += ' AND m.rowid>?'
            params.append(after_rowid)
        if max_rowid is not None:
            sql += ' AND m.rowid<=?'
            params.append(max_rowid)
        if order == 'asc':
            sql += ' ORDER BY m.rowid ASC'
        elif order == 'desc':
            sql += ' ORDER BY m.rowid DESC'
        elif use_stream and rowids is None:
            sql += ' ORDER BY m.rowid'
        if limit is not None:
            sql += ' LIMIT ?'
            params.append(limit)
        cur = db.execute(sql, params)
        return cur if stream else cur.fetchall()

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
        self._require_writable('_stage_batch')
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
                         after_rowid=None, max_rowid=None, rowids=None,
                         skip_rowids=None, retry_value_shas=None,
                         missing_vec_only=False, order=None, use_cursor=False,
                         scan_limit=None, **kwargs):
        """Produce bounded durable staging only, even when called by an owner."""
        self._require_writable('backfill_vectors')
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
        self._last_backfill_scanned_rowid = after_rowid
        self._last_backfill_eof = True
        self._last_backfill_scan_completed = False
        self._last_backfill_selected_rowids = []
        self._last_backfill_staged_rowids = []
        self._last_backfill_unusable_rowids = []
        self._last_backfill_unusable_shas = {}
        self._last_backfill_failed_rowids = []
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
                missing_vec_for = (model.model_id, model.contract_id) if missing_vec_only else None
                bounded_slice = (
                    rowids is None and scan_limit is not None and scan_limit > 0
                    and order in (None, 'asc') and not missing_vec_only
                )
                rows = []
                last_rowid = after_rowid
                hit_limit = False
                eof = True
                if bounded_slice:
                    if after_rowid is not None and max_rowid is not None:
                        slice_rowids = [r[0] for r in db.execute(
                            'SELECT rowid FROM adr001_memory WHERE rowid>? AND rowid<=? '
                            'ORDER BY rowid ASC LIMIT ?',
                            (after_rowid, max_rowid, scan_limit),
                        ).fetchall()]
                    elif after_rowid is None and max_rowid is not None:
                        slice_rowids = [r[0] for r in db.execute(
                            'SELECT rowid FROM adr001_memory WHERE rowid<=? '
                            'ORDER BY rowid ASC LIMIT ?',
                            (max_rowid, scan_limit),
                        ).fetchall()]
                    elif after_rowid is not None:
                        slice_rowids = [r[0] for r in db.execute(
                            'SELECT rowid FROM adr001_memory WHERE rowid>? '
                            'ORDER BY rowid ASC LIMIT ?',
                            (after_rowid, scan_limit),
                        ).fetchall()]
                    else:
                        slice_rowids = [r[0] for r in db.execute(
                            'SELECT rowid FROM adr001_memory ORDER BY rowid ASC LIMIT ?',
                            (scan_limit,),
                        ).fetchall()]
                    if not slice_rowids:
                        last_rowid = max_rowid if max_rowid is not None else after_rowid
                        eof = True
                    else:
                        slice_end = slice_rowids[-1]
                        slice_exhausted = (
                            len(slice_rowids) < scan_limit
                            or (max_rowid is not None and slice_end >= max_rowid)
                        )
                        source = self._universe(
                            db, slice_rowids, order='asc', stream=True,
                        )
                        try:
                            for r in source:
                                rid = r['rowid']
                                last_rowid = rid
                                if skip_rowids and rid in skip_rowids:
                                    continue
                                if retry_value_shas is not None and rid in retry_value_shas:
                                    if sha(r['value']) == retry_value_shas[rid]:
                                        continue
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
                        if hit_limit:
                            eof = bool(slice_exhausted and last_rowid == slice_end)
                        else:
                            last_rowid = slice_end
                            eof = slice_exhausted
                else:
                    if rowids is not None:
                        source = self._universe(
                            db, list(rowids), order=order or 'asc',
                            missing_vec_for=missing_vec_for, stream=True,
                        )
                    elif use_cursor or after_rowid is not None or max_rowid is not None or missing_vec_only:
                        source = self._universe(
                            db, after_rowid=after_rowid, max_rowid=max_rowid,
                            order=order or 'asc', missing_vec_for=missing_vec_for, stream=True,
                        )
                    else:
                        source = self._universe(db)
                    try:
                        for r in source:
                            rid = r['rowid']
                            last_rowid = rid
                            if skip_rowids and rid in skip_rowids:
                                continue
                            if retry_value_shas is not None and rid in retry_value_shas:
                                if sha(r['value']) == retry_value_shas[rid]:
                                    continue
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
                    eof = not hit_limit
                self._last_backfill_rowid = last_rowid
                self._last_backfill_scanned_rowid = last_rowid
                self._last_backfill_eof = eof
                self._last_backfill_scan_completed = True
        except sqlite3.OperationalError:
            stats.update(status='LOCKED', locked=1)
            return stats
        if limit is not None:
            rows = rows[:limit]
        self._last_backfill_selected_rowids = [r['rowid'] for r in rows]
        step = max(1, batch_size)
        for offset in range(0, len(rows), step):
            chunk_rows = rows[offset:offset + step]
            batch = []
            batch_rowids = []
            for row in chunk_rows:
                targets = vector_targets_for_row(row['layer'], row['value'], row['body'], model)
                parts = {}
                for table, text, digest in targets:
                    produced = self.embedder.produce(text)
                    self._observe_local_output(self.embedder, produced.vector)
                    current = self.serving_model()
                    if current != model:
                        stats['status'] = current.state
                        self._last_backfill_failed_rowids.extend(
                            r['rowid'] for r in rows[offset:]
                            if r['rowid'] not in self._last_backfill_unusable_shas
                        )
                        return stats
                    packed = decode(produced.vector)
                    if (produced.producer_kind != 'ONNX' or produced.model_id != model.model_id
                        or produced.contract_id != model.contract_id or produced.actual_input_sha != digest
                        or packed is None or len(packed) != model.dimension):
                        stats['unusable'] += 1
                        self._last_backfill_unusable_rowids.append(row['rowid'])
                        self._last_backfill_unusable_shas[row['rowid']] = sha(row['value'])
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
                batch_rowids.append(row['rowid'])
            if not batch:
                continue
            result = self._stage_batch(batch)
            for name in ('staged', 'staged_vectors', 'expired_purged'):
                stats[name] += result[name]
            for name in ('status', 'retained_rows', 'retained_bytes'):
                stats[name] = result[name]
            if result['status'] == 'OK':
                self._last_backfill_staged_rowids.extend(batch_rowids)
            else:
                self._last_backfill_failed_rowids.extend(batch_rowids)
                self._last_backfill_failed_rowids.extend(r['rowid'] for r in rows[offset + step:])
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

    def _admission_index(self):
        """Cached rowid -> set[identity] map rebuilt only when _admission changes."""
        adm = self._admission
        if self._admission_by_rowid_ref is not adm:
            idx = {}
            for ident in adm:
                idx.setdefault(ident[1], set()).add(ident)
            self._admission_by_rowid = idx
            self._admission_by_rowid_ref = adm
        return self._admission_by_rowid

    def _revoke_rowids(self, rowids):
        if not rowids:
            return False
        revoked = False
        with self._authority_lock:
            idx = self._admission_index()
            to_drop = set()
            for rid in rowids:
                entries = idx.get(rid)
                if entries:
                    to_drop.update(entries)
            if to_drop:
                retained = self._admission - to_drop
                if retained != self._admission:
                    self._admission = retained
                    self._publication += 1
                    revoked = True
        for rid in rowids:
            self._procedural_expiries.pop(rid, None)
        return revoked

    def _reconcile_admitted_live(self, db, *, limit=None):
        """Check liveness for admitted rowids only, optionally bounded to a rotating slice."""
        if limit is not None and limit <= 0:
            return set(), False
        admitted_rowids = sorted({i[1] for i in self._admission})
        if not admitted_rowids:
            self._reconcile_cursor = None
            return set(), True
        if limit is None or len(admitted_rowids) <= limit:
            checked = admitted_rowids
            self._reconcile_cursor = None
            checked_all = True
        else:
            idx = (bisect_right(admitted_rowids, self._reconcile_cursor)
                   if self._reconcile_cursor is not None else 0)
            checked = admitted_rowids[idx:idx + limit]
            if len(checked) < limit and idx > 0:
                checked = checked + admitted_rowids[:min(idx, limit - len(checked))]
            self._reconcile_cursor = checked[-1] if checked else None
            checked_all = False
        live_checked = set()
        for offset in range(0, len(checked), 500):
            chunk = checked[offset:offset + 500]
            live_checked.update(r['rowid'] for r in self._universe(db, chunk, rowids_only=True))
        return set(checked) - live_checked, checked_all

    def ingest_vectors(self, *, batch_size=32, reconcile_live_limit=None):
        self._require_writable('ingest_vectors')
        from contextlib import closing
        import sqlite3
        stats = dict(status='OK', admitted=0, materialized_unpublished=0, refused=0,
                     cleanup_pending=0, fenced=0)
        self._last_ingest_admitted_rowids = set()
        self._last_ingest_refused_rowids = set()
        self._last_ingest_staged_count = 0
        self._last_ingest_consumed_count = 0
        self._last_ingest_has_more_staged = False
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
                        and not self._has_expired_procedural()
                        and self._idle_ingest_marker == (token_before, snapshot)):
                    return stats
                with closing(self._vector_db()) as db:
                    staged_rows = db.execute('SELECT * FROM adr001_vec_staging WHERE contract_id=? '
                                             'AND expires_at>? ORDER BY staged_at LIMIT ?',
                                             (model.contract_id, time.time(), batch_size + 1)).fetchall()
                    self._last_ingest_has_more_staged = len(staged_rows) > batch_size
                    staged = staged_rows[:batch_size]
                    self._last_ingest_staged_count = len(staged)
                    if not staged:
                        checked_all = True
                        if self._admission:
                            dead_rowids, checked_all = self._reconcile_admitted_live(
                                db, limit=reconcile_live_limit)
                            if dead_rowids:
                                with self._authority_lock:
                                    retained = frozenset(i for i in self._admission
                                                         if i[1] not in dead_rowids)
                                    if retained != self._admission:
                                        self._publication += 1
                                    self._admission = retained
                                for rid in dead_rowids:
                                    self._procedural_expiries.pop(rid, None)
                        if (checked_all and not self._has_expired_procedural()
                                and token_before is not None and not self._denial(pin)):
                            self._idle_ingest_marker = (token_before, self._snapshot(model))
                        return stats
                    self._idle_ingest_marker = None
                    dead_rowids, _ = self._reconcile_admitted_live(
                        db, limit=reconcile_live_limit)
                    db.execute('BEGIN IMMEDIATE')
                    pending, consumed, rejected = [], [], []
                    refused_rowids = set()
                    staged_expiries = {}
                    def reject(item, rowid=None):
                        stats["refused"] += 1
                        if rowid is not None:
                            refused_rowids.add(rowid)
                        rejected.append(tuple(item[k] for k in
                            ("row_key","value_sha256","contract_id","worker_run_id")))
                    resolved = []
                    for item in staged:
                        rows = db.execute('SELECT m.rowid,m.layer,m.key,m.scope,m.value,f.body '
                                          'FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid '
                                          'WHERE m.layer=? AND m.key=? AND m.scope=?',
                                          (item['layer'], item['key'], item['scope'])).fetchall()
                        if not rows:
                            reject(item)
                            continue
                        resolved.append((item, rows[0]))
                    candidate_rowids = list({row['rowid'] for _, row in resolved})
                    effective_rowids = (
                        {r['rowid'] for r in self._universe(db, candidate_rowids, rowids_only=True)}
                        if candidate_rowids else set()
                    )
                    now_wall = time.time()
                    for item, row in resolved:
                        rid = row['rowid']
                        if (rid not in effective_rowids or sha(row['value']) != item['value_sha256']
                            or item['expires_at'] <= now_wall or item['model_id'] != model.model_id):
                            reject(item, rid)
                            continue
                        values = []
                        for table, text, digest in vector_targets_for_row(row['layer'], row['value'], row['body'], model):
                            prefix = 'primary' if table == 'adr001_vec' else 'gloss'
                            cached = dict(model_id=item['model_id'], content_sha=item[prefix+'_sha'],
                                          vec=item[prefix+'_vec'], producer_contract_id=item['contract_id'])
                            if not usable_vector(cached, model, digest):
                                break
                            values.append((self._identity(table, rid, model, digest), cached['vec']))
                        else:
                            if all(self._admitted(db, row, ident[0], ident[3], model, self._admission) is not None
                                   for ident, _ in values):
                                # Already admitted with verified matching live vector(s):
                                # consume redundant delayed staging without double-admitting.
                                consumed.append(tuple(item[k] for k in
                                    ('row_key','value_sha256','contract_id','worker_run_id')))
                                continue
                            pending.extend(values)
                            consumed.append(tuple(item[k] for k in ('row_key','value_sha256','contract_id','worker_run_id')))
                            exp = self._extract_procedural_expiry(row['layer'], row['value'])
                            if exp is not None:
                                staged_expiries[rid] = exp
                            continue
                        reject(item, rid)
                    self._last_ingest_refused_rowids = refused_rowids
                    self._last_ingest_consumed_count = len(consumed)
                    if self._denial(pin, snapshot):
                        db.rollback()
                        stats['status'] = self._denial(pin, snapshot)
                        return stats
                    pending = list(dict(pending).items())
                    affected = {(identity[0], identity[1]) for identity, _ in pending}
                    with self._authority_lock:
                        idx = self._admission_index()
                        to_drop = set()
                        for rid in dead_rowids:
                            entries = idx.get(rid)
                            if entries:
                                to_drop.update(entries)
                        for table_name, rid in affected:
                            entries = idx.get(rid)
                            if entries:
                                for ent in entries:
                                    if ent[0] == table_name:
                                        to_drop.add(ent)
                        if to_drop:
                            retained = self._admission - to_drop
                            if retained != self._admission or affected:
                                self._publication += 1
                            self._admission = retained
                        elif affected:
                            self._publication += 1
                    for rid in dead_rowids:
                        self._procedural_expiries.pop(rid, None)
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
                    admitted_rids = {identity[1] for identity, _ in pending}
                    self._last_ingest_admitted_rowids = admitted_rids
                    for rid in admitted_rids:
                        if rid in staged_expiries:
                            self._procedural_expiries[rid] = staged_expiries[rid]
                        else:
                            self._procedural_expiries.pop(rid, None)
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
                          age_s=max(0.0, self._monotonic() - observed))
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
            as_of, observed = time.time(), self._monotonic()
            snapshot = self._snapshot()
            coverage = self.vector_coverage()
            # Publish together only after completion. If the scan raises, leave
            # the previous timestamp intact so its age continues increasing.
            # Age includes the scan duration; the pre-scan authority snapshot
            # conservatively rejects any intervening authority change.
            self._coverage_cache = (dict(coverage), as_of, observed, snapshot)
            return self.cached_vector_status()
        finally:
            self._coverage_refresh_lock.release()

    def _mark_maintenance_idle(self, snapshot):
        """Only a verified boundary with no queued arrivals may skip the next poll."""
        token = self._last_maintenance_token
        self._maintenance_idle_marker = None
        if (self._baseline_ready and token is not None and token[:2] == self._maintenance_db_identity
                and not self._has_pending_live_work() and not self._has_expired_procedural()):
            self._maintenance_idle_marker = (token, snapshot)

    def _confirm_tracked_coverage(self, model, token, ingest_result):
        """Advance a verified complete baseline after processing logged changes.

        Each admitted identity represents one target (including glosses).
        Changes revoke stale identities before scheduling replacements. Only
        when all such work is drained does the admission count give coverage.
        Startup, a new model/DB or an incomplete baseline still need an audit.
        """
        if self._coverage_cache is None:
            return None
        previous, _, _, previous_snapshot = self._coverage_cache
        if (not self._baseline_ready or self._change_seq is None
                or token is None or self._last_maintenance_token is None
                or token[:2] != self._maintenance_db_identity
                or not previous['finished'] or previous['total'] != len(previous_snapshot[3])
                or previous_snapshot[:2] != (id(self.embedder), model)
                or self._has_pending_live_work() or self._retry_rows
                or self._pending_staged_rowids or self._has_expired_procedural()
                or (ingest_result and ingest_result.get('status') != 'OK')):
            return None

        # Save the pre-probe token, never a newer unexamined data_version.
        # A cleanup write needs a fresh boundary check for racing arrivals.
        self._last_maintenance_token = token
        if self._has_pending_prune():
            self._finalize_tick_token(model)
        if self._has_pending_live_work() or self._last_maintenance_token is None:
            return {'action': 'live', 'worked': True, 'bulk_worked': False,
                     'in_progress': True, 'missing': None, 'status': 'OK'}

        snapshot = self._snapshot(model)
        if snapshot != previous_snapshot:
            if not self._coverage_refresh_lock.acquire(blocking=False):
                return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                         'in_progress': True, 'missing': None, 'status': 'LOCKED'}
            try:
                with self._vector_pin() as pin, self._publication_guard(pin, snapshot) as denial:
                    if denial:
                        return {'action': 'denied', 'worked': False, 'bulk_worked': False,
                                 'in_progress': False, 'missing': None, 'status': denial}
                    count = len(snapshot[3])
                    coverage = {'status': 'KNOWN', 'covered': count, 'total': count,
                                 'missing': 0, 'finished': True}
                    self._coverage_cache = (coverage, time.time(), self._monotonic(), snapshot)
            finally:
                self._coverage_refresh_lock.release()
        if ingest_result is None:
            self._mark_maintenance_idle(snapshot)
        return {'action': 'refreshed', 'worked': True, 'bulk_worked': False,
                 'in_progress': False, 'missing': 0, 'status': 'KNOWN'}

    def _reset_catchup_state(self, *, clear_baseline=False):
        self._backfill_in_progress = False
        self._backfill_cursor = None
        self._bulk_committed_cursor = None
        self._bulk_high_water = None
        self._bulk_scan_done = False
        self._pending_staged_rowids.clear()
        self._staging_drain_pending = False
        self._retry_rows.clear()
        self._error_backoff_steps = 0
        self._error_backoff_until = 0.0
        self._last_error_status = ''
        self._reconcile_cursor = None
        self._behind_scan_cursor = None
        self._live_dirty_rowids.clear()
        if clear_baseline:
            self._maintenance_idle_marker = None
            self._last_maintenance_token = None
            self._live_high_water = None
            self._observed_max_rowid = None
            self._change_seq = None
            self._observed_change_seq = 0
            self._catchup_model_key = None
            self._baseline_ready = False
            self._pruned_change_seq = 0

    def _bump_error_backoff(self, now, status, base_delay, max_delay):
        self._error_backoff_steps += 1
        delay = min(max_delay, base_delay * (2 ** (self._error_backoff_steps - 1)))
        self._error_backoff_until = now + delay
        self._last_error_status = status

    def _clear_error_backoff(self):
        self._error_backoff_steps = 0
        self._error_backoff_until = 0.0
        self._last_error_status = ''

    def _record_retry_rows(self, rowids, now, reason, value_shas=None, *,
                           base_delay=1.0, max_delay=60.0, max_attempts=5):
        value_shas = value_shas or {}
        for rid in rowids:
            prev = self._retry_rows.get(rid)
            attempts = (prev['attempts'] + 1) if prev is not None else 1
            if attempts >= max_attempts:
                next_at = float('inf')
            else:
                delay = min(max_delay, base_delay * (2 ** (attempts - 1)))
                next_at = now + delay
            self._retry_rows[rid] = {
                'attempts': attempts,
                'next_retry_at': next_at,
                'reason': reason,
                'value_sha': value_shas.get(rid, prev['value_sha'] if prev is not None else None),
            }

    def _update_committed_cursor(self):
        uncommitted = {
            rid for rid in (self._pending_staged_rowids | set(self._retry_rows) | self._live_dirty_rowids)
            if self._bulk_high_water is None or rid <= self._bulk_high_water
        }
        scanned = self._bulk_high_water if self._bulk_scan_done else self._backfill_cursor
        if scanned is None:
            self._bulk_committed_cursor = None
        elif not uncommitted:
            self._bulk_committed_cursor = scanned
        else:
            min_uncommitted = min(uncommitted)
            self._bulk_committed_cursor = min(scanned, max(0, min_uncommitted - 1))

    def _has_pending_live_work(self):
        return (
            self._staging_drain_pending
            or bool(self._live_dirty_rowids)
            or (self._change_seq is not None and self._observed_change_seq > self._change_seq)
            or (self._live_high_water is not None and self._observed_max_rowid is not None
                and self._observed_max_rowid > self._live_high_water)
        )

    def _probe_live_signals(self, model):
        """O(1) checks for staged rows, highest memory rowid, and change-log seq."""
        from contextlib import closing
        import sqlite3
        self._last_probe_change_seq = None
        try:
            with closing(self._vector_db()) as db:
                has_staged = False
                if model.is_known:
                    has_staged = db.execute(
                        'SELECT 1 FROM adr001_vec_staging WHERE contract_id=? AND expires_at>? LIMIT 1',
                        (model.contract_id, time.time()),
                    ).fetchone() is not None
                max_rowid = db.execute(
                    'SELECT COALESCE(MAX(rowid), 0) FROM adr001_memory'
                ).fetchone()[0]
                try:
                    self._last_probe_change_seq = db.execute(
                        'SELECT COALESCE(MAX(seq), 0) FROM adr001_vec_changes'
                    ).fetchone()[0]
                except sqlite3.OperationalError as exc:
                    if 'no such table' not in str(exc).lower():
                        raise
                    self._last_probe_change_seq = None
                return has_staged, max_rowid, None
        except sqlite3.OperationalError:
            return False, None, 'LOCKED'

    def _probe_live_state(self, model):
        self._last_probe_change_seq = None
        has_staged, max_rowid, probe_err = self._probe_live_signals(model)
        return has_staged, max_rowid, self._last_probe_change_seq, probe_err

    def _finalize_tick_token(self, model):
        """Prune once, save a race-free change token and return whether cleanup committed.

        Reads token_snap BEFORE probing (has_staged, max_rowid, max_seq). Any commit
        at or before token_snap is guaranteed visible in the probe and persisted into
        pending live state; any commit after token_snap advances data_version next tick.
        """
        # Each exit finalizes at most once. Include our own cleanup commit in
        # the token, then probe for live arrivals that raced with the DELETE.
        pruned = self._prune_change_log()
        token_snap = self._db_change_token()
        if token_snap is None or token_snap[:2] != self._maintenance_db_identity:
            # A replacement during cleanup cannot inherit the old cursors.
            # The next poll checks identity before doing any incremental work.
            self._last_maintenance_token = None
            return pruned
        has_staged, max_rowid, max_seq, probe_err = self._probe_live_state(model)
        if probe_err is not None or (max_seq is None and self._change_seq is not None):
            self._last_maintenance_token = None
            return pruned
        if has_staged:
            self._staging_drain_pending = True
        if max_rowid is not None:
            if self._observed_max_rowid is None or max_rowid > self._observed_max_rowid:
                self._observed_max_rowid = max_rowid
        if max_seq is not None and max_seq > self._observed_change_seq:
            self._observed_change_seq = max_seq
        self._last_maintenance_token = token_snap
        return pruned

    def _has_pending_prune(self):
        # Startup adopts the existing log high-water mark without reading its
        # rows. Compare watermarks so this backlog also gets cleaned up.
        return self._change_seq is not None and self._change_seq > self._pruned_change_seq

    def _prune_change_log(self):
        """Delete one ordered chunk, never crossing the consumed boundary."""
        self._require_writable('_prune_change_log')
        from contextlib import closing
        import sqlite3
        if not self._has_pending_prune():
            return False
        consumed = self._change_seq
        try:
            with closing(self._vector_db()) as db:
                deleted = db.execute(
                    'DELETE FROM adr001_vec_changes WHERE seq IN ('
                    'SELECT seq FROM adr001_vec_changes WHERE seq<=? ORDER BY seq LIMIT ?)',
                    (consumed, _CHANGE_PRUNE_LIMIT),
                ).rowcount
                # Check an exact-size final chunk without counting the backlog
                # or scheduling another write transaction on an empty log.
                more = deleted == _CHANGE_PRUNE_LIMIT and db.execute(
                    'SELECT 1 FROM adr001_vec_changes WHERE seq<=? LIMIT 1', (consumed,),
                ).fetchone() is not None
                db.commit()
            if not more:
                self._pruned_change_seq = consumed
            return True
        except sqlite3.OperationalError:
            # Keep the old watermark so even an otherwise idle poll retries.
            return False

    def _reconcile_expired_procedural(self):
        from contextlib import closing
        import sqlite3
        if not self._procedural_expiries:
            return False, None
        now_wall = time.time()
        expired = [rid for rid, exp in self._procedural_expiries.items() if exp <= now_wall]
        if not expired:
            return False, None
        try:
            with closing(self._vector_db()) as db:
                live = {r['rowid'] for r in self._universe(db, expired, rowids_only=True)}
            dead = set(expired) - live
            revoked = self._revoke_rowids(dead) if dead else False
            for rid in dead:
                self._procedural_expiries.pop(rid, None)
                self._live_dirty_rowids.discard(rid)
                self._retry_rows.pop(rid, None)
            return revoked, None
        except sqlite3.OperationalError:
            return False, 'LOCKED'

    def _consume_change_log(self, model, *, change_limit):
        """Read up to change_limit rows from adr001_vec_changes in O(change_limit),
        immediately revoking deleted/superseded/stale rows and queuing live dirty rowids."""
        from contextlib import closing
        import sqlite3
        if self._change_seq is None:
            return False, 0, None
        if len(self._live_dirty_rowids) >= change_limit:
            return False, 0, None
        room = max(1, change_limit - len(self._live_dirty_rowids))
        try:
            with closing(self._vector_db()) as db:
                try:
                    rows = db.execute(
                        'SELECT seq,mem_rowid,kind FROM adr001_vec_changes '
                        'WHERE seq>? ORDER BY seq ASC LIMIT ?',
                        (self._change_seq, room),
                    ).fetchall()
                except sqlite3.OperationalError as exc:
                    if 'no such table' in str(exc).lower():
                        self._change_seq = None
                        return False, 0, None
                    raise
                if not rows:
                    return False, 0, None
                batch_last_seq = rows[-1][0]
                latest_kind = {}
                for _seq, rid, kind in rows:
                    latest_kind[rid] = kind
                touched = sorted(latest_kind)
                live_rows = {r['rowid']: r for r in self._universe(db, touched)}
                dead_rowids = set()
                stale_identities = set()
                dirty_add = set()
                dirty_clear = set()
                retry_clear = set()
                adm_idx = self._admission_index()
                admission = self._admission
                for rid in touched:
                    row = live_rows.get(rid)
                    if row is None:
                        dead_rowids.add(rid)
                        dirty_clear.add(rid)
                        retry_clear.add(rid)
                        continue
                    targets = vector_targets_for_row(row['layer'], row['value'], row['body'], model)
                    expected_ids = {self._identity(t, rid, model, d) for t, _, d in targets}
                    all_admitted = True
                    for t, _, d in targets:
                        if self._admitted(db, row, t, d, model, admission) is None:
                            all_admitted = False
                            break
                    existing_ids = adm_idx.get(rid)
                    if existing_ids:
                        for ident in existing_ids:
                            if ident not in expected_ids or not all_admitted:
                                stale_identities.add(ident)
                    if all_admitted:
                        dirty_clear.add(rid)
                    else:
                        dirty_add.add(rid)
                        if rid in self._retry_rows:
                            if (latest_kind[rid] == 'vec_del'
                                    or sha(row['value']) != self._retry_rows[rid].get('value_sha')):
                                retry_clear.add(rid)
                revoked = False
                if dead_rowids or stale_identities:
                    with self._authority_lock:
                        to_drop = set(stale_identities)
                        if dead_rowids:
                            cur_idx = self._admission_index()
                            for rid in dead_rowids:
                                to_drop.update(cur_idx.get(rid, ()))
                        if to_drop:
                            retained = self._admission - to_drop
                            if retained != self._admission:
                                self._admission = retained
                                self._publication += 1
                                revoked = True
                    for rid in dead_rowids:
                        self._procedural_expiries.pop(rid, None)
                        self._pending_staged_rowids.discard(rid)
                for rid in retry_clear:
                    self._retry_rows.pop(rid, None)
                self._live_dirty_rowids -= dirty_clear
                self._live_dirty_rowids.update(dirty_add)
                if touched:
                    max_touched = touched[-1]
                    if self._live_high_water is None or max_touched > self._live_high_water:
                        self._live_high_water = max_touched
                self._change_seq = batch_last_seq
                if batch_last_seq > self._observed_change_seq:
                    self._observed_change_seq = batch_last_seq
                return revoked, len(rows), None
        except sqlite3.OperationalError:
            return False, 0, 'LOCKED'

    def _drain_staging(self, *, batch_size=32, reconcile_live_limit=None,
                       now=None, retry_base_delay=1.0, retry_max_delay=60.0,
                       retry_max_attempts=5):
        ingest_result = self.ingest_vectors(
            batch_size=batch_size,
            reconcile_live_limit=reconcile_live_limit,
        )
        status = ingest_result.get('status', '')
        if status == 'OK':
            admitted_rids = set(self._last_ingest_admitted_rowids)
            refused_rids = set(self._last_ingest_refused_rowids)
            self._pending_staged_rowids -= admitted_rids
            self._live_dirty_rowids -= admitted_rids
            for rid in admitted_rids:
                self._retry_rows.pop(rid, None)
            if self._pending_staged_rowids:
                adm_idx = self._admission_index()
                already = {rid for rid in self._pending_staged_rowids if rid in adm_idx}
                if already:
                    self._pending_staged_rowids -= already
                    self._live_dirty_rowids -= already
            if self._last_ingest_staged_count == 0 and self._pending_staged_rowids:
                admitted_all = set(self._admission_index())
                missing_pending = self._pending_staged_rowids - admitted_all
                self._pending_staged_rowids.clear()
                if missing_pending and now is not None:
                    self._record_retry_rows(
                        missing_pending, now, 'staging_missing',
                        base_delay=retry_base_delay, max_delay=retry_max_delay,
                        max_attempts=retry_max_attempts,
                    )
            elif refused_rids & self._pending_staged_rowids:
                lost = refused_rids & self._pending_staged_rowids
                self._pending_staged_rowids -= lost
                admitted_all = set(self._admission_index())
                retry_needed = lost - admitted_all
                if retry_needed and now is not None:
                    self._record_retry_rows(
                        retry_needed, now, 'ingest_refused',
                        base_delay=retry_base_delay, max_delay=retry_max_delay,
                        max_attempts=retry_max_attempts,
                    )
            self._staging_drain_pending = (
                bool(self._pending_staged_rowids)
                or self._last_ingest_has_more_staged
            )
        else:
            if self._pending_staged_rowids or status == 'LOCKED':
                self._staging_drain_pending = True
        self._update_committed_cursor()
        return ingest_result

    def _retry_backoff_map(self, now):
        return {
            rid: info['value_sha']
            for rid, info in self._retry_rows.items()
            if now < info['next_retry_at']
        }

    def _record_backfill_outcomes(self, now, *, retry_base_delay=1.0,
                                  retry_max_delay=60.0, retry_max_attempts=5):
        if self._last_backfill_unusable_rowids:
            self._record_retry_rows(
                self._last_backfill_unusable_rowids, now, 'unusable',
                self._last_backfill_unusable_shas,
                base_delay=retry_base_delay, max_delay=retry_max_delay,
                max_attempts=retry_max_attempts,
            )
        if self._last_backfill_staged_rowids:
            self._pending_staged_rowids.update(self._last_backfill_staged_rowids)
            self._staging_drain_pending = True

    def _highest_handled_rowid(self):
        handled = []
        if self._last_backfill_staged_rowids:
            handled.append(max(self._last_backfill_staged_rowids))
        if self._last_backfill_unusable_rowids:
            handled.append(max(self._last_backfill_unusable_rowids))
        return max(handled) if handled else None

    def _drain_made_progress(self, drain):
        return drain.get('status') == 'OK' and (
            drain.get('admitted', 0) > 0
            or drain.get('refused', 0) > 0
            or self._last_ingest_consumed_count > 0
        )

    def maintain_vectors(self, *, backfill_limit=32, coverage_refresh_interval=60.0,
                         allow_bulk=True, retry_base_delay=1.0, retry_max_delay=60.0,
                         retry_max_attempts=5, error_backoff_base=1.0,
                         error_backoff_max=15.0, reconcile_live_limit=256,
                         scan_limit=None):
        """One bounded maintenance tick for the server background loop (#1431).

        Separates the cheap O(1) live-change check (PRAGMA data_version + bounded
        adr001_vec_changes tracking) from duty-paced bulk catch-up. Persists
        outstanding live ranges and dirty rowids independently of token equality,
        rechecks observed boundaries before latching tokens, bounds examined work
        across both live and bulk paths, and preserves immediate revocation.
        coverage_refresh_interval is retained for caller compatibility. Full
        audits run at baseline boundaries rather than on a wall-clock timer.
        """
        self._require_writable('maintain_vectors')
        now = self._monotonic()
        effective_scan_limit = (
            scan_limit if (scan_limit is not None and scan_limit > 0)
            else max(backfill_limit * 4, 128)
        )
        change_scan_limit = max(backfill_limit * 2, 64)

        with self._vector_pin() as pin:
            denial = self._denial(pin)
        if denial is not None and denial != 'UNKNOWN_DIMENSION':
            self._reset_catchup_state(clear_baseline=True)
            cached = self._coverage_cache
            if cached is None or cached[0].get('status') != denial:
                self.refresh_vector_status()
            return {'action': 'denied', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': None, 'status': denial}

        model = self.serving_model()
        model_key = (id(self.embedder), model.model_id, model.contract_id,
                     model.binding, model.epoch)
        if self._catchup_model_key is not None and self._catchup_model_key != model_key:
            self._reset_catchup_state(clear_baseline=True)

        token_before = self._db_change_token()
        if token_before is None:
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': self._backfill_in_progress, 'missing': None, 'status': 'LOCKED'}
        # Check before the idle, active catch-up and tracked-delta paths. A
        # newer seq in a restored DB says nothing about its earlier rows.
        identity = token_before[:2]
        previous_identity = self._maintenance_db_identity
        if previous_identity is not None and identity != previous_identity:
            self._reset_catchup_state(clear_baseline=True)
            self._idle_ingest_marker = None
            self._coverage_cache = None
            if identity[1] != previous_identity[1]:
                with self._authority_lock:
                    self._admission = frozenset()
                    self._publication += 1
                self._procedural_expiries.clear()
        self._maintenance_db_identity = identity
        snapshot_before = self._snapshot(model)
        if (denial is None
                and not self._backfill_in_progress
                and not self._has_pending_live_work()
                and not self._has_expired_procedural()
                and self._maintenance_idle_marker == (token_before, snapshot_before)
                and self._coverage_cache is not None):
            if self._has_pending_prune():
                pruned = self._finalize_tick_token(model)
                self._mark_maintenance_idle(snapshot_before)
                return {'action': 'prune' if pruned else 'backoff', 'worked': pruned, 'bulk_worked': False,
                        'in_progress': self._has_pending_prune() or self._has_pending_live_work(),
                        'missing': 0, 'status': 'KNOWN' if pruned else 'LOCKED'}
            return {'action': 'idle', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': 0, 'status': 'KNOWN'}

        self._maintenance_idle_marker = None

        # Active catch-up / retry / drain state machine.
        if self._backfill_in_progress and denial is None:
            external_changed = token_before != self._last_maintenance_token
            pending_live = self._has_pending_live_work()
            expired_proc = self._has_expired_procedural()
            in_error_backoff = now < self._error_backoff_until

            # Cleanup also progresses during bulk cooldown and retry backoff.
            if in_error_backoff and not external_changed:
                if self._has_pending_prune():
                    self._finalize_tick_token(model)
                return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                        'in_progress': True, 'missing': None,
                        'status': self._last_error_status or 'BACKOFF'}
            if not allow_bulk and not external_changed and not pending_live and not expired_proc:
                if self._has_pending_prune():
                    self._finalize_tick_token(model)
                return {'action': 'paced', 'worked': False, 'bulk_worked': False,
                        'in_progress': True, 'missing': None, 'status': 'KNOWN'}

            budget = max(1, backfill_limit)
            live_worked = False
            bulk_worked = False
            did_db_work = self._has_pending_prune()
            last_status = 'OK'
            live_reconcile_limit = (
                0 if self._change_seq is not None
                else min(reconcile_live_limit, effective_scan_limit)
            )

            # Priority 1: Live changes (change-log revocations/dirty rowids, worker staging,
            # persisted append ranges) and pending staging drain.
            if external_changed or pending_live or expired_proc:
                did_db_work = True
                if expired_proc:
                    revoked_exp, exp_err = self._reconcile_expired_procedural()
                    if exp_err == 'LOCKED':
                        self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                        return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': 'LOCKED'}
                    if revoked_exp:
                        live_worked = True

                has_staged = self._staging_drain_pending
                max_rowid = self._observed_max_rowid
                if external_changed or self._staging_drain_pending or self._change_seq is None:
                    probed_staged, probed_max_rowid, probed_seq, probe_err = self._probe_live_state(model)
                    if probe_err == 'LOCKED':
                        self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                        return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': 'LOCKED'}
                    has_staged = has_staged or probed_staged
                    if probed_staged:
                        self._staging_drain_pending = True
                    if probed_max_rowid is not None:
                        max_rowid = probed_max_rowid
                        if self._observed_max_rowid is None or probed_max_rowid > self._observed_max_rowid:
                            self._observed_max_rowid = probed_max_rowid
                    if probed_seq is not None and probed_seq > self._observed_change_seq:
                        self._observed_change_seq = probed_seq

                # L0: Consume bounded change-log entries -> immediate revocations + dirty rowids.
                if (self._change_seq is not None
                        and (external_changed or self._observed_change_seq > self._change_seq)):
                    revoked_chg, _chg_cnt, chg_err = self._consume_change_log(
                        model, change_limit=change_scan_limit,
                    )
                    if chg_err == 'LOCKED':
                        self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                        return {'action': 'backoff', 'worked': live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': 'LOCKED'}
                    if revoked_chg:
                        self._clear_error_backoff()
                        live_worked = True
                    live_reconcile_limit = (
                        0 if self._change_seq is not None
                        else min(reconcile_live_limit, effective_scan_limit)
                    )

                # L1: Drain existing staging (worker-staged rows or leftover owner staging).
                if has_staged or self._staging_drain_pending:
                    drain = self._drain_staging(
                        batch_size=backfill_limit,
                        reconcile_live_limit=live_reconcile_limit,
                        now=now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    last_status = drain.get('status', 'OK')
                    if last_status != 'OK':
                        self._bump_error_backoff(now, last_status, error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        return {'action': 'backoff', 'worked': live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': last_status}
                    if self._drain_made_progress(drain):
                        self._clear_error_backoff()
                        live_worked = True
                        budget = max(0, budget - self._last_ingest_staged_count)
                    if self._staging_drain_pending:
                        self._finalize_tick_token(model)
                        return {'action': 'drain', 'worked': True, 'bulk_worked': allow_bulk,
                                'in_progress': True, 'missing': None, 'status': 'OK'}

                # L2: Backfill bounded batch of live dirty rowids from adr001_vec_changes.
                if self._live_dirty_rowids and budget > 0:
                    live_batch = sorted(self._live_dirty_rowids)[:budget]
                    stage = self.backfill_vectors(
                        rowids=live_batch, limit=len(live_batch), order='asc',
                        skip_rowids=self._pending_staged_rowids,
                        retry_value_shas=self._retry_backoff_map(now),
                    )
                    last_status = stage.get('status', 'OK')
                    self._record_backfill_outcomes(
                        now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    if last_status == 'OK':
                        if self._last_backfill_scan_completed:
                            failed_set = set(self._last_backfill_failed_rowids)
                            self._live_dirty_rowids -= (set(live_batch) - failed_set)
                        budget = max(0, budget - len(self._last_backfill_selected_rowids))
                        if stage.get('staged', 0) > 0:
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if drain.get('status') != 'OK':
                                self._bump_error_backoff(
                                    now, drain.get('status', 'LOCKED'),
                                    error_backoff_base, error_backoff_max,
                                )
                                self._finalize_tick_token(model)
                                return {'action': 'backoff', 'worked': True, 'bulk_worked': False,
                                        'in_progress': True, 'missing': None,
                                        'status': drain.get('status', 'LOCKED')}
                            self._clear_error_backoff()
                            live_worked = True
                        elif stage.get('unusable', 0) > 0:
                            live_worked = True
                    elif last_status in ('STAGING_FULL', 'LOCKED'):
                        self._live_dirty_rowids -= (
                            set(self._last_backfill_staged_rowids)
                            | set(self._last_backfill_unusable_rowids)
                        )
                        drained_ok = False
                        if last_status == 'STAGING_FULL':
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if self._drain_made_progress(drain):
                                drained_ok = True
                                self._clear_error_backoff()
                        if not drained_ok:
                            self._bump_error_backoff(
                                now, last_status, error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        return {'action': 'drain' if drained_ok else 'backoff',
                                'worked': drained_ok or live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None,
                                'status': 'OK' if drained_ok else last_status}

                # L2b: Persisted append range (_live_high_water, _observed_max_rowid]
                # (handles bursts > budget or mocked/legacy DBs without adr001_vec_changes).
                if (self._live_high_water is not None and self._observed_max_rowid is not None
                        and self._observed_max_rowid > self._live_high_water and budget > 0
                        and not (self._change_seq is not None and self._observed_change_seq > self._change_seq)):
                    stage = self.backfill_vectors(
                        limit=budget, scan_limit=effective_scan_limit,
                        after_rowid=self._live_high_water,
                        max_rowid=self._observed_max_rowid, use_cursor=True, order='asc',
                        skip_rowids=self._pending_staged_rowids,
                        retry_value_shas=self._retry_backoff_map(now),
                    )
                    last_status = stage.get('status', 'OK')
                    self._record_backfill_outcomes(
                        now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    if last_status == 'OK':
                        if self._last_backfill_eof or (
                                self._last_backfill_scanned_rowid is not None
                                and self._last_backfill_scanned_rowid >= self._observed_max_rowid):
                            self._live_high_water = self._observed_max_rowid
                        elif self._last_backfill_scanned_rowid is not None:
                            self._live_high_water = max(
                                self._live_high_water, self._last_backfill_scanned_rowid)
                        budget = max(0, budget - len(self._last_backfill_selected_rowids))
                        if stage.get('staged', 0) > 0:
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if drain.get('status') != 'OK':
                                self._bump_error_backoff(
                                    now, drain.get('status', 'LOCKED'),
                                    error_backoff_base, error_backoff_max,
                                )
                                self._finalize_tick_token(model)
                                return {'action': 'backoff', 'worked': True, 'bulk_worked': False,
                                        'in_progress': True, 'missing': None,
                                        'status': drain.get('status', 'LOCKED')}
                            self._clear_error_backoff()
                            live_worked = True
                        elif stage.get('unusable', 0) > 0:
                            live_worked = True
                    elif last_status in ('STAGING_FULL', 'LOCKED'):
                        handled = self._highest_handled_rowid()
                        if handled is not None:
                            self._live_high_water = max(self._live_high_water, handled)
                        drained_ok = False
                        if last_status == 'STAGING_FULL':
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if self._drain_made_progress(drain):
                                drained_ok = True
                                self._clear_error_backoff()
                        if not drained_ok:
                            self._bump_error_backoff(
                                now, last_status, error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        return {'action': 'drain' if drained_ok else 'backoff',
                                'worked': drained_ok or live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None,
                                'status': 'OK' if drained_ok else last_status}

                # L3: Bounded fallback behind-cursor slice ONLY when adr001_vec_changes is absent.
                behind_bound = self._bulk_high_water if self._bulk_scan_done else self._backfill_cursor
                if (self._change_seq is None and external_changed
                        and behind_bound is not None and budget > 0):
                    after_behind = self._behind_scan_cursor
                    if after_behind is not None and after_behind >= behind_bound:
                        after_behind = None
                    stage = self.backfill_vectors(
                        limit=budget, scan_limit=effective_scan_limit,
                        after_rowid=after_behind, max_rowid=behind_bound,
                        use_cursor=True, order='asc',
                        skip_rowids=self._pending_staged_rowids,
                        retry_value_shas=self._retry_backoff_map(now),
                    )
                    last_status = stage.get('status', 'OK')
                    self._record_backfill_outcomes(
                        now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    if last_status == 'OK':
                        if self._last_backfill_eof or (
                                self._last_backfill_scanned_rowid is not None
                                and self._last_backfill_scanned_rowid >= behind_bound):
                            self._behind_scan_cursor = None
                        else:
                            self._behind_scan_cursor = self._last_backfill_scanned_rowid
                        budget = max(0, budget - len(self._last_backfill_selected_rowids))
                        if stage.get('staged', 0) > 0:
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if drain.get('status') != 'OK':
                                self._bump_error_backoff(
                                    now, drain.get('status', 'LOCKED'),
                                    error_backoff_base, error_backoff_max,
                                )
                                self._finalize_tick_token(model)
                                return {'action': 'backoff', 'worked': True, 'bulk_worked': False,
                                        'in_progress': True, 'missing': None,
                                        'status': drain.get('status', 'LOCKED')}
                            self._clear_error_backoff()
                            live_worked = True
                    elif last_status in ('STAGING_FULL', 'LOCKED'):
                        drained_ok = False
                        if last_status == 'STAGING_FULL':
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=live_reconcile_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if self._drain_made_progress(drain):
                                drained_ok = True
                                self._clear_error_backoff()
                        if not drained_ok:
                            self._bump_error_backoff(
                                now, last_status, error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        return {'action': 'drain' if drained_ok else 'backoff',
                                'worked': drained_ok or live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None,
                                'status': 'OK' if drained_ok else last_status}

            # If bulk pacing cooldown is active, stop after handling live changes.
            if not allow_bulk:
                if did_db_work:
                    self._finalize_tick_token(model)
                self._update_committed_cursor()
                return {'action': 'live' if live_worked else 'paced',
                        'worked': live_worked, 'bulk_worked': False,
                        'in_progress': True, 'missing': None, 'status': last_status}

            if in_error_backoff:
                if did_db_work:
                    self._finalize_tick_token(model)
                return {'action': 'live' if live_worked else 'backoff',
                        'worked': live_worked, 'bulk_worked': False,
                        'in_progress': True, 'missing': None,
                        'status': self._last_error_status or 'BACKOFF'}

            # Priority 2: Bulk catch-up scan across (_backfill_cursor, _bulk_high_water],
            # bounded by scan_limit so examined rows stay O(scan_limit) per poll.
            if not self._bulk_scan_done and budget > 0:
                did_db_work = True
                # Keep the startup observation until the final audit. Even a
                # single missing tail row can take minutes of paced slices;
                # refreshing on a timer walks the entire corpus each minute.
                stage_result = self.backfill_vectors(
                    limit=budget, scan_limit=effective_scan_limit,
                    after_rowid=self._backfill_cursor,
                    max_rowid=self._bulk_high_water, use_cursor=True, order='asc',
                    skip_rowids=self._pending_staged_rowids,
                    retry_value_shas=self._retry_backoff_map(now),
                )
                last_status = stage_result.get('status', 'OK')
                self._record_backfill_outcomes(
                    now, retry_base_delay=retry_base_delay,
                    retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                )
                if last_status == 'OK':
                    eof = self._last_backfill_eof or (
                        self._bulk_high_water is not None
                        and self._last_backfill_scanned_rowid is not None
                        and self._last_backfill_scanned_rowid >= self._bulk_high_water
                    )
                    if eof:
                        self._bulk_scan_done = True
                        if self._bulk_high_water is not None:
                            self._backfill_cursor = self._bulk_high_water
                    elif self._last_backfill_scanned_rowid is not None:
                        self._backfill_cursor = self._last_backfill_scanned_rowid
                    budget = max(0, budget - len(self._last_backfill_selected_rowids))
                    if stage_result.get('staged', 0) > 0:
                        drain = self._drain_staging(
                            batch_size=backfill_limit,
                            reconcile_live_limit=reconcile_live_limit,
                            now=now, retry_base_delay=retry_base_delay,
                            retry_max_delay=retry_max_delay,
                            retry_max_attempts=retry_max_attempts,
                        )
                        if drain.get('status') != 'OK':
                            self._bump_error_backoff(
                                now, drain.get('status', 'LOCKED'),
                                error_backoff_base, error_backoff_max,
                            )
                            self._finalize_tick_token(model)
                            return {'action': 'backoff', 'worked': True, 'bulk_worked': True,
                                    'in_progress': True, 'missing': None,
                                    'status': drain.get('status', 'LOCKED')}
                        self._clear_error_backoff()
                        bulk_worked = True
                    elif stage_result.get('unusable', 0) > 0 or not eof:
                        bulk_worked = True
                elif last_status == 'STAGING_FULL':
                    handled = self._highest_handled_rowid()
                    if handled is not None:
                        self._backfill_cursor = (
                            handled if self._backfill_cursor is None
                            else max(self._backfill_cursor, handled)
                        )
                    drain = self._drain_staging(
                        batch_size=backfill_limit,
                        reconcile_live_limit=reconcile_live_limit,
                        now=now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    drained_ok = self._drain_made_progress(drain)
                    if drained_ok:
                        self._clear_error_backoff()
                    else:
                        self._bump_error_backoff(
                            now, 'STAGING_FULL', error_backoff_base, error_backoff_max)
                    self._finalize_tick_token(model)
                    self._update_committed_cursor()
                    return {'action': 'drain' if drained_ok else 'backoff',
                            'worked': drained_ok or live_worked, 'bulk_worked': drained_ok,
                            'in_progress': True, 'missing': None,
                            'status': 'OK' if drained_ok else 'STAGING_FULL'}
                else:
                    handled = self._highest_handled_rowid()
                    if handled is not None:
                        self._backfill_cursor = (
                            handled if self._backfill_cursor is None
                            else max(self._backfill_cursor, handled)
                        )
                    self._bump_error_backoff(
                        now, last_status, error_backoff_base, error_backoff_max)
                    self._finalize_tick_token(model)
                    self._update_committed_cursor()
                    return {'action': 'backoff', 'worked': live_worked, 'bulk_worked': False,
                            'in_progress': True, 'missing': None, 'status': last_status}

            # Priority 3: Bounded retries for previously unusable / refused rows once bulk scan hits EOF.
            if (self._bulk_scan_done and not self._staging_drain_pending
                    and not self._pending_staged_rowids and self._retry_rows):
                due = sorted(
                    rid for rid, info in self._retry_rows.items()
                    if now >= info['next_retry_at']
                )[:budget]
                if not due:
                    if did_db_work:
                        self._finalize_tick_token(model)
                    self._update_committed_cursor()
                    return {'action': 'live' if live_worked else 'backoff',
                            'worked': live_worked, 'bulk_worked': False,
                            'in_progress': True, 'missing': None,
                            'status': 'RETRY_BACKOFF' if not live_worked else last_status}
                if budget > 0:
                    did_db_work = True
                    stage_result = self.backfill_vectors(
                        rowids=due, limit=len(due), order='asc',
                    )
                    last_status = stage_result.get('status', 'OK')
                    if self._last_backfill_scan_completed:
                        selected_set = set(self._last_backfill_selected_rowids)
                        for rid in due:
                            if rid not in selected_set:
                                self._retry_rows.pop(rid, None)
                    self._record_backfill_outcomes(
                        now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    if last_status == 'OK':
                        if stage_result.get('staged', 0) > 0:
                            drain = self._drain_staging(
                                batch_size=backfill_limit,
                                reconcile_live_limit=reconcile_live_limit,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if drain.get('status') != 'OK':
                                self._bump_error_backoff(
                                    now, drain.get('status', 'LOCKED'),
                                    error_backoff_base, error_backoff_max,
                                )
                                self._finalize_tick_token(model)
                                return {'action': 'backoff', 'worked': True, 'bulk_worked': True,
                                        'in_progress': True, 'missing': None,
                                        'status': drain.get('status', 'LOCKED')}
                            self._clear_error_backoff()
                        bulk_worked = True
                    elif last_status == 'STAGING_FULL':
                        drain = self._drain_staging(
                            batch_size=backfill_limit,
                            reconcile_live_limit=reconcile_live_limit,
                            now=now, retry_base_delay=retry_base_delay,
                            retry_max_delay=retry_max_delay,
                            retry_max_attempts=retry_max_attempts,
                        )
                        drained_ok = self._drain_made_progress(drain)
                        if not drained_ok:
                            self._bump_error_backoff(
                                now, 'STAGING_FULL', error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        self._update_committed_cursor()
                        return {'action': 'drain' if drained_ok else 'backoff',
                                'worked': drained_ok or live_worked, 'bulk_worked': drained_ok,
                                'in_progress': True, 'missing': None,
                                'status': 'OK' if drained_ok else 'STAGING_FULL'}
                    else:
                        self._bump_error_backoff(
                            now, last_status, error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        self._update_committed_cursor()
                        return {'action': 'backoff', 'worked': live_worked, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': last_status}

            # Recheck boundary BEFORE deciding catch-up is finished so interleaved commits survive.
            if did_db_work:
                self._finalize_tick_token(model)
            self._update_committed_cursor()
            if (self._bulk_scan_done
                    and not self._pending_staged_rowids
                    and not self._staging_drain_pending
                    and not self._retry_rows
                    and not self._has_pending_live_work()):
                self._baseline_ready = True
                self._reset_catchup_state(clear_baseline=False)
            return {'action': 'backfill' if bulk_worked else ('live' if live_worked else 'paced'),
                    'worked': bool(bulk_worked or live_worked),
                    'bulk_worked': bulk_worked,
                    'in_progress': self._backfill_in_progress,
                    'missing': None, 'status': last_status}

        # Non-catch-up entry (startup, idle wake, or post-catch-up verification).
        if now < self._error_backoff_until and (
                token_before == self._last_maintenance_token
                and not self._has_pending_live_work()):
            if self._has_pending_prune():
                self._finalize_tick_token(model)
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': None,
                    'status': self._last_error_status or 'BACKOFF'}

        # Bounded O(changed) idle-wake path when baseline is already established.
        idle_external = (
            token_before != self._last_maintenance_token
            or self._has_pending_live_work()
            or self._has_expired_procedural()
        )
        ingest_result = None
        if (denial is None and self._baseline_ready and self._change_seq is not None
                and self._coverage_cache is not None and idle_external):
            if self._has_expired_procedural():
                _, exp_err = self._reconcile_expired_procedural()
                if exp_err == 'LOCKED':
                    self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                    return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                            'in_progress': False, 'missing': None, 'status': 'LOCKED'}
            has_staged, max_rowid, probed_seq, probe_err = self._probe_live_state(model)
            if probe_err == 'LOCKED':
                self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                        'in_progress': False, 'missing': None, 'status': 'LOCKED'}
            if max_rowid is not None and (self._observed_max_rowid is None or max_rowid > self._observed_max_rowid):
                self._observed_max_rowid = max_rowid
            if probed_seq is None:
                # A lost change log invalidates the incremental baseline.
                self._change_seq = None
            elif probed_seq > self._observed_change_seq:
                self._observed_change_seq = probed_seq
            if has_staged:
                self._staging_drain_pending = True

            has_tracked_delta = (
                has_staged
                or self._has_pending_live_work()
                or (probed_seq is not None and probed_seq > self._change_seq)
            )
            if has_tracked_delta:
                if self._change_seq is not None and self._observed_change_seq > self._change_seq:
                    _rev, _cnt, chg_err = self._consume_change_log(model, change_limit=change_scan_limit)
                    if chg_err == 'LOCKED':
                        self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                        return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                                'in_progress': False, 'missing': None, 'status': 'LOCKED'}
                if has_staged or self._staging_drain_pending:
                    ingest_result = self._drain_staging(
                        batch_size=backfill_limit, reconcile_live_limit=0,
                        now=now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    if ingest_result.get('status') == 'LOCKED':
                        self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                        self._finalize_tick_token(model)
                        return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                                'in_progress': False, 'missing': None, 'status': 'LOCKED'}
                    if self._staging_drain_pending:
                        self._backfill_in_progress = True
                        self._bulk_scan_done = True
                        self._bulk_high_water = self._live_high_water
                        self._catchup_model_key = model_key
                        self._finalize_tick_token(model)
                        return {'action': 'drain', 'worked': True, 'bulk_worked': False,
                                'in_progress': True, 'missing': None, 'status': 'OK'}
                if self._live_dirty_rowids:
                    live_batch = sorted(self._live_dirty_rowids)[:backfill_limit]
                    stage = self.backfill_vectors(
                        rowids=live_batch, limit=len(live_batch), order='asc',
                        skip_rowids=self._pending_staged_rowids,
                        retry_value_shas=self._retry_backoff_map(now),
                    )
                    stage_status = stage.get('status', 'OK')
                    self._record_backfill_outcomes(
                        now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                    )
                    action = 'backfill'
                    result_status = stage_status
                    if stage_status == 'OK':
                        if self._last_backfill_scan_completed:
                            self._live_dirty_rowids -= (set(live_batch) - set(self._last_backfill_failed_rowids))
                        if stage.get('staged', 0) > 0:
                            drain = self._drain_staging(
                                batch_size=backfill_limit, reconcile_live_limit=0,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if drain.get('status') != 'OK':
                                self._bump_error_backoff(
                                    now, drain.get('status', 'LOCKED'),
                                    error_backoff_base, error_backoff_max,
                                )
                                action = 'backoff'
                                result_status = drain.get('status', 'LOCKED')
                            else:
                                self._clear_error_backoff()
                    elif stage_status in ('STAGING_FULL', 'LOCKED'):
                        self._live_dirty_rowids -= (
                            set(self._last_backfill_staged_rowids)
                            | set(self._last_backfill_unusable_rowids)
                        )
                        drained_ok = False
                        if stage_status == 'STAGING_FULL':
                            drain = self._drain_staging(
                                batch_size=backfill_limit, reconcile_live_limit=0,
                                now=now, retry_base_delay=retry_base_delay,
                                retry_max_delay=retry_max_delay,
                                retry_max_attempts=retry_max_attempts,
                            )
                            if self._drain_made_progress(drain):
                                drained_ok = True
                                self._clear_error_backoff()
                        if not drained_ok:
                            self._bump_error_backoff(
                                now, stage_status, error_backoff_base, error_backoff_max)
                        action = 'drain' if drained_ok else 'backoff'
                        result_status = 'OK' if drained_ok else stage_status
                    self._finalize_tick_token(model)
                    more_work = (
                        self._has_pending_live_work()
                        or bool(self._pending_staged_rowids)
                        or bool(self._retry_rows)
                        or action == 'backoff'
                    )
                    if more_work:
                        self._backfill_in_progress = True
                        self._bulk_scan_done = True
                        self._bulk_high_water = self._live_high_water
                        self._catchup_model_key = model_key
                    return {'action': action, 'worked': action != 'backoff', 'bulk_worked': False,
                            'in_progress': self._backfill_in_progress,
                            'missing': None, 'status': result_status}
                if self._has_pending_live_work():
                    self._backfill_in_progress = True
                    self._bulk_scan_done = True
                    self._bulk_high_water = self._live_high_water
                    self._catchup_model_key = model_key
                    self._finalize_tick_token(model)
                    return {'action': 'live', 'worked': True, 'bulk_worked': False,
                            'in_progress': True, 'missing': None, 'status': 'OK'}

        if denial is None:
            confirmed = self._confirm_tracked_coverage(model, token_before, ingest_result)
            if confirmed is not None:
                return confirmed

        # Capture baseline boundary BEFORE full coverage/initial scan so concurrent writes survive.
        _, init_max_rowid, init_max_seq, init_probe_err = self._probe_live_state(model)
        if init_probe_err == 'LOCKED':
            self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': None, 'status': 'LOCKED'}

        if ingest_result is None:
            reconcile_on_entry = (
                0 if (self._baseline_ready and self._change_seq is not None and not idle_external)
                else None
            )
            ingest_result = self._drain_staging(
                batch_size=backfill_limit, reconcile_live_limit=reconcile_on_entry,
                now=now, retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
            )
        if ingest_result.get('status') == 'LOCKED':
            self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
            self._finalize_tick_token(model)
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': None, 'status': 'LOCKED'}

        if self._staging_drain_pending and denial is None:
            self._backfill_in_progress = True
            self._bulk_high_water = init_max_rowid
            self._live_high_water = init_max_rowid
            self._observed_max_rowid = init_max_rowid
            self._change_seq = init_max_seq
            self._observed_change_seq = init_max_seq or 0
            self._bulk_scan_done = False
            self._catchup_model_key = model_key
            self._finalize_tick_token(model)
            return {'action': 'drain', 'worked': True, 'bulk_worked': True,
                    'in_progress': True, 'missing': None, 'status': 'OK'}

        status = self.refresh_vector_status()
        if status.get('status') == 'VECTOR_DB_BUSY':
            self._bump_error_backoff(now, 'VECTOR_DB_BUSY', error_backoff_base, error_backoff_max)
            self._finalize_tick_token(model)
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': None, 'status': 'VECTOR_DB_BUSY'}

        if status.get('missing') or status.get('status') == 'UNKNOWN_DIMENSION':
            stage_result = self.backfill_vectors(
                limit=backfill_limit, scan_limit=effective_scan_limit,
                after_rowid=self._backfill_cursor,
                max_rowid=init_max_rowid, use_cursor=True, order='asc',
            )
            model_after = self.serving_model()
            self._catchup_model_key = (
                id(self.embedder), model_after.model_id, model_after.contract_id,
                model_after.binding, model_after.epoch,
            )
            self._bulk_high_water = init_max_rowid
            self._live_high_water = init_max_rowid
            self._observed_max_rowid = init_max_rowid
            self._change_seq = init_max_seq
            self._observed_change_seq = init_max_seq or 0
            stage_status = stage_result.get('status', status.get('status', ''))
            self._record_backfill_outcomes(
                now, retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
            )

            if stage_status == 'OK':
                eof = self._last_backfill_eof or (
                    init_max_rowid is not None
                    and self._last_backfill_scanned_rowid is not None
                    and self._last_backfill_scanned_rowid >= init_max_rowid
                )
                self._bulk_scan_done = eof
                self._backfill_cursor = (
                    init_max_rowid if eof else self._last_backfill_scanned_rowid
                )
                action = 'backfill'
                worked = True
                result_status = 'OK'
                if stage_result.get('staged', 0) > 0:
                    drain = self._drain_staging(
                        batch_size=backfill_limit,
                        reconcile_live_limit=reconcile_live_limit,
                        now=now, retry_base_delay=retry_base_delay,
                        retry_max_delay=retry_max_delay,
                        retry_max_attempts=retry_max_attempts,
                    )
                    if drain.get('status') != 'OK':
                        self._bump_error_backoff(
                            now, drain.get('status', 'LOCKED'),
                            error_backoff_base, error_backoff_max,
                        )
                        action = 'backoff'
                        result_status = drain.get('status', 'LOCKED')
                    else:
                        self._clear_error_backoff()
                self._finalize_tick_token(model_after)
                self._update_committed_cursor()
                more_work = (
                    not self._bulk_scan_done
                    or bool(self._pending_staged_rowids)
                    or self._staging_drain_pending
                    or bool(self._retry_rows)
                    or self._has_pending_live_work()
                )
                if more_work:
                    self._backfill_in_progress = True
                else:
                    self._baseline_ready = True
                    self._reset_catchup_state(clear_baseline=False)
                return {'action': action, 'worked': worked, 'bulk_worked': True,
                        'in_progress': self._backfill_in_progress,
                        'missing': status.get('missing'), 'status': result_status}

            if stage_status == 'STAGING_FULL':
                handled = self._highest_handled_rowid()
                self._backfill_cursor = handled
                self._backfill_in_progress = True
                drain = self._drain_staging(
                    batch_size=backfill_limit,
                    reconcile_live_limit=reconcile_live_limit,
                    now=now, retry_base_delay=retry_base_delay,
                    retry_max_delay=retry_max_delay, retry_max_attempts=retry_max_attempts,
                )
                drained_ok = self._drain_made_progress(drain)
                if drained_ok:
                    self._clear_error_backoff()
                else:
                    self._bump_error_backoff(
                        now, 'STAGING_FULL', error_backoff_base, error_backoff_max)
                self._finalize_tick_token(model_after)
                self._update_committed_cursor()
                return {'action': 'drain' if drained_ok else 'backoff',
                        'worked': drained_ok, 'bulk_worked': drained_ok,
                        'in_progress': True, 'missing': status.get('missing'),
                        'status': 'OK' if drained_ok else 'STAGING_FULL'}

            if stage_status == 'LOCKED':
                handled = self._highest_handled_rowid()
                self._backfill_cursor = handled
                self._backfill_in_progress = True
                self._bump_error_backoff(now, 'LOCKED', error_backoff_base, error_backoff_max)
                self._finalize_tick_token(model_after)
                self._update_committed_cursor()
                return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                        'in_progress': True, 'missing': status.get('missing'),
                        'status': 'LOCKED'}

            self._reset_catchup_state(clear_baseline=True)
            self._bump_error_backoff(now, stage_status, error_backoff_base, error_backoff_max)
            self._finalize_tick_token(model_after)
            return {'action': 'backoff', 'worked': False, 'bulk_worked': False,
                    'in_progress': False, 'missing': status.get('missing'),
                    'status': stage_status}

        # A commit after the coverage snapshot may be invisible to both the
        # initial probe and the audit. Discard that baseline before pruning or
        # confirming it, so the next tick must audit again, even for a delete.
        if self._db_change_token() != token_before:
            self._reset_catchup_state(clear_baseline=True)
            self._coverage_cache = None
            return {'action': 'live', 'worked': True, 'bulk_worked': False,
                    'in_progress': True, 'missing': None, 'status': 'OK'}

        self._baseline_ready = True
        self._catchup_model_key = model_key
        if self._change_seq is None and init_max_seq is not None:
            self._change_seq = init_max_seq
        if init_max_seq is not None and init_max_seq > self._observed_change_seq:
            self._observed_change_seq = init_max_seq
        if init_max_rowid is not None:
            if self._live_high_water is None or init_max_rowid > self._live_high_water:
                self._live_high_water = init_max_rowid
            if self._observed_max_rowid is None or init_max_rowid > self._observed_max_rowid:
                self._observed_max_rowid = init_max_rowid
        self._reset_catchup_state(clear_baseline=False)
        snapshot_after = self._snapshot()
        self._last_maintenance_token = token_before
        if self._has_pending_prune():
            self._finalize_tick_token(model)
        cached = self._coverage_cache
        if (status.get('status') == 'KNOWN'
                and ingest_result.get('status') == 'OK'
                and ingest_result.get('admitted', 0) == 0
                and ingest_result.get('refused', 0) == 0
                and ingest_result.get('cleanup_pending', 0) == 0
                and cached is not None
                and cached[3] == snapshot_after):
            self._mark_maintenance_idle(snapshot_after)
        return {'action': 'refreshed', 'worked': True, 'bulk_worked': False,
                'in_progress': False, 'missing': status.get('missing'),
                'status': status.get('status', '')}

    def missing_vector_count(self):
        return self.vector_coverage()['missing']

    remaining_vector_count = missing_vector_count

    def _lazy_embed(self, candidates, deadline):
        # Maintenance owns inference/staging/commits. Never fsync on a response thread.
        return None
