#!/usr/bin/env python3
"""Score ADR-001 ONNX embedders through A2 retrieval on a copied SQLite DB.

No runtime configuration or source memory database is written. The frozen eval
set is checked before model downloads and before any scoring begins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_crew.memory_hybrid import (
    CoverageStatus, HybridMemoryStorage, _content_sha_with_prefix, _dot,
    _onnx_output_dimension, _parse_usable_vector, probe_local_serving_model,
    usable_vector,
)
from agent_crew.memory_runtime import MemoryScope

EVAL_SHA256 = "0bdb218d0c8e6ba3da8202c19201fee52a9605664ebe3ea4fb1d5de92de4ac61"
EVAL_PATH = Path.home() / "alfred/instances/Quota/eval/adr001_eval_set_20261009.json"
MEMORY_DB = Path.home() / ".agent_crew/memory/adr001_memory.db"
MODEL_IDS = (
    "intfloat/multilingual-e5-small",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "BAAI/bge-m3",
    "all-MiniLM-L6-v2",
    "lexical_only",
)


def load_eval_set(path: Path, expected_sha: str = EVAL_SHA256) -> dict:
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"eval-set sha256 mismatch: expected {expected_sha}, got {actual}")
    data = json.loads(raw)
    if len(data.get("owner_cases", ())) != 17 or len(data.get("task_cases", ())) != 24:
        # Small synthetic fixtures remain useful to callers/tests when they
        # explicitly supply their own hash; the production hash is frozen.
        if expected_sha == EVAL_SHA256:
            raise ValueError("frozen eval set must contain 17 owner and 24 task cases")
    return data


def copy_database(source: Path, destination: Path) -> None:
    """Use SQLite's online backup so a live WAL snapshot is internally sound."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination memory DB must differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as original:
        with sqlite3.connect(destination) as copy:
            original.backup(copy)


def expected_keys(case: dict) -> list[str]:
    return [item["ref"] if isinstance(item, dict) else item
            for item in case["expected"]]


def score_hit(expected: list, response: dict) -> bool:
    """Case-level recall: any exact expected memory key in head or middle."""
    gold = {item["ref"] if isinstance(item, dict) else item for item in expected}
    return bool(gold.intersection(row["key"] for row in
                                  response["head"] + response["middle"]))


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(.95 * len(ordered)) - 1]


def choose_model(rows: list[dict]) -> dict | None:
    lexical = next((r for r in rows if r["model_id"] == "lexical_only"), None)
    if lexical is None:
        return None
    eligible = [r for r in rows if not r.get("scoring_refused")
                and r.get("status") not in (CoverageStatus.UNKNOWN, CoverageStatus.CONFLICT)
                and r.get("p95_retrieve_ms") is not None
                and r["p95_retrieve_ms"] <= 300
                and r["owner_hits"] > lexical["owner_hits"]
                and r["task_hits"] > lexical["task_hits"]
                and r["model_id"] != "lexical_only"]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (
        r["owner_hits"] + r["task_hits"], r["task_hits"], r["owner_hits"],
        -r["p95_retrieve_ms"], -r["model_size_bytes"]))


class EvalOnnxEmbedder:
    """CPU ONNX mean pooling with A2's callable/model_id contract."""

    def __init__(self, model_path: Path, tokenizer_path: Path, model_id: str,
                 query_texts: set[str]):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.model_id = model_id
        self.query_texts = query_texts
        self.timings_ms: list[float] = []
        # Trusted local ONNX static output shape only (never AGENT_CREW_MEMORY_EMBED_DIM).
        self.dimension = _onnx_output_dimension(self.session)

    def __call__(self, text: str):
        import numpy as np

        started = time.perf_counter()
        if self.model_id == "intfloat/multilingual-e5-small":
            text = ("query: " if text in self.query_texts else "passage: ") + text
        encoded = self.tokenizer.encode(text)
        ids = np.asarray([encoded.ids[:256]], dtype=np.int64)
        mask = np.ones_like(ids)
        segments = np.zeros_like(ids)
        feeds = {meta.name: (mask if "mask" in meta.name else
                             segments if "token_type" in meta.name else ids)
                 for meta in self.session.get_inputs()}
        output = self.session.run(None, feeds)[0]
        if output.ndim == 3:
            vector = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        elif output.ndim == 2:
            vector = output
        else:
            raise ValueError(f"unexpected ONNX output shape {output.shape}")
        vector = vector[0].astype(np.float32)
        self.timings_ms.append((time.perf_counter() - started) * 1000)
        return vector

    def embed_many(self, texts: list[str]):
        """Batch corpus passages for the offline warmup, without retrieval timing."""
        import numpy as np

        if self.model_id == "intfloat/multilingual-e5-small":
            texts = ["passage: " + text for text in texts]
        encoded = [self.tokenizer.encode(text).ids[:256] for text in texts]
        width = max(map(len, encoded))
        ids = np.zeros((len(encoded), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for index, tokens in enumerate(encoded):
            ids[index, :len(tokens)] = tokens
            mask[index, :len(tokens)] = 1
        segments = np.zeros_like(ids)
        feeds = {meta.name: (mask if "mask" in meta.name else
                             segments if "token_type" in meta.name else ids)
                 for meta in self.session.get_inputs()}
        output = self.session.run(None, feeds)[0]
        if output.ndim == 3:
            vectors = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        elif output.ndim == 2:
            vectors = output
        else:
            raise ValueError(f"unexpected ONNX output shape {output.shape}")
        return vectors.astype(np.float32)


def download_model(model_id: str, cache_dir: Path, query_texts: set[str]):
    if model_id == "lexical_only":
        return None, 0
    if model_id == "all-MiniLM-L6-v2":
        directory = Path.home() / ".cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx"
        model, tokenizer = directory / "model.onnx", directory / "tokenizer.json"
        if not model.is_file() or not tokenizer.is_file():
            from huggingface_hub import hf_hub_download

            repo = "sentence-transformers/all-MiniLM-L6-v2"
            model = Path(hf_hub_download(repo, "onnx/model.onnx",
                                         cache_dir=str(cache_dir)))
            tokenizer = Path(hf_hub_download(repo, "tokenizer.json",
                                             cache_dir=str(cache_dir)))
    else:
        from huggingface_hub import hf_hub_download

        names = ["onnx/model.onnx", "tokenizer.json"]
        if model_id == "BAAI/bge-m3":
            names.append("onnx/model.onnx_data")
        paths = [Path(hf_hub_download(model_id, name, cache_dir=str(cache_dir)))
                 for name in names]
        model, tokenizer = paths[0], paths[1]
    if not model.is_file() or not tokenizer.is_file():
        raise FileNotFoundError(f"ONNX model/tokenizer unavailable for {model_id}")
    size = model.stat().st_size + tokenizer.stat().st_size
    external = model.parent / "model.onnx_data"
    if external.is_file():
        size += external.stat().st_size
    return EvalOnnxEmbedder(model, tokenizer, model_id, query_texts), size


def count_available_keys(source: Path, cases: list[dict]) -> int:
    """Report corpus coverage separately from retrieval recall."""
    return sum(bool(resolve_expected_keys(source, case)) for case in cases)


def resolve_expected_keys(source: Path, case: dict) -> list[str]:
    """Map frozen source references to actual ADR-001 keys (as in the corpus audit)."""
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as db:
        rows = [(key, json.loads(value)) for key, value in db.execute(
            "SELECT key,value FROM adr001_memory")]
    keys = set()
    for expected in case["expected"]:
        ref = expected["ref"] if isinstance(expected, dict) else expected
        kind = expected.get("source_kind") if isinstance(expected, dict) else None
        direct = ref.removeprefix("adr001:")
        keys.update(key for key, value in rows
                    if key == direct or value.get("source_ref") == ref)
        if kind == "issue_or_pr":
            project_match = re.search(
                r"(?:github\.com/[^/]+/([^/]+)/(?:issues|pull)/|^([\w-]+) )", ref)
            project = ((project_match.group(1) or project_match.group(2))
                       if project_match else case["project"])
            number_match = re.search(r"(?:issue(?:s)?|PR|pull)/?\s*#?(\d+)",
                                     ref, re.I)
            if number_match:
                field = ("pr_number" if re.search(r"\bPR\b|/pull/", ref, re.I)
                         else "issue")
                keys.update(key for key, value in rows
                            if value.get("kind") == "task_outcome"
                            and value.get("project") == project
                            and str(value.get(field) or "") == number_match.group(1))
        elif kind == "lineage_finding":
            task_ids = set(re.findall(r"\b(?:review|impl|fix-review)-[\w-]+", ref))
            keys.update(key for key, value in rows
                        if value.get("kind") == "task_outcome"
                        and value.get("project") == case["project"]
                        and value.get("task_id") in task_ids)
    return sorted(keys)


def preembed_vectors(
    db_path: Path,
    embedder,
    model_id: str,
    batch_size: int = 128,
    *,
    probe_text: str = "",
    storage: HybridMemoryStorage | None = None,
) -> dict:
    """Populate every copied row before scoring; no retrieval deadline applies.

    Establishes the serving dimension through the single local authority
    (trusted local metadata or validated local probe output), never from a
    stored BLOB, keeps CONFLICT and UNKNOWN distinct, and verifies actual
    ranking usability against the validated probe before certifying coverage.
    """
    with sqlite3.connect(db_path) as db:
        rows = db.execute("SELECT m.rowid, f.body, v.model_id, v.content_sha, v.vec "
                          "FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid "
                          "LEFT JOIN adr001_vec v ON v.rowid=m.rowid ORDER BY m.rowid").fetchall()
        total = len(rows)
        if embedder is None:
            return {"embedded": 0, "total": total}
        effective_probe = probe_text or (rows[0][1] if rows else "probe")
        serving, q_parsed, reason = probe_local_serving_model(
            embedder, model_id, effective_probe, storage=storage
        )
        if serving.is_conflict:
            return {
                "status": CoverageStatus.CONFLICT,
                "reason": reason or "CONFLICTING_DIMENSION",
                "embedded": None,
                "total": total,
            }
        if not serving.is_known or q_parsed is None:
            return {
                "status": CoverageStatus.UNKNOWN,
                "reason": reason or "UNKNOWN_DIMENSION",
                "embedded": None,
                "total": total,
            }
        missing = []
        for rowid, body, stored_model, stored_sha, stored_vec in rows:
            digest = _content_sha_with_prefix(body, serving.passage_prefix)
            if not usable_vector((stored_model, stored_sha, stored_vec), serving,
                                 expected_sha=digest):
                if stored_model == model_id and stored_sha == digest:
                    return {
                        "status": CoverageStatus.UNKNOWN,
                        "reason": "CACHED_VECTOR_UNUSABLE",
                        "embedded": None,
                        "total": total,
                    }
                missing.append((rowid, body, digest))
        # Length buckets avoid padding short passages to a long neighbor.
        missing.sort(key=lambda row: len(row[1]))
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset:offset + batch_size]
            texts = [body for _, body, _ in batch]
            vectors = (embedder.embed_many(texts) if hasattr(embedder, "embed_many")
                       else [embedder(text) for text in texts])
            if len(vectors) != len(batch):
                raise ValueError("embedder returned incomplete corpus batch")
            values = []
            for (rowid, _, digest), vector in zip(batch, vectors):
                parsed = _parse_usable_vector((model_id, digest, vector), serving,
                                              expected_sha=digest)
                if parsed is None:
                    return {
                        "status": CoverageStatus.UNKNOWN,
                        "reason": "UNUSABLE_EMBEDDING",
                        "embedded": None,
                        "total": total,
                    }
                packed, _ = parsed
                values.append((rowid, model_id, digest, packed.tobytes()))
            db.executemany("INSERT INTO adr001_vec(rowid,model_id,content_sha,vec) "
                           "VALUES(?,?,?,?) ON CONFLICT(rowid) DO UPDATE SET "
                           "model_id=excluded.model_id,content_sha=excluded.content_sha,"
                           "vec=excluded.vec", values)
            db.commit()
        check_rows = db.execute("SELECT f.body, v.model_id, v.content_sha, v.vec "
                                "FROM adr001_memory m JOIN adr001_fts f ON f.rowid=m.rowid "
                                "LEFT JOIN adr001_vec v ON v.rowid=m.rowid").fetchall()
        q_vec, q_norm = q_parsed
        embedded = 0
        for body, stored_model, stored_sha, stored_vec in check_rows:
            expected_sha = _content_sha_with_prefix(body, serving.passage_prefix)
            parsed = _parse_usable_vector((stored_model, stored_sha, stored_vec), serving,
                                          expected_sha=expected_sha)
            if parsed is None:
                continue
            vec, vnorm = parsed
            score = _dot(q_vec, vec) / (q_norm * vnorm)
            if math.isfinite(score):
                embedded += 1
        if embedded != total:
            return {
                "status": CoverageStatus.UNKNOWN,
                "reason": "RANKING_UNUSABLE",
                "embedded": None,
                "total": total,
            }
    return {"embedded": embedded, "total": total}


def score_model(source: Path, workdir: Path, model_id: str, data: dict,
                cache_dir: Path, *, k: int, byte_budget: int,
                resume: bool = False) -> dict:
    db_path = workdir / (model_id.replace("/", "_") + ".db")
    if not resume or not db_path.exists():
        copy_database(source, db_path)
    cases = data["owner_cases"] + data["task_cases"]
    embedder, size = download_model(model_id, cache_dir,
                                    {case["query"] for case in cases})
    storage = HybridMemoryStorage(str(db_path), embedder=embedder)
    probe_text = cases[0]["query"] if cases else "probe"
    coverage = preembed_vectors(
        db_path, embedder, storage.retrieval_model_id,
        probe_text=probe_text, storage=storage,
    )
    if embedder is not None and coverage.get("status") in (
        CoverageStatus.UNKNOWN, CoverageStatus.CONFLICT
    ):
        return {"model_id": model_id, "status": coverage["status"],
                "reason": coverage.get("reason", ""), "scoring_refused": True,
                "owner_hits": None, "task_hits": None,
                "p95_embed_ms": None, "p95_retrieve_ms": None,
                "model_size_bytes": size, "retrieval_modes": {},
                "fallback_count": storage.fallback_count,
                "vector_coverage": coverage}
    hits = {"owner_cases": 0, "task_cases": 0}
    expected_by_case = {id(case): resolve_expected_keys(db_path, case)
                        for case in cases}
    latencies: list[float] = []
    modes: dict[str, int] = {}
    for group in ("owner_cases", "task_cases"):
        for case in data[group]:
            response = storage.retrieve_ranked(
                MemoryScope(project=case["project"]), case["query"],
                "eval", k, byte_budget)
            hits[group] += int(score_hit(expected_by_case[id(case)], response))
            latencies.append(response["latency_ms"])
            modes[response["mode"]] = modes.get(response["mode"], 0) + 1
    return {"model_id": model_id, "owner_hits": hits["owner_cases"],
            "task_hits": hits["task_cases"], "p95_embed_ms":
            p95(getattr(embedder, "timings_ms", [])) if embedder else None,
            "p95_retrieve_ms": p95(latencies), "model_size_bytes": size,
            "retrieval_modes": modes, "fallback_count": storage.fallback_count,
            "vector_coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=MEMORY_DB)
    parser.add_argument("--eval-set", type=Path, default=EVAL_PATH)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path,
                        help="reuse a temporary snapshot and completed per-model copies")
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=MODEL_IDS)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--byte-budget", type=int, default=65536)
    args = parser.parse_args()
    data = load_eval_set(args.eval_set)
    if args.k <= 0 or args.byte_budget <= 0:
        parser.error("--k and --byte-budget must be positive")
    with tempfile.TemporaryDirectory(prefix="adr001-embed-eval-") as tmp:
        # Freeze one online snapshot before scoring so every model sees the
        # same corpus even if the live source receives new memory rows.
        workdir = args.resume_dir or Path(tmp)
        snapshot = workdir / "source-snapshot.db"
        if args.resume_dir:
            if not snapshot.is_file():
                parser.error("--resume-dir requires source-snapshot.db")
        else:
            copy_database(args.db, snapshot)
        coverage = {group: count_available_keys(snapshot, data[group])
                    for group in ("owner_cases", "task_cases")}
        rows = [score_model(snapshot, workdir, model, data, args.cache_dir,
                            k=args.k, byte_budget=args.byte_budget,
                            resume=bool(args.resume_dir))
                for model in args.models]
    report = {"eval_sha256": EVAL_SHA256, "source_db": str(args.db),
              "k": args.k, "byte_budget": args.byte_budget,
              "corpus_available_cases": coverage, "rows": rows,
              "chosen_model_id": (choose_model(rows) or {}).get("model_id")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
