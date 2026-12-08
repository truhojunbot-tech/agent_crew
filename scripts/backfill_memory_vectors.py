"""Incremental ADR-001 vector backfill over the candidate layers (#741).

The only producer of vectors for new and revised rows: no write API embeds.
Selects effective rows in CANDIDATE_LAYERS whose vector is missing or whose
(model_id, content_sha) is stale, newest first, so a revision appended under
``<key>@v<n>-<uuid>`` is reached first. Bounded by --limit (rows),
--max-seconds (no new inference after that) and --max-passes. Every vector
goes through the one conditional write (row still effective, text hash and
model id unchanged) in a short transaction under a 50 ms busy timeout; a held
write lock skips the batch and ends the run instead of waiting. After each
pass one coverage snapshot decides: finished only when it shows 0 missing,
else another pass. Idempotent: rerunning embeds only what is still stale.

Embeds through AGENT_CREW_MEMORY_EMBED_ENDPOINT + AGENT_CREW_MEMORY_MODEL_ID
when set, else the local ONNX embedder (AGENT_CREW_MEMORY_ONNX_PATH +
AGENT_CREW_MEMORY_TOKENIZER_PATH, threads from AGENT_CREW_MEMORY_ONNX_THREADS).
The serving model identity and coverage always come from the configured
retrieval embedder (``configured_embedder()``), never replaced by the writer:
if retrieval identity/dimension is unknown or conflicting, no vectors are
written and coverage is reported as typed UNKNOWN or CONFLICT respectively.

Cron form (run under nice/ionice):
  backfill_memory_vectors.py --db <path> --limit 2000 --max-seconds 240

Prints one JSON line: embedded, skipped_locked, skipped_stale, failed,
stale_scanned (seen this run, not a completion claim), passes, finished, and
remaining + coverage from the final snapshot (null if it could not be read).
Exits 0, including when the lock was held or a bound was hit; exits 1 only
when the embedder failed and nothing was embedded.
"""
from __future__ import annotations

import argparse
import json
import time

from agent_crew import memory_hybrid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, help="ADR-001 SQLite database path")
    parser.add_argument("--limit", type=int, default=None,
                        help="maximum rows to embed this run")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="stop starting new inference after this many seconds")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="rows written per short transaction")
    parser.add_argument("--busy-timeout", type=float, default=1.0,
                        help="seconds a scan read waits on a lock (capped at 1); "
                             "vector writes always skip after 50 ms")
    parser.add_argument("--max-passes", type=int, default=memory_hybrid.BACKFILL_MAX_PASSES,
                        help="maximum newest-first scans until a snapshot shows 0 missing")
    args = parser.parse_args()
    retrieval_embedder = memory_hybrid.configured_embedder()
    write_embedder = memory_hybrid.configured_write_embedder() or retrieval_embedder
    if write_embedder is None:
        parser.error("set AGENT_CREW_MEMORY_EMBED_ENDPOINT and AGENT_CREW_MEMORY_MODEL_ID, "
                     "or AGENT_CREW_MEMORY_ONNX_PATH and AGENT_CREW_MEMORY_TOKENIZER_PATH")
    store = memory_hybrid.HybridMemoryStorage(
        args.db, embedder=retrieval_embedder, write_embedder=write_embedder
    )
    started = time.perf_counter()
    store.backfill_vectors(limit=args.limit, batch_size=args.batch_size,
                           max_seconds=args.max_seconds,
                           busy_timeout_seconds=args.busy_timeout,
                           max_passes=args.max_passes)
    wall = time.perf_counter() - started
    stats = store.last_backfill_stats
    print(json.dumps({"model_id": store.retrieval_model_id, **stats,
                      "wall_s": round(wall, 2),
                      "rows_per_s": round(stats["embedded"] / wall, 2) if wall else None},
                     sort_keys=True))
    return 1 if stats["failed"] and not stats["embedded"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
