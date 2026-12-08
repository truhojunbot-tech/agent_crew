"""Resume ADR-001 vector backfill over the candidate layers.

Embeds through AGENT_CREW_MEMORY_EMBED_ENDPOINT + AGENT_CREW_MEMORY_MODEL_ID
when set, else the local ONNX embedder (AGENT_CREW_MEMORY_ONNX_PATH +
AGENT_CREW_MEMORY_TOKENIZER_PATH, threads from AGENT_CREW_MEMORY_ONNX_THREADS).
Each vector is committed in its own short transaction under a busy timeout and
rows current for (model_id, content_sha) are skipped, so interrupting and
rerunning is safe. Rows/s and wall time are reported.
"""
from __future__ import annotations

import argparse
import json
import time

from agent_crew import memory_hybrid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="ADR-001 SQLite database path")
    parser.add_argument("--limit", type=int, default=None,
                        help="maximum vectors to write this run")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    embedder = memory_hybrid.configured_write_embedder() or memory_hybrid.configured_embedder()
    if embedder is None:
        parser.error("set AGENT_CREW_MEMORY_EMBED_ENDPOINT and AGENT_CREW_MEMORY_MODEL_ID, "
                     "or AGENT_CREW_MEMORY_ONNX_PATH and AGENT_CREW_MEMORY_TOKENIZER_PATH")
    store = memory_hybrid.HybridMemoryStorage(args.db, embedder=embedder)
    started = time.perf_counter()
    written = store.backfill_vectors(limit=args.limit, batch_size=args.batch_size)
    wall = time.perf_counter() - started
    stats = store.last_backfill_stats
    print(json.dumps({"model_id": store.model_id, "written": written,
                      "failed": stats["failed"], "remaining": stats["remaining"],
                      "wall_s": round(wall, 1),
                      "rows_per_s": round(written / wall, 2) if wall else None},
                     sort_keys=True))
    return 1 if stats["remaining"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
