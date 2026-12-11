#!/usr/bin/env python3
"""Stage local ONNX vectors. Workers never certify served coverage."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agent_crew.memory_hybrid import HybridMemoryStorage, StorageRole


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('db')
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    storage = HybridMemoryStorage(args.db, role=StorageRole.WORKER)
    try:
        result = storage.backfill_vectors(limit=args.limit, batch_size=args.batch_size)
        print(json.dumps(result, sort_keys=True))
        return 0 if result['status'] in ('OK','LOCKED','STAGING_FULL') else 1
    finally:
        storage.close()


if __name__ == '__main__':
    raise SystemExit(main())
