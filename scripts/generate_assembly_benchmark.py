"""Generate an independently labelled, family-separated STEP assembly benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.assembly_benchmark import generate_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples-per-family', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reuse-train-val', type=Path, help='Copy existing audited train/val and regenerate only test')
    parser.add_argument('--test-family', type=int, help='New family number absent from the supplied source manifest')
    args = parser.parse_args()
    audit = generate_benchmark(args.output.resolve(), samples_per_family=args.samples_per_family, seed=args.seed,
                               reuse_train_val=args.reuse_train_val, test_family=args.test_family)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
