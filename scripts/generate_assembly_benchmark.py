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
    parser.add_argument('--profile', choices=('assembly', 'complex-housing', 'industrial-housing'),
                        default='assembly')
    parser.add_argument('--samples-per-family', type=int, help='Default is 10 for complex housing and 6 otherwise')
    parser.add_argument('--workers', type=int, default=1, help='Independent CAD processes for housing profiles')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reuse-train-val', type=Path, help='Copy existing audited train/val and regenerate only test')
    parser.add_argument('--test-family', type=int, help='New family number absent from the supplied source manifest')
    args = parser.parse_args()
    if args.profile != 'assembly':
        if args.reuse_train_val is not None or args.test_family is not None:
            parser.error('Choose a new output directory and generate all housing splits together')
        if args.profile == 'complex-housing':
            from src.dataset.complex_assembly_benchmark import generate_complex_benchmark as generate_housing
        else:
            from src.dataset.industrial_housing import generate_industrial_benchmark as generate_housing
        kwargs = {} if args.samples_per_family is None else dict(samples_per_family=args.samples_per_family)
        audit = generate_housing(args.output.resolve(), seed=args.seed, workers=args.workers, **kwargs)
    else:
        if args.workers != 1:
            parser.error('--workers applies to the housing profiles')
        audit = generate_benchmark(args.output.resolve(),
                                   samples_per_family=6 if args.samples_per_family is None else args.samples_per_family,
                                   seed=args.seed, reuse_train_val=args.reuse_train_val, test_family=args.test_family)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
