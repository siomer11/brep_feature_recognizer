"""Train real instance supervision, or explicitly evaluate a frozen test split.

Examples:
  python scripts/train_instances.py --manifest outputs/mfinstseg_manifest.json --variant query --epochs 80 --output-dir outputs/query
  python scripts/train_instances.py --manifest outputs/mfinstseg_manifest.json --evaluate-test --checkpoint outputs/query/best.pt --output-dir outputs/query
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from src.instances.training import evaluate_test_from_manifest, train_from_manifest


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--subtype-supplement-manifest",
                        help="Audited supplement for training and separate subtype calibration")
    parser.add_argument("--variant", choices=("semantic", "boundary", "query", "unified"), default="query")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "instance_cache"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-queries", type=int, default=64)
    parser.add_argument("--assembly-scope", choices=("whole", "solid"),
                        help="Train per complete part or independently per solid; tests use checkpoint scope")
    parser.add_argument("--pretrained-backbone")
    parser.add_argument("--initialize-query", help="Query checkpoint fitted on this training partition")
    parser.add_argument("--resize-query-initialization", action="store_true",
                        help="Explicitly expand query embeddings during training using --seed")
    parser.add_argument("--no-hole-subtypes", action="store_true", help="Unified ablation with geometry and no subtype head")
    parser.add_argument("--hole-metrics", action="store_true", help="Report hole-family metrics for the query baseline")
    parser.add_argument("--compact", action="store_true", help="Use a smaller backbone and decoder for pipeline experiments")
    parser.add_argument("--separate-relations", action="store_true")
    parser.add_argument("--no-absolute-position", action="store_true")
    parser.add_argument("--multiscale-physical-attention", action="store_true",
                        help="Use one- and three-hop physical neighborhoods in the face attention heads")
    parser.add_argument("--solid-geo-normalization", action="store_true",
                        help="Normalize the analytic face stream by each solid's area and centroid")
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--freeze-backbone", action="store_true", help="Diagnostic run; recorded in provenance")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--evaluate-test", action="store_true", help="Explicitly access locked test using frozen thresholds")
    parser.add_argument("--checkpoint")
    parser.add_argument("--external-evaluation", action="store_true", help="Declare an independent actual-part evaluation manifest")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.checkpoint and not args.evaluate_test:
        parser.error("--checkpoint is for --evaluate-test; training starts clean or from --pretrained-backbone")
    if args.external_evaluation and not args.evaluate_test:
        parser.error("--external-evaluation requires --evaluate-test")
    if args.subtype_supplement_manifest and args.evaluate_test:
        parser.error("--subtype-supplement-manifest is only used during training")
    if args.initialize_query and (args.variant != "unified" or args.pretrained_backbone or args.compact or args.evaluate_test):
        parser.error("--initialize-query requires unified mode and loads the query architecture and weights")
    if args.initialize_query and (args.multiscale_physical_attention or args.solid_geo_normalization):
        parser.error("Housing architecture ablations require a clean initialization")
    if args.resize_query_initialization and not args.initialize_query:
        parser.error("--resize-query-initialization requires --initialize-query in training")
    if args.no_hole_subtypes and args.variant != "unified":
        parser.error("--no-hole-subtypes requires unified mode")
    result = evaluate_test_from_manifest(args) if args.evaluate_test else train_from_manifest(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
