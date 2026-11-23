"""STEP inference for the general models and the dedicated hole recognizer."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    from src.inference import create_inference_engine
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', '-i', required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--output', '-o')
    ap.add_argument('--model-variant', choices=['auto', 'semantic', 'boundary', 'query', 'hole', 'unified'], default='auto')
    ap.add_argument('--assembly-scope', choices=['whole', 'solid'], default='whole',
                    help='Unified recognition scope')
    ap.add_argument('--direct-local-graph', action='store_true', help='Build only the AAGs needed by solid scope')
    ap.add_argument('--fast-face-preprocessing', action='store_true', help='Use conservative FoV ray bounds in solid scope')
    ap.add_argument('--diagnostics', action='store_true')
    ap.add_argument('--mesh', action='store_true')
    ap.add_argument('--ground-truth')
    ap.add_argument('--device')
    args = ap.parse_args()
    if args.model_variant == 'unified' and not args.ckpt:
        ap.error('unified requires --ckpt with a unified checkpoint or a query checkpoint')
    if (args.direct_local_graph or args.fast_face_preprocessing) and args.assembly_scope != 'solid':
        ap.error('--direct-local-graph and --fast-face-preprocessing require --assembly-scope solid')
    engine = create_inference_engine(args.ckpt or ROOT/'checkpoints/mfcadpp_full3000_best.pt',
                                     args.device, args.model_variant, assembly_scope=args.assembly_scope,
                                     direct_local_graph=args.direct_local_graph,
                                     fast_face_preprocessing=args.fast_face_preprocessing)
    gt = json.loads(Path(args.ground_truth).read_text(encoding='utf-8')) if args.ground_truth else None
    result = engine.infer_part(args.input, args.diagnostics, args.mesh, gt)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    keys = ['part', 'num_faces', 'model_variant', 'instance_method', 'elapsed_ms', 'class_counts']
    if result['model_variant'] == 'hole':
        keys += ['num_holes', 'method_groups']
    if result['model_variant'] == 'unified':
        keys += ['assembly_scope', 'graph_origin', 'face_preprocessing_backend', 'capabilities']
    print(json.dumps({k: result[k] for k in keys}, ensure_ascii=False, indent=2))
    if args.model_variant != 'hole':
        print(f"Instances: {len(result['instances'])}")

if __name__ == '__main__':
    main()
