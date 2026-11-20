"""Evaluate the legacy semantic+connected-component baseline against true instances."""
import argparse
import json
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from src.inference import InferenceEngine
    from src.instances.model import physical_pairs_and_attributes
    from src.instances.training import load_manifest_samples, sample_to_device, evaluate_cached_predictions
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', choices=['train','val','test'], default='val')
    p.add_argument('--ckpt', default=str(ROOT/'checkpoints/mfcadpp_full3000_best.pt'))
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--cache-dir', default=str(ROOT/'data/instance_cache'))
    a = p.parse_args()
    samples = load_manifest_samples(a.manifest,a.split,a.cache_dir)
    engine = InferenceEngine(a.ckpt, a.device, 'semantic')
    outputs = []
    with torch.no_grad():
        for sample in samples:
            prep,g,perm,inv = sample_to_device(sample,a.device)
            logits = engine.model(prep,g,perm,inv)
            pairs,_ = physical_pairs_and_attributes(g)
            cuts = (logits.argmax(-1)[pairs[0]] != logits.argmax(-1)[pairs[1]]).float()*40-20
            outputs.append(dict(semantic_logits=logits.cpu(),physical_pairs=pairs.cpu(),boundary_logits=cuts.cpu()))
    report = evaluate_cached_predictions(outputs,samples,'semantic',dict(score_threshold=.5,mask_threshold=.5,join_threshold=.5),diagnostics=True)
    report.update(split=a.split, source='legacy_semantic_connected_components_engineering_reference',
                  checkpoint_provenance=engine.provenance, manifest=a.manifest)
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['instances'],indent=2))


if __name__ == '__main__':
    main()
