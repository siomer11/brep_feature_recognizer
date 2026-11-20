"""Reproducible train-split-only masked pretraining (random or salient)."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from src.instances.training import load_manifest_samples, manifest_digest
    from src.instances.data import file_sha256
    from src.instances.pretraining import MaskedAttributeAutoencoder, choose_mask, training_statistics
    from src.encoding.transformer_encoder import BRepTopologyBackbone
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--strategy', choices=['random', 'salient'], default='random')
    p.add_argument('--mask-ratio', type=float, default=.7)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--cache-dir', default=str(ROOT/'outputs/instance_cache'))
    a = p.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    samples = load_manifest_samples(a.manifest, 'train', a.cache_dir)
    if not samples:
        raise ValueError('No training samples')
    means, scales = training_statistics(samples)
    model = MaskedAttributeAutoencoder(BRepTopologyBackbone(), means, scales).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    target = Path(a.output_dir)
    target.mkdir(parents=True, exist_ok=True)
    provenance = dict(stage='masked_attribute_pretraining', strategy=a.strategy, mask_ratio=a.mask_ratio,
        manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
        source_manifest_digest=manifest_digest(a.manifest),
        train_step_hashes=[file_sha256(s['step_path']) for s in samples],
        training_parts=[s.get('part_id', s.get('part_name')) for s in samples], seed=a.seed,
        split='train', source_split='train',
        training_fingerprints=[s.get('fingerprint', s.get('metadata', {})) for s in samples],
        method='five_stream_attribute_reconstruction_adaptation')
    with (target/'history.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(a.epochs):
            random.shuffle(samples)
            loss_sum = 0.
            model.train()
            for sample in samples:
                prep = {k: v.to(a.device) for k, v in sample['prep_inputs'].items()}
                graph = {k: v.to(a.device) for k, v in sample['aag_inputs'].items()}
                mask = choose_mask(prep, a.mask_ratio, a.strategy)
                loss, _ = model(prep, graph, sample['dfs_perm'].to(a.device), sample['dfs_inv_perm'].to(a.device), mask)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite reconstruction loss')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                loss_sum += loss.item()
            row = dict(epoch=epoch+1, loss=loss_sum/len(samples))
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
    torch.save(dict(backbone_state_dict=model.backbone.state_dict(), provenance=provenance,
                    config=vars(a)), target/'backbone.pt')
    (target/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
