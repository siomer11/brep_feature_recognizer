"""One-part optimization diagnostic, explicitly not a generalization experiment."""
from pathlib import Path
import argparse
import json
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from src.instances.training import load_manifest_samples, sample_to_device, seed_everything, file_sha256
    from src.instances.model import InstanceRecognizer, required_num_queries
    from src.instances.losses import instance_loss
    from src.instances.decoding import decode_predictions
    from src.instances.metrics import evaluate_instances
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cache-dir', default=str(ROOT/'data/instance_cache'))
    p.add_argument('--require-disconnected', action='store_true')
    a = p.parse_args()
    seed_everything(a.seed)
    samples = load_manifest_samples(a.manifest, 'train', a.cache_dir)
    if not samples or a.steps < 1:
        raise ValueError('Positive steps and nonempty train split required')
    def has_disconnected_instance(sample):
        adjacency = sample['physical_adj']
        for instance in sample['gt_instances']:
            members = set(instance['face_ids'])
            seen, queue = {min(members)}, [min(members)]
            while queue:
                face = queue.pop()
                for neighbor in members-seen:
                    if adjacency[face, neighbor]:
                        seen.add(neighbor)
                        queue.append(neighbor)
            if seen != members:
                return True
        return False
    candidates = [sample for sample in samples if has_disconnected_instance(sample)] if a.require_disconnected else samples
    if not candidates:
        raise ValueError('No disconnected true instance in training split')
    sample = candidates[0]
    model = InstanceRecognizer(num_queries=required_num_queries([len(sample['gt_instances'])])).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    inputs = sample_to_device(sample, a.device)
    history = []
    thresholds = dict(score_threshold=.25, mask_threshold=.5, join_threshold=.5)
    for step in range(1, a.steps+1):
        model.train()
        output = model(*inputs)
        loss = instance_loss(output, sample['gt_face_labels'], sample['gt_instances'], sample['gt_inst_matrix'])['total']
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                predictions = decode_predictions(model(*inputs), 'query', **thresholds)
            report = evaluate_instances(predictions, sample['gt_instances'], len(sample['gt_face_labels']))
            row = dict(step=step, loss=loss.item(), pq=report['pq'], f1_exact=report['f1_exact'])
            history.append(row)
            print(json.dumps(row), flush=True)
            if step >= 20 and report['f1_exact'] == 1.:
                break
    target = Path(a.output_dir)
    target.mkdir(parents=True, exist_ok=True)
    provenance = dict(purpose='single_part_overfit_diagnostic_not_generalization',
        train_step_hashes=[file_sha256(sample['step_path'])], val_step_hashes=[],
        part_id=sample.get('manifest_part_id', sample.get('part_name')), seed=a.seed, test_accessed=False)
    provenance['contains_disconnected_instance'] = has_disconnected_instance(sample)
    torch.save(dict(model_state_dict=model.state_dict(), model_config=model.config,
                    thresholds=thresholds, provenance=provenance), target/'overfit.pt')
    (target/'report.json').write_text(json.dumps(dict(provenance=provenance, history=history,
        metrics=report, predictions=predictions, ground_truth=sample['gt_instances']), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
