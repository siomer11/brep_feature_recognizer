"""Profile cold unified inference and repeated reuse of canonical preprocessing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_assembly_scopes import canonical_predictions, summarize_scope
from src.instances.data import file_sha256


def timed_inference(engine, path, diagnostics, *, prepared=None):
    start = perf_counter()
    result = engine.infer_part(path, diagnostics=diagnostics, include_mesh=True, prepared=prepared)
    inference_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    wire = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    serialization_ms = (perf_counter() - start) * 1000
    return result, dict(inference_ms=inference_ms, serialization_ms=serialization_ms,
                        response_bytes=len(wire), stages_ms=result['timings'])


def profile(path, checkpoint, device, repeats, diagnostics, verify_optimized, publish, previous=None):
    import torch

    from src.inference import InferenceEngine

    baseline = InferenceEngine(checkpoint, device, 'unified', assembly_scope='whole')
    optimized = InferenceEngine(checkpoint, device, 'unified', assembly_scope='solid',
                                direct_local_graph=True, fast_face_preprocessing=True)
    config = dict(part=path.name, part_sha256=file_sha256(path), checkpoint_sha256=file_sha256(checkpoint),
                  platform=platform.platform(), device=device, torch_threads=torch.get_num_threads(),
                  diagnostics=diagnostics)
    report = {**config, 'measurements': []} if previous is None else previous
    if any(report.get(key) != value for key, value in config.items()):
        raise ValueError('Resume requires the same STEP, checkpoint, diagnostic settings and runtime')
    if len(report['measurements']) > repeats:
        raise ValueError('Requested repetition count is below the count already measured')
    baseline_signature, optimized_signature = None, None
    for i in range(len(report['measurements']), repeats):
        whole, whole_timing = timed_inference(baseline, path, diagnostics)
        canonical_whole = canonical_predictions(whole)
        if baseline_signature is None:
            baseline_signature = canonical_whole
        elif baseline_signature != canonical_whole:
            raise ValueError('Cold whole predictions changed across repetitions')
        start = perf_counter()
        prepared = optimized.prepare_part(path, diagnostics=diagnostics)
        preparation_ms = (perf_counter() - start) * 1000
        local, local_timing = timed_inference(optimized, path, diagnostics, prepared=prepared)
        canonical_local = canonical_predictions(local)
        if optimized_signature is None:
            optimized_signature = canonical_local
        elif optimized_signature != canonical_local:
            raise ValueError('Cold per-solid predictions changed across repetitions')
        local_timing['inference_ms'] += preparation_ms
        local_timing['preparation_wall_ms'] = preparation_ms
        if verify_optimized and not report.get('direct_local_equivalent_to_induced'):
            induced = optimized.infer_part(path, diagnostics=diagnostics, prepared=prepared, direct_local_graph=False)
            if canonical_predictions(induced) != canonical_local:
                raise ValueError('Direct local AAG changed predictions relative to induced AAG')
            report['direct_local_equivalent_to_induced'] = True
        warm, warm_timing = timed_inference(optimized, path, diagnostics, prepared=prepared)
        if canonical_predictions(warm) != canonical_local:
            raise ValueError('Warm reuse changed canonical predictions')
        predictions = dict(whole=summarize_scope(whole), solid=summarize_scope(local))
        scope_counts = ('instances', 'assigned_faces', 'cross_solid_instances', 'unknown_owner_instances', 'instances_by_solid')
        if 'predictions' in report and any(predictions[scope][key] != report['predictions'][scope][key]
                                           for scope in predictions for key in scope_counts):
            raise ValueError('Canonical assignment counts changed across benchmark runs')
        report['predictions'] = predictions
        report['measurements'].append(dict(whole_cold=whole_timing, solid_cold=local_timing, solid_warm=warm_timing))
        medians = {k: median(row[k]['inference_ms'] for row in report['measurements'])
                   for k in ('whole_cold', 'solid_cold', 'solid_warm')}
        report['median_inference_ms'] = medians
        report['relative_to_whole_cold'] = {k: medians[k] / medians['whole_cold'] for k in ('solid_cold', 'solid_warm')}
        report['latency_targets'] = dict(cold_ratio_max=.70, warm_ratio_max=.50,
                                         minimum_repeats=3, measured_repeats=i + 1,
                                         qualified=i >= 2 and report['relative_to_whole_cold']['solid_cold'] <= .70
                                         and report['relative_to_whole_cold']['solid_warm'] <= .50)
        publish(report)
        print(f'{path.name} [{i+1}/{repeats}] cold whole {medians["whole_cold"]/1000:.2f}s, '
              f'cold solid {medians["solid_cold"]/1000:.2f}s, warm solid {medians["solid_warm"]/1000:.2f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--no-diagnostics', action='store_true')
    parser.add_argument('--verify-optimized', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue the repetitions in an existing output report')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.resume and not args.output.is_file():
        parser.error('--resume requires an existing output report')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(args.output.read_text(encoding='utf-8')) if args.resume else None

    def publish(report):
        pending = args.output.with_name(args.output.name + '.tmp')
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        pending.replace(args.output)

    profile(args.input, args.ckpt, args.device, args.repeats, not args.no_diagnostics, args.verify_optimized, publish, previous)


if __name__ == '__main__':
    main()
