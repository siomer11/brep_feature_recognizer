import json
from pathlib import Path

import pytest
import torch

from scripts import evaluate_selected_instances as runner


def test_freeze_uses_validation_scores_and_persists_checkpoint_hashes(tmp_path, monkeypatch):
    matrix_path = tmp_path/'matrix.json'
    matrix_path.write_text('{}', encoding='utf-8')
    jobs = []
    for experiment, variant in (('semantic_full', 'semantic'), ('query_full', 'query'), ('boundary_full', 'boundary')):
        folder = tmp_path/experiment
        folder.mkdir()
        torch.save({'provenance': {'source_manifest_digest': 'digest', 'test_accessed': False, 'seed': 42},
                    'model_config': {'variant': variant}, 'thresholds': {'mask_threshold': .5}}, folder/'best.pt')
        jobs.append(dict(id=experiment, experiment=experiment, variant=variant, stage='supervised', seed=42,
                         label_fraction=1., output_dir=str(folder)))
    matrix = dict(manifest='manifest.json', jobs=jobs, seeds=[42])
    monkeypatch.setattr(runner, 'read_manifest', lambda _: {'source': 'official_MFInstSeg', 'splits': {'test': [None]*1000}})
    monkeypatch.setattr(runner, 'manifest_digest', lambda _: 'digest')
    scores = {'semantic_full': .7, 'query_full': .8, 'boundary_full': .75}
    monkeypatch.setattr(runner, 'summarize', lambda _: {'pending_supervised_jobs': [], 'aggregates': {
        name: {'completed_seeds': [42], 'pq': {'mean': pq}, 'f1_exact': {'mean': pq}} for name, pq in scores.items()}})
    destination = tmp_path/'selection.json'
    selection = runner.freeze_selection(matrix, matrix_path, destination)
    assert selection['winner'] == 'query_full'
    assert {j['experiment'] for j in selection['jobs']} == {'query_full', 'semantic_full'}
    assert all(len(j['checkpoint_sha256']) == 64 for j in selection['jobs'])
    scores['boundary_full'] = .99
    assert runner.freeze_selection(matrix, matrix_path, destination) == selection
    (tmp_path/'query_full'/'best.pt').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='changed after validation'):
        runner.evaluate(selection, tmp_path, 'cpu', None)


def test_fixture_cannot_freeze_formal_test_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'read_manifest', lambda _: {'source': 'local_regression_fixture_smoke_only'})
    with pytest.raises(ValueError, match='Official selection'):
        runner.freeze_selection({'manifest': 'fixture.json'}, tmp_path/'matrix.json', tmp_path/'selection.json')
