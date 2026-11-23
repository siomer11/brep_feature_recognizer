"""Parameter-sourced instance masks survive unhealed STEP readback."""
import json

import numpy as np
import pytest

from src.dataset import assembly_benchmark
from src.dataset.assembly_benchmark import SCENARIOS, generate_benchmark, generate_case, match_roundtrip_faces
from src.holes.solids import partition_solids
from src.instances.data import file_sha256, validate_labels
from src.parsing.step_parser import STEPParser


@pytest.mark.parametrize(('scenario', 'subtypes'), zip(SCENARIOS, ([0, 0], [9], [11], [0], [10])))
def test_benchmark_labels_are_canonical_single_solid_masks(tmp_path, scenario, subtypes):
    row = generate_case(tmp_path, scenario, family=3, sample=1, seed=42)
    assert row['pose'] == 'rotated'
    labels = json.loads((tmp_path / row['label_path']).read_text(encoding='utf-8'))
    parsed = STEPParser(heal_topology=False).parse(tmp_path / row['step_path'])
    instances = validate_labels(labels, parsed.num_faces)['instances']
    assert len(instances) == len(subtypes)
    assert [record['subtype_id'] for record in labels['hole_subtypes']] == subtypes
    regions, owners = partition_solids(parsed)
    for record in labels['hole_subtypes']:
        assert record['source'] == 'parametric_generator'
        assert {owners[i] for i in record['face_ids']} == {record['solid_id']}
    if scenario == 'coaxial_fastener':
        assert len(regions) == 2
        status = labels['thread_truth'][0]
        assert status['status'] == 'coaxial_fastener_clearance'
        exterior = labels['assembly_benchmark']['verified_external_fastener_face_ids']
        assert exterior == list(regions[1-status['solid_id']].face_ids)
        assert all(labels['seg'][i] == 24 for i in exterior)
    elif scenario == 'modeled_internal_thread':
        assert labels['thread_truth'][0]['status'] == 'modeled_internal_thread'
        assert len(instances[0]['face_ids']) > 2


@pytest.mark.parametrize('scenario', ('adjacent_independent', 'coaxial_fastener'))
def test_same_parameters_and_pose_export_reproducible_step_and_label_hashes(tmp_path, scenario):
    a = generate_case(tmp_path / 'a', scenario, family=1, sample=0, seed=42)
    b = generate_case(tmp_path / 'b', scenario, family=1, sample=0, seed=42)
    rotated = generate_case(tmp_path / 'a', scenario, family=1, sample=1, seed=42)
    assert a == b
    assert a['geometry_id'] == rotated['geometry_id']
    assert a['step_sha256'] != rotated['step_sha256']
    parser = STEPParser(heal_topology=False)
    faces = parser.parse(tmp_path / 'a' / a['step_path']).faces
    reimported = parser.parse(tmp_path / 'b' / b['step_path']).faces
    assert match_roundtrip_faces(faces, reimported[::-1]) == list(range(len(faces)-1, -1, -1))
    with pytest.raises(ValueError, match='unique geometry match'):
        match_roundtrip_faces([faces[0]] * 2, [reimported[0]] * 2)
    original = parser.parse(tmp_path / 'a' / a['step_path'])
    transformed = parser.parse(tmp_path / 'a' / rotated['step_path'])
    assert np.allclose(sorted(original.face_areas), sorted(transformed.face_areas), rtol=2e-5, atol=2e-6)


def test_relocking_reads_only_source_train_and_val_and_rejects_stale_family(tmp_path, monkeypatch):
    def lightweight_case(root, scenario, family, sample, seed):
        family_id = f'parametric-{scenario}-family-{family:02d}'
        part_id = f'{family_id}-{sample:03d}'
        result = {'part_id': part_id, 'scenario': scenario, 'family_id': family_id}
        for kind in ('step', 'label'):
            path = root / f'{part_id}.{kind}'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'{part_id}/{seed}/{kind}', encoding='utf-8')
            result[f'{kind}_path'] = path.name
            result[f'{kind}_sha256'] = file_sha256(path)
        return result

    monkeypatch.setattr(assembly_benchmark, 'generate_case', lightweight_case)
    source = tmp_path / 'source'
    generate_benchmark(source, samples_per_family=1)
    manifest = source / 'manifest.json'
    original = json.loads(manifest.read_text(encoding='utf-8'))
    for row in original['splits']['test']:
        for kind in ('step', 'label'):
            (source / row[f'{kind}_path']).unlink()
    with pytest.raises(ValueError, match='fresh test family'):
        generate_benchmark(tmp_path / 'overlap', samples_per_family=1, reuse_train_val=manifest, test_family=4)
    destination = tmp_path / 'fresh'
    audit = generate_benchmark(destination, samples_per_family=1, reuse_train_val=manifest, test_family=5)
    fresh = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
    for split in ('train', 'val'):
        assert fresh['splits'][split] == original['splits'][split]
    assert all(row['family_id'].endswith('-05') for row in fresh['splits']['test'])
    assert audit['reused_train_val_manifest_sha256'] == file_sha256(manifest)
