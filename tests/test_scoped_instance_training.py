"""Guard training-only query expansion and canonical assembly evaluation."""

import numpy as np
import pytest
import torch

from src.instances.model import InstanceRecognizer, load_query_initialization
from src.instances.scoped_training import decode_training_predictions, gather_scoped_outputs, solid_samples


def test_opt_in_query_expansion_preserves_weights_and_is_seed_deterministic():
    options = {'backbone_kwargs': {'token_dim': 64, 'gat_layers': 1, 'tf_layers': 1}, 'decoder_layers': 1}
    query = InstanceRecognizer(variant='query', num_queries=2, **options)
    checkpoint = {'model_config': query.config, 'model_state_dict': query.state_dict()}
    target = InstanceRecognizer(variant='unified', num_queries=4, **options)
    with pytest.raises(ValueError, match='capacity differs'):
        load_query_initialization(target, checkpoint)
    loaded = load_query_initialization(target, checkpoint, query_resize_seed=13)
    expected_extra = target.query_embeddings.weight[2:].clone()
    load_query_initialization(target, checkpoint, query_resize_seed=14)
    assert not torch.equal(target.query_embeddings.weight[2:], expected_extra)
    load_query_initialization(target, checkpoint, query_resize_seed=13)
    assert torch.equal(target.query_embeddings.weight[:2], query.query_embeddings.weight)
    assert torch.equal(target.query_embeddings.weight[2:], expected_extra)
    assert loaded['query_resize'] == {'from': 2, 'to': 4, 'seed': 13}


def test_scoped_supervision_round_trips_canonical_instance_masks():
    sample = {
        'solid_owners': [0, 1, 0, 1, None], 'face_ids': list(range(5)),
        'prep_inputs': {'geo': torch.arange(5).view(5, 1)},
        'aag_inputs': {'edge_index': torch.tensor([[0, 0, 2, 1, 1, 3], [0, 2, 0, 1, 3, 1]]),
                       'edge_attr': torch.ones((6, 16)), 'node_degrees': torch.ones(5, dtype=torch.long),
                       'pair_geo_matrix': torch.zeros((5, 5, 6)), 'spd_matrix': torch.zeros((5, 5), dtype=torch.long),
                       'coaxial_adj': torch.zeros((5, 5))},
        'gt_face_labels': torch.tensor([1, 1, 1, 1, 24]),
        'gt_instances': [{'class_id': 1, 'face_ids': [0, 2], 'hole_subtype_id': 2},
                         {'class_id': 1, 'face_ids': [1, 3]}],
        'gt_inst_matrix': np.eye(5), 'physical_adj': np.zeros((5, 5)), 'gt_bottom_labels': None,
    }
    scopes = solid_samples(sample)
    assert [scope['face_ids'] for scope in scopes] == [[0, 2], [1, 3]]
    assert scopes[0]['gt_instances'][0]['face_ids'] == [0, 1]
    assert scopes[0]['gt_instances'][0]['hole_subtype_id'] == 2
    assert scopes[1]['prep_inputs']['geo'].flatten().tolist() == [1, 3]
    classes = torch.full((1, 25), -20.)
    classes[0, 1] = 20.
    output = {'semantic_logits': classes.expand(2, 25), 'physical_pairs': torch.tensor([[0], [1]]),
              'query_class_logits': classes, 'mask_logits': torch.full((1, 2), 20.),
              'hole_subtype_logits': torch.zeros((1, 13))}
    collected = gather_scoped_outputs(scopes, [output, output], 5)
    assembled = decode_training_predictions(collected, 'unified', {})
    assert collected['semantic_logits'].argmax(-1).tolist() == [1, 1, 1, 1, 24]
    assert collected['physical_pairs'].tolist() == [[0, 1], [2, 3]]
    assert collected['hole_subtype_logits'].shape == (2, 13)
    assert [item['face_ids'] for item in assembled] == [[0, 2], [1, 3]]
    assert [(item['instance_id'], item['query_id'], item['solid_id']) for item in assembled] == [(0, 0, 0), (1, 1, 1)]
    sample['gt_instances'][0]['face_ids'] = [0, 1]
    with pytest.raises(ValueError, match='cross-solid'):
        solid_samples(sample)
