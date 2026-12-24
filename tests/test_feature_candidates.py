from copy import deepcopy
import torch

from src.instances.feature_candidates import FAMILIES, TARGETS, decide, describe, propose, CandidateHead, score_masks
from src.instances.candidate_review import reconcile

CFG = dict(relabel=.99, recover=.99, transfer=.99, protect=.15, residual=.8, ambiguity=.03)


def old(category, *ids, q=0):
    return dict(instance_id=q, query_id=q, class_id=category, face_ids=list(ids),
                class_score=.999, mask_score=.999, score=.998, evidence={})


def proposal(category, *ids, score=.9999, independent=True):
    probability = [0.]*25
    probability[category] = score
    probability[24] = 1-score
    return dict(face_ids=list(ids),scores=probability,origins=["edge"],independent=independent)


def signature(items):
    return sorted((item["class_id"],tuple(item["face_ids"])) for item in items)


def test_same_mask_slot_and_pocket_and_abstention():
    previous = [old(17,0,1,2)]
    result,status = decide(previous,[proposal(14,0,1,2)],1,CFG)
    assert signature(result)==[(14,(0,1,2))]
    assert result[0]["candidate_revision"]["initial"][0]["class_id"]==17
    assert status[frozenset({0,1,2})]=="reclassify"
    assert decide(previous,[proposal(14,0,1,2,score=.7)],1,CFG)[0]==previous
    assert decide(previous,[],1,CFG)[0]==previous


def test_recover_without_predictions_and_tied_competition():
    row=proposal(0,0)
    assert signature(decide([], [row],1,CFG)[0])==[(0,(0,))]
    assert decide([], [row],0,CFG)[1][frozenset({0})]=="no_query_capacity"
    result, status=decide([], [row,proposal(9,0,1)],2,CFG)
    assert not result and set(status.values())=={"conflict"}
    assert not decide([], [row],1,{**CFG,"classification_only":True})[0]


def test_conditional_relabel_keeps_masks_and_cannot_create_instances():
    row=proposal(8,0,1,score=.01,independent=False)
    row["outline"]=[0.]*24
    row["outline"][10]=.9999
    row["semantic"]=[0.]*25
    cfg=dict(CFG,conditional=.75,weak_query=.9,support=.1,envelope=True,step_shape=.95,hole_shape=.99)
    assert not decide([], [row],1,cfg)[0]
    original=old(8,0,1)
    result,_=decide([original],[row],1,cfg)
    assert signature(result)==[(10,(0,1))]
    assert result[0]["mask_score"]==original["mask_score"]
    assert not result[0]["candidate_revision"]["independent"]
    assert decide([old(3,0,1)],[row],1,cfg)[0]==[old(3,0,1)]


def test_exterior_projection_is_rotation_translation_and_order_invariant():
    from src.instances.candidate_contour import envelope
    directions=torch.cat([torch.eye(3),-torch.eye(3),torch.tensor([[.6,.8,0.]])]).double()
    centers=directions.clone()
    centers[-1]*=.85
    geo=torch.zeros(7,32)
    geo[:,0]=1
    geo[:,10]=1/7
    adjacency=torch.zeros(7,7)
    masks=torch.tensor([[False]*6+[True]])
    def features(n,c,order):
        return envelope(torch.cat((n,c),1)[order],geo,masks[:,order],adjacency,adjacency,adjacency)
    a=features(directions,centers,torch.arange(7))
    rotation=torch.tensor([[.8,-.6,0.],[.6,.8,0.],[0.,0.,1.]],dtype=torch.double)
    b=features(directions@rotation,centers@rotation+100000,torch.tensor([5,2,4,0,1,6,3]))
    torch.testing.assert_close(a,b)
    assert a[0,0]==3 and a[0,5]==1


def test_atomic_hole_face_transfer_and_subtype_invalidation():
    previous=[old(1,0,1,2)]
    saved=deepcopy(previous)
    rows=[proposal(0,0),proposal(1,0,1,2,score=.01,independent=False)]
    assert decide(previous,rows,2,CFG)[0]==previous
    rows.append(proposal(1,1,2,independent=False))
    assert decide(previous,rows,1,CFG)[0]==previous
    result,_=decide(previous,rows,2,CFG)
    assert previous==saved
    assert signature(result)==[(0,(0,)),(1,(1,2))]
    for item in result:
        item.update(evidence={},hole=dict(subtype={"subtype_id":0},conflicts=[],geometry_status="partial_overlap",
                                          machining_suggestion={"method":"stale"},geometry={"parameters":{"depth_mm":88}}))
    reconcile(result,[])
    for item in result:
        if item["class_id"]==1:
            assert item["hole"]["subtype"]["status"]=="recheck_after_revision"
            assert "geometry" not in item["hole"] and "machining_suggestion" not in item["hole"]
        else:
            assert "hole" not in item


def test_rejoin_remnants_but_protect_supported_neighbors():
    previous=[old(8,0,1),old(8,2,3,q=1)]
    rows=[proposal(8,0,1,2,3),proposal(8,0,1,score=.04),proposal(8,2,3,score=.03)]
    assert signature(decide(previous,rows,2,CFG)[0])==[(8,(0,1,2,3))]
    rows[1]=proposal(8,0,1)
    assert decide(previous,rows,2,CFG)[0]==previous


def test_independent_proposals_and_arbitrary_face_order():
    assert len(TARGETS)==18 and set(FAMILIES)=={"slot","pocket","step","chamfer"}
    geo=torch.zeros(3,32)
    geo[:,0]=1
    planes=torch.zeros(3,6,dtype=torch.double)
    planes[:,:3]=torch.eye(3)
    prep=dict(geo=geo,step_planes=planes)
    edges=torch.tensor([[0,1,1,2],[1,0,2,1]])
    attributes=torch.zeros(4,16)
    attributes[:,[0,2,6,11]]=1
    graph=dict(edge_index=edges,edge_attr=attributes,pair_geo_matrix=torch.zeros(3,3,2))
    graph["pair_geo_matrix"][:,:,1]=torch.eye(3)
    masks,_,adj=propose(prep,graph)
    assert masks.all(1).any() and len(masks)==len(masks.unique(dim=0))
    net=dict(semantic_logits=torch.zeros(3,25),physical_pairs=edges[:,::2],boundary_logits=torch.zeros(2))
    features=describe(prep,graph,masks,adj,net)
    head=CandidateHead(features.shape[1]).eval()
    a=score_masks([head],prep,graph,net,[])
    b=score_masks([head],prep,graph,net,[old(8,0,1)])
    assert [r["face_ids"] for r in a]==[r["face_ids"] for r in b if r["independent"]]
    assert torch.isfinite(features).all()
