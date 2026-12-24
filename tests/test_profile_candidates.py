"""Solid-local profile decisions and the automatic plate route."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import torch
import numpy as np
import pytest

from src.checkpoints import PROFILE_CANDIDATE_CHECKPOINT, PROFILE_CANDIDATE_SHA256, PLATE_SHA256
from src.instances.candidate_review import globalize, reconcile
from src.instances.data import file_sha256
from src.instances.profile_geometry import local_geometry, observed_geometry
from src.instances.profile_links import link_features
from src.instances.profile_features import profile_features
from src.instances.profile_network import ProfileLinks
from src.instances.profile_partition import connected_masks, differences, change_support
from src.instances.profile_refiner import resolve, ProfileEvidence, _validate
from src.instances.plate_engine import PreparedPlate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(relation=.75, stock=.95, contour_weight=.25, confidence=.65, new_class=.4,
              conditional=dict(accept=.9, support=.02, reject=.99, consensus=.3))


def sample(before, after, *, release=.999):
    """before / after map masks to classes. Evidence tensors use local face indices."""
    masks = sorted(set(before) | set(after))
    n = 1+max(max(m) for m in masks)
    original, rows = {}, []
    for q,(m,label) in enumerate(before.items()):
        original[m] = dict(query_id=q,class_id=label,face_ids=list(m),mask_score=.8,class_score=.91)
        rows.append(dict(face_ids=list(m),scores=[.04]*25,semantic=[.04]*25))
    semantic = np.zeros((n,25))
    semantic[:,24] = release
    affinity = np.zeros((n,n))
    for mask, label in after.items():
        semantic[list(mask),24] = .001
        semantic[list(mask),label] = .999
        affinity[np.ix_(mask,mask)] = .999
    moves = [(a,b,change_support(a,b,semantic,affinity)) for a,b in differences(before,after)]
    labels = [after.get(mask,before.get(mask)) for mask in masks]
    votes = np.eye(24)[labels]
    return ProfileEvidence(original,sorted(after),masks,votes.copy(),votes,moves,np.full(len(masks),.999)),rows


def result_masks(items):
    return {tuple(row["face_ids"]):row["class_id"] for row in items}


def test_transitive_bridge_cannot_merge_adjacent_steps():
    semantic = np.eye(25)[[8,8,8,24]]
    links = np.array([[1,.99,.001,.999],[.99,1,.985,.99],[.001,.985,1,.8],[.999,.99,.8,1]])
    assert connected_masks(semantic,links) == [(0,1),(2,)]
    assert not connected_masks(np.eye(25)[[24,24]],np.ones((2,2)))


def test_merge_frees_slots_before_disjoint_split():
    before={(0,1):8,(2,):10,(3,):10}
    after={(0,):8,(1,):0,(2,3):10}
    evidence,rows=sample(before,after)
    old=deepcopy(evidence.original)
    result,audit=resolve(evidence,rows,3,CONFIG)
    assert result_masks(result)==after and old==evidence.original
    assert {v["query_id"] for v in result}=={0,1,2}
    assert [audit[k]["decision"] for k in after]==["split","split","merge"]
    assert {audit[k]["decision"] for k in before}=={"superseded"}
    assert audit[(2,3)]["membership"]["join"]["count"]==1
    assert audit[(0,)]["membership"]["cut"]["count"]==1


def test_recover_unassigned_feature_without_queries_and_no_partial_split():
    evidence,rows=sample({(0,1):8},{(0,):8,(1,):0})
    result,audit=resolve(evidence,rows,1,CONFIG)
    assert result_masks(result)=={(0,1):8}
    assert all(v["membership_status"]=="no_query_capacity" and v["needs_review"] for v in audit.values())
    evidence,rows=sample({},{(0,1):6})
    result,audit=resolve(evidence,rows,1,CONFIG)
    assert result_masks(result)=={(0,1):6}
    assert result[0]["candidate_revision"]["initial"]==[]
    assert audit[(0,1)]["membership"]["add"]["count"]==2
    assert resolve(None,[],1,CONFIG)==([],{})
    assert resolve(evidence,rows,0,CONFIG)[0]==[]


def test_stock_release_guard_and_no_deletion_by_omission():
    before={(0,1,2):14,(3,):0}
    after={(0,1):17}
    ev,rows=sample(before,after,release=.93)
    result,audit=resolve(ev,rows,2,CONFIG)
    assert result_masks(result)==before and audit[(0,1)]["decision"]=="conflict"
    ev,rows=sample(before,after)
    result,audit=resolve(ev,rows,2,CONFIG)
    assert result_masks(result)=={(0,1):17,(3,):0}
    assert audit[(3,)]["decision"]=="conflict"
    assert audit[(0,1)]["membership"]["release"]["count"]==1


def test_conditional_relabel_keeps_rejected_partition_and_own_score():
    ev,rows=sample({(0,1):8},{(0,):8,(1,):0})
    i=ev.masks.index((0,1))
    ev.shape[i,[8,10]]=[.03,.97]
    result,audit=resolve(ev,rows,1,CONFIG)
    assert result_masks(result)=={(0,1):10}
    review=audit[(0,1)]
    assert review["decision"]=="reclassify" and review["classification_source"]=="conditional"
    assert review["class_score"]==result[0]["class_score"]==.97
    assert "no_query_capacity" in review["review_reasons"] and review["needs_review"]
    assert review["fused_support"]<.3
    assert result[0]["score"]==pytest.approx(.97*.8)


def test_same_mask_evidence_retains_original_only_when_uncertain():
    ev,rows=sample({(0,):8},{(0,):8})
    ev.shape[0,[8,10]]=[.8,.2]
    result,audit=resolve(ev,rows,1,CONFIG)
    assert result[0]["class_score"]==pytest.approx(.95)
    assert audit[(0,)]["previous_score"]==.91 and not audit[(0,)]["needs_review"]
    ev.semantic[0,[8,10]]=[.45,.55]
    result,audit=resolve(ev,rows,1,CONFIG)
    assert result[0]["class_score"]==.91 and audit[(0,)]["needs_review"]
    assert audit[(0,)]["classification_source"]=="retained"
    json.dumps(result,allow_nan=False)


def test_transfer_to_hole_invalidates_query_subtype_and_maps_previous_ids():
    ev,rows=sample({(0,1):8,(2,):1},{(0,):8,(1,2):12})
    result,audit=resolve(ev,rows,2,CONFIG)
    assert result_masks(result)=={(0,):8,(1,2):12}
    for instance in result:
        globalize(instance,[9,15,12],64)
        instance.update(evidence={},hole=dict(subtype={"label":"old"},conflicts=["taxonomy_scope"],
                        machining_suggestion={"method":"old"},geometry_status="partial_overlap",
                        geometry={"iou":.51}))
    reconcile(result,[])
    assert "hole" not in result[0]
    h=result[1]["hole"]
    assert h["subtype"]["status"]=="recheck_after_revision" and h["conflicts"]==["recheck_after_revision"]
    assert "geometry" not in h and "machining_suggestion" not in h
    assert [(s["query_id"],s["face_ids"]) for s in result[1]["candidate_revision"]["initial"]]==[
        (64,[9,15]),(65,[12])]


def test_validate_disjoint_masks_and_unique_output_slots():
    for masks in ([[0],[0]], [[0],[1,2]], [[0],[]]):
        with pytest.raises(ValueError,match="overlapping"):
            _validate([dict(query_id=k,face_ids=m) for k,m in enumerate(masks)],2,2)
    with pytest.raises(ValueError,match="query"):
        _validate([dict(query_id=1,face_ids=[k]) for k in range(2)],2,2)


def test_network_equivariant_symmetric_and_padding_independent():
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(4)
        head=ProfileLinks().eval()
        nodes=torch.rand(1,5,64)
        pairs=torch.rand(1,5,5,50)
        perm=torch.tensor([1,0,2])
        semantic,same=head(nodes,pairs,torch.tensor([[1,1,1,0,0]],dtype=torch.bool))
        expected,link=head(nodes[:,perm],pairs[:,perm][:,:,perm])
        torch.testing.assert_close(same,same.transpose(-1,-2))
        torch.testing.assert_close(expected,semantic[:,perm])
        torch.testing.assert_close(link,same[:,perm][:,:,perm])


def test_geometric_features_ignore_global_frame_units_and_numbering():
    from src.parsing.step_parser import STEPParser
    step=ROOT/"data/synthetic_steps/part_033.step"
    if not step.exists():
        pytest.skip("No sample")
    f,e=observed_geometry(STEPParser(heal_topology=False).parse(step))
    masks=np.stack((f[:,1]==0,f[:,1]!=0))
    x=profile_features(f,e,masks)
    nodes,pairs=link_features(f,e)
    rotation=np.array([[.8,-.6,0.],[.6,.8,0.],[0.,0.,1.]])
    scale,offset=1.73,np.array([880.,-90.,120.])
    for buf,a in ((f,2),(f,9),(e,10)):
        buf[:,a:a+3]=buf[:,a:a+3]@rotation
    for buf,a in ((f,5),(f,12),(e,7),(e,13)):
        buf[:,a:a+3]=buf[:,a:a+3]@rotation*scale+offset
    f[:,8]*=scale**2
    f[:,15]*=scale
    e[:,4:6]*=scale
    order=np.arange(len(f))[::-1]
    f,e=local_geometry(f[order],e[::-1])
    y=profile_features(f,e,masks[:,order])
    n,q=link_features(f,e)
    assert x.shape==(2,247)
    np.testing.assert_allclose(x,y,atol=2.e-5)
    np.testing.assert_allclose(nodes[order],n,atol=.002)
    np.testing.assert_allclose(pairs[order][:,order],q,atol=.002)
    with pytest.raises(ValueError,match="Empty"):
        profile_features(f,e,np.zeros_like(masks))


def test_profile_limit_is_explicit_and_scoped():
    from src.inference import InferenceEngine
    raw=SimpleNamespace(config={"profile_refiner":{"max_review_faces":256}})
    output={"candidate_review":([], {})}
    assert InferenceEngine._profile_scope(raw,[],output,range(257),None)==[]
    assert output["profile_status"]=="candidate_fallback_large_solid"


@pytest.fixture(scope="module")
def inference():
    from src.inference import create_inference_engine
    cp=ROOT/PROFILE_CANDIDATE_CHECKPOINT
    if not cp.is_file():
        pytest.skip("No optional profile checkpoint")
    assert file_sha256(cp)==PROFILE_CANDIDATE_SHA256
    count=torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield create_inference_engine(cp,"cpu","unified")
    finally:
        torch.set_num_threads(count)


def test_plate_overflow_works_on_renamed_step_and_rejects_stale_cache(inference,tmp_path):
    source=ROOT/"data/VP-01/VP-01.step"
    if not source.exists():
        pytest.skip("No reference plate")
    target=tmp_path/"unknown.stp"
    target.write_bytes(source.read_bytes())
    prepared=inference.prepare_part(target)
    assert isinstance(prepared,PreparedPlate)
    result=inference.infer_part(target,prepared=prepared)
    assert result["profile_route"]==dict(branch="plate",reason="axial_query_overflow",
                                        query_capacity=64,instance_count=146,patch_count=214)
    assert result["provenance"]["checkpoint_sha256"]==PLATE_SHA256
    from src.semantics.candidate_view import prepare_workbench_result
    from scripts.review_plate_stages import reference
    from scripts.audit_profile_plate import check_tables, connectivity, compare_parameters
    with pytest.raises(ValueError,match="diagnostics"):
        inference.infer_part(target, prepared=prepared, include_mesh=True, diagnostics=True)
    traced = inference.prepare_part(target, diagnostics=True)
    view = inference.infer_part(target, prepared=traced, include_mesh=True, diagnostics=True)
    before = [(v["class_id"], v["face_ids"][:]) for v in view["instances"]]
    prepare_workbench_result(view)
    encoded = json.dumps(view, allow_nan=False)
    assert json.dumps(prepare_workbench_result(view), allow_nan=False) == encoded
    assert before == [(v["class_id"], v["face_ids"]) for v in view["instances"]]
    assert view["semantic_graph"]["plate_inspection"] == view["plate_inspection"]
    doc = reference()
    assert check_tables(doc) == 146
    ops = {v["instance_id"]: doc["face_to_operation"][v["face_ids"][0]] for v in view["instances"]}
    info = connectivity(doc, view, ops)
    assert info["groups"] == 81 and info["instance_contacts"] == 74 and len(info["circuits"]) == 6
    limited, partial = set(), set()
    for inst in view["instances"]:
        n = ops[inst["instance_id"]]
        ev = inst["plate_evidence"]
        record = doc["features"][n]
        d = ev["dimensions"]
        assert d["nominal_depth_mm"] == pytest.approx(record["parameters"]["depth_mm"])
        if "cutaway_mm" in d:
            limited.add(n)
            assert d["axial_span_mm"] + d["cutaway_mm"] == pytest.approx(9.525)
        if n == 41:
            assert d["axial_span_mm"] == 5.925
            assert {ops[i] for e in ev["limiting_floors"] for i in e["instance_ids"]} == {27, 40}
        if n == 53:
            assert d["axial_span_mm"] == 6.625
            assert {ops[i] for e in ev["limiting_floors"] for i in e["instance_ids"]} == {43, 52}
        for field in compare_parameters(record["parameters"], d):
            assert field["status"] in {"match", "partial"}
            if field["status"] == "partial":
                assert field["field"] == "ends_mm" and ev["measurement_notes"]
                partial.add(n)
    assert partial == set(range(28, 40))
    assert limited == {14, 25, 41, 53, 69, 83}
    for node in view["semantic_graph"]["features"]:
        if node["source"] in ("query", "candidate"):
            assert "nominal_depth_mm" in node["evidence"]["plate_review"]["dimensions"]
    # Do not let presentation evidence leak into the prepared inference cache.
    again = inference.infer_part(target, prepared=traced, diagnostics=True)
    assert "dimensions" not in again["instances"][0]["plate_evidence"]
    result["instances"][0]["face_ids"].clear()
    assert inference.infer_part(target,prepared=prepared)["instances"][0]["face_ids"]
    with pytest.raises(ValueError,match="26"):
        inference.infer_part(target,prepared=prepared,ground_truth={})
    with pytest.raises(ValueError,match="solid"):
        inference.infer_part(target,prepared=prepared,assembly_scope="whole")
    target.write_bytes(b"changed")
    with pytest.raises(ValueError,match="differs"):
        inference.infer_part(target,prepared=prepared)


def test_general_neural_proposals_keep_uncertainty_in_both_graph_views(inference):
    step=ROOT/PROFILE_CANDIDATE_CHECKPOINT.parent.parent/"dev/steps/20221123_142528_12886.step"
    if not step.is_file():
        pytest.skip("Optional validation example unavailable")
    result=inference.infer_part(step)
    assert result["profile_route"]["branch"]=="general"
    assert result["profile_route"]["scopes"][0]["status"]=="reviewed"
    nodes=[x for x in result["semantic_graph"]["features"] if x["face_ids"]==[20,21]]
    assert {x["source"] for x in nodes} >= {"query","candidate"}
    for node in nodes:
        if node["source"] in ("query","candidate"):
            ev=node["evidence"]["profile_review"]
            assert ev["decision"]=="recover" and ev["needs_review"]
            assert "close_votes" in ev["review_reasons"]
            assert node["conflicts"]
    json.dumps(result,allow_nan=False)


def test_workbench_adds_only_independently_proposed_missing_masks(inference):
    from src.semantics.candidate_view import prepare_workbench_result
    p = ROOT / PROFILE_CANDIDATE_CHECKPOINT.parent.parent / "dev/steps/20221123_142528_12537.step"
    if not p.is_file():
        pytest.skip("Optional validation example unavailable")
    result = inference.infer_part(p)
    graph = result["semantic_graph"]
    queries = [q for q in graph["features"] if q["source"] == "query" and q["kind"] == "hole"]
    assert len(queries) == 2 and all(q["evidence"]["profile_review"]["proposed"] for q in queries)
    decisions = deepcopy(result["instances"])
    hidden = deepcopy(result)
    for item in hidden["semantic_graph"]["features"]:
        if item["source"] == "query" and item["kind"] == "hole":
            item["evidence"]["profile_review"]["proposed"] = False
    prepare_workbench_result(hidden)
    assert not [r for r in hidden["feature_candidates"] if r["kind"] == "hole"]
    prepare_workbench_result(result)
    proposed = [r for r in result["feature_candidates"] if r["kind"] == "hole"]
    assert sorted(x["face_ids"] for x in proposed) == sorted(x["face_ids"] for x in queries)
    assert decisions == result["instances"]
    for node in proposed:
        assert node["evidence"]["origins"] == ["profile_links"]
        assert any(edge["source"] == node["id"] and edge["target"].startswith("query:")
                   for edge in graph["relations"])
    expected = deepcopy(result)
    assert prepare_workbench_result(result) == expected
    existing = deepcopy(result)
    present = existing["semantic_graph"]["features"]
    for node in present:
        if node["id"] == proposed[0]["id"]:
            node["source"] = "geometry"
    existing["feature_candidates"].remove(proposed[0])
    before = deepcopy(existing["feature_candidates"])
    assert prepare_workbench_result(existing)["feature_candidates"] == before
    assert len(existing["feature_candidates"]) == len(result["feature_candidates"]) - 1
