"""An opt-in plate expert can run without drawings, file identity, or process history."""
from pathlib import Path
import copy
import json

import pytest
import torch

from src.checkpoints import PLATE_CHECKPOINT, PLATE_SHA256
from src.instances.plate_graph import PlateGraph, PlateGeometryError
from src.instances.plate_features import associate, propose_links
from src.instances.plate_review import PlateRecognizer, PLATE_FAMILY, PLATE_BACKGROUND
from src.instances.data import file_sha256

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def plate_model():
    path=ROOT/PLATE_CHECKPOINT
    if not path.is_file():
        pytest.skip("Optional plate model unavailable")
    assert file_sha256(path)==PLATE_SHA256
    previous=torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield PlateRecognizer(torch.load(path,weights_only=True,map_location="cpu"))
    finally:
        torch.set_num_threads(previous)


def coupon_case(recipe,seed):
    pytest.importorskip("OCC.Core.BRepAlgoAPI")
    from src.dataset.plate_coupons import coupon,parse_coupon
    return parse_coupon(coupon(recipe,seed))


@pytest.mark.parametrize("recipe",["grid","drills","windows","passes","offset_loop","rear_exit",
                                   "opposed","hubbed","strip","islands","pockets","ends"])
def test_separated_layers_and_tracks(plate_model,recipe):
    raw,owners,names=coupon_case(recipe,20290101)
    g=PlateGraph.from_solid(raw)
    assert g.stock=={i for i,k in enumerate(owners) if not k}
    instances,candidates=plate_model.predict(g)
    target={(frozenset(i for i,k in enumerate(owners) if k==j),s) for j,s in enumerate(names) if j}
    assert {(frozenset(r["face_ids"]),r["plate_label"]) for r in instances}==target
    assert sum(len(r["face_ids"]) for r in candidates)==raw.num_faces-len(g.stock)
    for i,r in enumerate(candidates):
        assert r["id"]==f"candidate:plate:{i}"
        final=r["evidence"]["final"][0]
        instance=instances[final["instance_id"]]
        assert i in instance["plate_evidence"]["patches"]
        assert set(r["face_ids"])<=set(instance["face_ids"])


def test_network_controls_fragment_edges(plate_model):
    raw,owners,names=coupon_case("strip",20290102)
    g=PlateGraph.from_solid(raw)
    patches,pairs=propose_links(g)
    probs=plate_model.link.predict([f for i,j,f in pairs])[:,0].tolist()
    groups=list(associate(patches,pairs,probs,plate_model.link.threshold))
    assert len(groups)==len(names)-1<len(patches)
    assert len(list(associate(patches,pairs,[0.]*len(pairs),.5)))==len(patches)
    assert all(len({owners[i] for i in faces})==1 for faces,_ in groups)


def test_surface_scope_and_classes():
    assert PLATE_BACKGROUND==len(PLATE_FAMILY)==26
    raw,_,_=coupon_case("drills",20290105)
    bad=copy.copy(raw)
    bad.face_analytical_info=[dict(x) for x in raw.face_analytical_info]
    bad.face_analytical_info[0]["type_id"]=2
    with pytest.raises(PlateGeometryError,match="cylinders"):
        PlateGraph.from_solid(bad)


def test_renamed_plate_no_sidecars(plate_model,tmp_path):
    step=ROOT/"data/VP-01/VP-01.step"
    if not step.exists():
        pytest.skip("Reference plate unavailable")
    from src.inference import create_inference_engine
    from scripts.review_plate_stages import reference,compare,predictions
    model=create_inference_engine(ROOT/PLATE_CHECKPOINT,device="cpu",model_variant="plate")
    isolated=tmp_path/"test.STP"
    isolated.write_bytes(step.read_bytes())
    # No label or drawing is present in the input directory.
    result=model.infer_part(isolated)
    json.dumps(result,allow_nan=False)
    assert result["background_class_id"]==26
    with pytest.raises(ValueError,match="26"):
        model.infer_part(isolated,ground_truth={})
    doc=reference()
    stats,_,_,_=compare(doc,predictions(doc,result))
    assert stats["fine"]==stats["exact"]==stats["count"]==stats["truth"]==146
    assert stats["stock"]==stats["split"]==stats["merge"]==stats["uncovered_faces"]==0
    assert stats["right_family_faces"]==961
    graph=result["semantic_graph"]
    assert graph["active_source"]=="query"
    assert len(graph["relations"])==len(result["feature_candidates"])==214
    for node in graph["features"]:
        if node["source"]=="query":
            assert node["kind"]==PLATE_FAMILY[node["label"]]
            assert node["evidence"]["plate_review"]["calibrated"] is False
    rows=predictions(doc,result)
    with pytest.raises(ValueError,match="overlap"):
        compare(doc,rows+[rows[0]])
