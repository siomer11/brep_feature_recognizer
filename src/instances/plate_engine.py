"""Opt-in plate expert. STEP in, canonical instance masks and evidence out."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import torch

from .plate_graph import PlateGraph, PlateGeometryError
from .plate_review import PlateRecognizer, TAXONOMY, PLATE_BACKGROUND, VERSION


@dataclass(frozen=True)
class PreparedPlate:
    """Keep an overflow prediction separate from ordinary 25-class inputs."""
    part_sha256: str
    diagnostics: bool
    graph: PlateGraph
    capacity: int
    items: tuple
    times: tuple
    expert: object

    def present(self, step_path, diagnostics, include_mesh, ground_truth, capacity):
        if (hashlib.sha256(step_path.read_bytes()).hexdigest() != self.part_sha256
                or diagnostics != self.diagnostics or capacity != self.capacity):
            raise ValueError("Prepared plate differs in source, diagnostics or query capacity")
        if ground_truth is not None:
            raise ValueError("高密度轴向板件使用独立 26 类词表，不能套用通用 25 类标注。")
        # A cached graph can be presented repeatedly. Keep annotations and
        # evidence from one call isolated from subsequent views of that STEP.
        elapsed = time.perf_counter() - self.times[-1]
        times = tuple(t + elapsed for t in self.times)
        result = self.expert.present(step_path, self.part_sha256, self.graph, deepcopy(self.items),
                                     diagnostics, include_mesh, *times)
        result["timings"]["rule_measurement_ms"] = 0.
        result["profile_route"] = dict(branch="plate", reason="axial_query_overflow",
                                       query_capacity=capacity, instance_count=len(result["instances"]),
                                       patch_count=len(result["feature_candidates"]))
        result["provenance"]["profile_route"] = result["profile_route"]
        return result


def prepare_overflow(parsed, sha, diagnostics, start, after_parse, capacity, expected):
    """Use the axial expert only when one valid plate exceeds the query budget."""
    from src.checkpoints import PLATE_CHECKPOINT, PLATE_SHA256
    from src.holes.solids import partition_solids
    from .data import validate_face_order
    if parsed.num_faces <= capacity:
        return None
    regions, owners = partition_solids(parsed)
    if len(regions)!=1 or None in owners:
        return None
    try:
        g = PlateGraph.from_solid(parsed)
        if len(g.fragments()) <= capacity:
            return None
    except PlateGeometryError:
        return None
    validate_face_order(parsed)
    if expected != PLATE_SHA256:
        raise ValueError("Profile and plate models disagree on the pinned axial checkpoint")
    expert = PlateInferenceEngine(Path(__file__).resolve().parents[2]/PLATE_CHECKPOINT, "cpu")
    if expert.sha256 != expected:
        raise ValueError("Axial plate checkpoint digest mismatch")
    after_graph = time.perf_counter()
    items = expert.recognizer.predict(g)
    if len(items[0]) <= capacity:
        return None
    return PreparedPlate(sha, diagnostics, g, capacity, items,
                         (start,after_parse,after_graph,time.perf_counter()),expert)


class PlateInferenceEngine:
    model_variant = "plate"
    ckpt_name = "轴向板件 · 26 类"
    device = torch.device("cpu")
    taxonomy = TAXONOMY
    val_f1 = None

    def __init__(self, checkpoint, device=None):
        if device not in (None,"auto","cpu",self.device):
            raise ValueError("板件网络在 CPU 上运行，请选择 CPU")
        path = Path(checkpoint)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        bundle = torch.load(path,weights_only=True,map_location="cpu")
        self.recognizer = PlateRecognizer(bundle)
        self.prior_sha256 = bundle["prior_checkpoint_sha256"]

    def infer_part(self,step_path,diagnostics=False,include_mesh=False,ground_truth=None):
        from src.holes.solids import partition_solids
        from src.parsing.step_parser import STEPParser
        from .data import validate_face_order

        if ground_truth is not None:
            raise ValueError("板件模式使用独立的 26 类词表，请在离线复核页对照 CAD 操作")
        start = time.perf_counter()
        step_path = Path(step_path)
        sha = hashlib.sha256(step_path.read_bytes()).hexdigest()
        parsed = STEPParser(heal_topology=False).parse(step_path)
        validate_face_order(parsed)
        regions,owners = partition_solids(parsed)
        after_parse = time.perf_counter()
        if len(regions)!=1 or None in owners:
            raise PlateGeometryError("板件模式仅支持单实体，装配体请使用统一识别")
        try:
            g = PlateGraph.from_solid(parsed)
        except PlateGeometryError as exc:
            raise PlateGeometryError("需要由平面和同向圆柱面组成的等厚板坯，请改用统一识别。"
                                     +str(exc)) from exc
        after_graph = time.perf_counter()
        items = self.recognizer.predict(g)
        return self.present(step_path, sha, g, items, diagnostics, include_mesh,
                            start, after_parse, after_graph, time.perf_counter())

    def present(self, step_path, sha, g, items, diagnostics, include_mesh,
                start, after_parse, after_graph, after_model):
        from src.inference import (attach_mesh, attach_timings, color_for, physical_face_pairs,
                                   hole_assembly_diagnostics)
        from src.semantics.graph import build_semantic_graph
        instances,candidates = items
        parsed = g.raw
        by_face = {}
        for instance in instances:
            instance["color"] = color_for(instance["instance_id"])
            for i in instance["face_ids"]:
                if i in by_face or i in g.stock:
                    raise ValueError(f"Conflicting plate face #{i}")
                by_face[i] = instance
        if by_face.keys() != g.floors | g.walls:
            raise ValueError("Incomplete axial patch partition")
        faces = []
        for i,surface in enumerate(parsed.face_analytical_info):
            owner = by_face.get(i,{})
            k = owner.get("class_id", PLATE_BACKGROUND)
            category = self.taxonomy[k]
            score = owner.get("class_score")
            faces.append(dict(i=i,face_id=i,face_index=i,**category,class_en=category["en"],
                class_cn=category["cn"],conf=score,confidence=score,color=color_for(k,k==PLATE_BACKGROUND),
                instance_id=owner.get("instance_id"),solid_id=0,surface_type=int(surface["type_id"]),
                centroid=parsed.face_centroids[i].tolist()))
        result = dict(schema_version=1,taxonomy_id=VERSION,background_class_id=PLATE_BACKGROUND,
            taxonomy=self.taxonomy,part=step_path.name,part_sha256=sha,num_faces=parsed.num_faces,
            ckpt=self.ckpt_name,val_f1=None,model_variant=self.model_variant,device=str(self.device),
            instance_method="axial_patch_link_network",per_face=faces,
            class_counts=dict(Counter(r["class_cn"] for r in instances)),instances=instances,
            unmatched_feature_faces=[],feature_candidates=candidates,
            solids=[dict(solid_id=0,name=step_path.stem,kind="plate",face_ids=list(range(parsed.num_faces)))],
            provenance=dict(recognition=VERSION,profile="parallel_axis_plate",checkpoint_sha256=self.sha256,
                            prior_checkpoint_sha256=self.prior_sha256,labels="procedural_boolean_coupons",
                            stock_faces=sorted(g.stock),uncalibrated_scores=True))
        if include_mesh:
            attach_mesh(result,parsed)
        if diagnostics:
            physical = physical_face_pairs(parsed)
            trace = hole_assembly_diagnostics(parsed,[],physical)
            trace.update(encoding_kind="axial_plate",embedding_similarity={},hole_edges=[])
            result["diagnostics"] = trace
        result["semantic_graph"] = build_semantic_graph(result)
        attach_timings(result,start,after_parse,after_graph,after_model)
        return result
