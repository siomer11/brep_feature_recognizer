"""Shared CLI/Web inference. All arrays and meshes use the parser's face IDs."""
from __future__ import annotations

import colorsys
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset.public_benchmarks import MFCADPP_25_CLASSES, MFCADPP_CN_NAMES
from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
from src.encoding.transformer_encoder import BRepTopologyBackbone
from src.parsing.face_tokenizer import extract_part_preprocessing_inputs


def color_for(index, stock=False):
    if stock:
        return "#788391"
    rgb = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.65, 0.9)
    return "#" + "".join(f"{round(v*255):02x}" for v in rgb)


def triangulate_faces(parsed):
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopAbs import TopAbs_REVERSED
    BRepMesh_IncrementalMesh(parsed.shape, 0.3, False, 0.3, True).Perform()
    meshes = []
    for face_id, face in enumerate(parsed.faces):
        loc = TopLoc_Location()
        mesh = BRep_Tool.Triangulation(face, loc)
        vertices, triangles = [], []
        if mesh is not None:
            for j in range(1, mesh.NbNodes() + 1):
                p = mesh.Node(j).Transformed(loc.Transformation())
                vertices.append([p.X(), p.Y(), p.Z()])
            for j in range(1, mesh.NbTriangles() + 1):
                a, b, c = mesh.Triangle(j).Get()
                triangles.append([a-1, c-1, b-1] if face.Orientation() == TopAbs_REVERSED else [a-1, b-1, c-1])
        meshes.append(dict(face_id=face_id, vertices=vertices, triangles=triangles))
    return meshes


def boundary_wires(face):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.BRepTools import breptools
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    outer = breptools.OuterWire(face)
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    wires = []
    while explorer.More():
        wire = topods.Wire(explorer.Current())
        edge_explorer = TopExp_Explorer(wire, TopAbs_EDGE)
        polylines = []
        while edge_explorer.More():
            edge = topods.Edge(edge_explorer.Current())
            edge_explorer.Next()
            if BRep_Tool.Degenerated(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            start, end = curve.FirstParameter(), curve.LastParameter()
            if np.isfinite([start, end]).all():
                points = [curve.Value(float(t)) for t in np.linspace(start, end, 17)]
                polylines.append([[p.X(), p.Y(), p.Z()] for p in points])
        wires.append(dict(kind="outer" if not outer.IsNull() and wire.IsSame(outer) else "inner",
                          polylines=polylines))
        explorer.Next()
    return wires


def normalize_ground_truth(data, n, sha256):
    """Accept human face-set annotations; never fill missing labels from predictions."""
    from src.instances.data import decode_instance_matrix
    if data.get("part_sha256") and data["part_sha256"] != sha256:
        raise ValueError("Ground truth belongs to a different STEP file")
    labels = data.get("semantic_labels", data.get("seg"))
    if isinstance(labels, dict):
        labels = [labels[str(i)] for i in range(n)]
    if labels is None or len(labels) != n:
        raise ValueError("Ground truth must contain one semantic label per parsed face")
    labels = [int(x) if x is not None else -1 for x in labels]
    ignored = sorted(set(map(int, data.get("ignored_face_ids", []))))
    unlabeled = sorted({i for i, x in enumerate(labels) if x < 0} - set(ignored))
    if any(i < 0 or i >= n for i in ignored) or any(x < -1 or x > 24 for x in labels):
        raise ValueError("Invalid ground-truth face or category ID")
    instances = data.get("instances")
    if instances is None and "inst" in data:
        instances = decode_instance_matrix(data["inst"], labels)
    if instances is None:
        raise ValueError("Missing true instance masks")
    seen, instance_ids, result = set(), set(), []
    for item in instances:
        faces = sorted(set(map(int, item["face_ids"])))
        cls = int(item["class_id"])
        if not faces or not 0 <= cls < 24 or any(i < 0 or i >= n for i in faces):
            raise ValueError("Invalid instance")
        instance_id = int(item.get("instance_id", len(result)))
        if instance_id < 0 or instance_id in instance_ids:
            raise ValueError("Invalid or duplicate instance ID")
        if seen.intersection(faces) or set(ignored).intersection(faces) or any(labels[i] != cls for i in faces):
            raise ValueError("Overlapping or semantically inconsistent instance annotation")
        seen.update(faces)
        instance_ids.add(instance_id)
        result.append(dict(instance_id=instance_id, class_id=cls, face_ids=faces))
    missing = {i for i, c in enumerate(labels) if 0 <= c < 24} - seen - set(ignored)
    if missing:
        raise ValueError(f"Feature faces have no instance annotation: {sorted(missing)}")
    return dict(semantic_labels=labels, instances=result, ignored_face_ids=ignored,
                unlabeled_face_ids=unlabeled, part_sha256=sha256, complete=not ignored and not unlabeled)


def physical_face_pairs(parsed):
    return sorted({tuple(sorted((i, j))) for i, neighbors in enumerate(parsed.face_adj_list)
                   for j, _ in neighbors if i != j})


def attach_mesh(result, parsed):
    result['mesh'] = triangulate_faces(parsed)
    for mesh, face in zip(result['mesh'], result['per_face']):
        mesh.update(color=face['color'], label=face['cn'], conf=face['conf'])


def geometry_diagnostics(prep, aag, perm, physical_pairs):
    faces = []
    for i, lrf in enumerate(prep.lrf_list):
        uv = prep.uv_grids[i]
        points = uv[:3].reshape(3, -1).T[uv[6].reshape(-1) > 0.5]
        points = (points * prep.parsed.characteristic_scale) @ lrf.rot_matrix.T + lrf.origin
        rays = prep.ray_trace[i]
        faces.append(dict(face_id=i, lrf=dict(origin=lrf.origin.tolist(), axes=lrf.rot_matrix.T.tolist()),
                          boundary_wires=boundary_wires(prep.parsed.faces[i]), uv_points=points.tolist(),
                          ray_segments=rays['ray_segments'], probe_rays=rays.get('probe_rays', []),
                          probe_samples=prep.probe_features[i].tolist()))
    return dict(faces=faces, physical_edges=physical_pairs,
                geometric_edges=np.argwhere(np.triu(aag.coaxial_adj_matrix, 1) > 0).tolist(),
                dfs_order=perm.tolist())


def hole_assembly_diagnostics(parsed, instances, physical_pairs):
    """Present rule evidence without casting all FoV rays through a large assembly."""
    from src.parsing.lrf_builder import AxisStabilizedLRFBuilder

    frames = AxisStabilizedLRFBuilder().build_all(parsed)
    evidence_by_face = {face_id: hole['evidence'].get('axial_probe', [])
                        for hole in instances for face_id in hole['face_ids']}
    faces = [dict(face_id=i, lrf=dict(origin=frame.origin.tolist(), axes=frame.rot_matrix.T.tolist()),
                  boundary_wires=boundary_wires(parsed.faces[i]), uv_points=[], ray_segments=[],
                  probe_rays=[], probe_samples=[], decision_probes=evidence_by_face.get(i, []))
             for i, frame in enumerate(frames)]
    return dict(faces=faces, physical_edges=physical_pairs, geometric_edges=[], dfs_order=[],
                fov_omitted=True, encoding_kind='geometry_topology')


def attach_timings(result, start, after_parse, after_graph, after_model):
    end = time.perf_counter()
    result['timings'] = dict(preprocessing_ms=(after_parse-start)*1000, graph_ms=(after_graph-after_parse)*1000,
                             model_decode_ms=(after_model-after_graph)*1000, presentation_ms=(end-after_model)*1000)
    result['elapsed_ms'] = (end-start)*1000
    result['inference_time_ms'] = round(result['elapsed_ms'], 2)


class InferenceEngine:
    def __init__(self, checkpoint, device=None, model_variant="auto"):
        from src.instances.model import InstanceRecognizer, TransferRecognizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = Path(checkpoint)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.config = dict(state.get("model_config", {}))
        trained_variant = self.config.get("variant", "semantic")
        query_bootstrap = model_variant == "unified" and trained_variant == "query"
        if model_variant not in ("auto", trained_variant) and not query_bootstrap:
            if model_variant == "unified":
                raise ValueError("unified requires a unified or query checkpoint")
            raise ValueError(f"Checkpoint is {trained_variant}; requested {model_variant}")
        self.model_variant = "unified" if query_bootstrap else trained_variant
        if query_bootstrap:
            self.config.update(variant="unified", use_geometry=False, hole_subtypes=False)
        if self.model_variant == "semantic":
            self.model = TransferRecognizer(BRepTopologyBackbone(**self.config.get("backbone_kwargs", {})), 25)
        else:
            self.model = InstanceRecognizer(**self.config)
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.ckpt_name = checkpoint.name
        self.val_f1 = state.get("best_val_macro_f1")
        self.provenance = state.get("provenance", {"status": "legacy_checkpoint_unverified_training_lineage"})
        self.thresholds = dict(state.get("thresholds", {"score_threshold": 0.5, "mask_threshold": 0.5}))
        if self.model_variant == "unified":
            from src.holes.crosswalk import HOLE_UNCONFIRMED_ID, hole_crosswalk
            from src.holes.evidence import HOLE_EVIDENCE_VERSION
            from src.holes.taxonomy import HOLE_CLASSES

            if self.model.use_geometry and state.get("hole_evidence_version") != HOLE_EVIDENCE_VERSION:
                raise ValueError("unified checkpoint hole evidence version differs from the extractor")
            supervision = state.get("hole_subtype_supervision") or {}
            trained = supervision.get("trained_class_ids", [])
            self.trained_subtypes = frozenset(
                i for i in trained if isinstance(i, int) and 0 <= i <= HOLE_UNCONFIRMED_ID
            ) if self.model.hole_subtypes and supervision.get("matched_training_instances", 0) > 0 else frozenset()
            self.subtype_threshold = self.thresholds.pop("subtype_threshold", 0.5)
            if not 0 <= self.subtype_threshold <= 1:
                raise ValueError("Subtype threshold must lie in [0,1]")
            self.hole_subtypes = [*HOLE_CLASSES, dict(class_id=HOLE_UNCONFIRMED_ID, en="unconfirmed", cn="孔型未确认")]
            self.hole_crosswalk = hole_crosswalk()
            self.unified_capabilities = dict(
                query_checkpoint_bootstrap=query_bootstrap, geometry_fusion=self.model.use_geometry,
                trained_subtype_ids=sorted(self.trained_subtypes), subtype_threshold=self.subtype_threshold,
                hole_evidence_version=HOLE_EVIDENCE_VERSION if self.model.use_geometry else None,
                training_source=self.provenance.get("source"),
            )

    @torch.no_grad()
    def infer_part(self, step_path, diagnostics=False, include_mesh=False, ground_truth=None):
        from src.instances.decoding import decode_predictions, connected_components_instances
        from src.instances.metrics import evaluate_instances
        step_path = Path(step_path)
        sha = hashlib.sha256(step_path.read_bytes()).hexdigest()
        start = time.perf_counter()
        prep = extract_part_preprocessing_inputs(step_path, heal_topology=False, diagnostics=diagnostics)
        after_parse = time.perf_counter()
        aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
        perm, inv = DegreeHeuristicDFSLinearizer.linearize(aag)
        p, g = prep.to_tensor_dict(self.device), aag.to_tensor_dict(self.device)
        perm_t, inv_t = torch.as_tensor(perm, device=self.device), torch.as_tensor(inv, device=self.device)
        unified = self.model_variant == "unified"
        geometry_evidence = None
        if unified:
            from src.holes.evidence import extract_hole_evidence
            from src.holes.solids import partition_solids

            partition = partition_solids(prep.parsed)
            if self.model.use_geometry:
                geometry_evidence = extract_hole_evidence(prep.parsed, aag.edge_index, solid_partition=partition)
                g.update({key: torch.as_tensor(value, device=self.device) for key, value in geometry_evidence.items()})
        after_graph = time.perf_counter()
        if self.model_variant == "semantic":
            features = self.model.backbone(p, g, perm_t, inv_t)
            fused = torch.cat([features["gat_tokens"], features["face_context"], p["geo"], p["loop_lrf"], p["probe"]], -1)
            outputs = dict(semantic_logits=self.model.cls_head(fused), **features)
        else:
            outputs = self.model(p, g, perm_t, inv_t, diagnostics=diagnostics)
        probabilities = outputs["semantic_logits"].softmax(-1)
        conf, pred = probabilities.max(-1)
        physical_pairs = physical_face_pairs(prep.parsed)
        if self.model_variant == "semantic":
            pairs = torch.tensor(physical_pairs, device=self.device, dtype=torch.long).reshape(-1, 2).T
            # Explicit semantic-connected-component baseline, not a learned instance head.
            joins = (pred[pairs[0]] == pred[pairs[1]]).float()
            instances = connected_components_instances(probabilities, pairs, joins)
        else:
            instances = decode_predictions(outputs, self.model_variant, **self.thresholds)
        if unified:
            from src.holes.unified import attach_hole_diagnostics

            solids, owners, rule_trace = attach_hole_diagnostics(
                prep.parsed, instances, outputs, self.trained_subtypes, self.subtype_threshold,
                diagnostics=diagnostics, solid_partition=partition,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        after_model = time.perf_counter()
        assignment = {}
        for k, instance in enumerate(instances):
            instance.update(instance_id=k, color=color_for(k))
            en = MFCADPP_25_CLASSES[instance["class_id"]]
            instance.update(class_en=en, class_cn=MFCADPP_CN_NAMES.get(en, en))
            for i in instance["face_ids"]:
                assignment[i] = k
        faces, counts = [], {}
        for i, (cls, score) in enumerate(zip(pred.tolist(), conf.tolist())):
            auxiliary = {}
            if unified:
                auxiliary = dict(solid_id=owners[i], semantic_aux_class_id=cls, semantic_aux_score=score)
                instance = instances[assignment[i]] if i in assignment else None
                cls, score = (instance["class_id"], instance["class_score"]) if instance else (24, None)
            en = MFCADPP_25_CLASSES[cls]
            cn = MFCADPP_CN_NAMES.get(en, en)
            counts[cn] = counts.get(cn, 0) + 1
            faces.append(dict(i=i, face_id=i, class_id=cls, en=en, cn=cn, conf=score,
                face_index=i, class_en=en, class_cn=cn, confidence=round(score, 4) if score is not None else None,
                color=color_for(cls, cls == 24), instance_id=assignment.get(i),
                surface_type=int(prep.parsed.face_analytical_info[i]["type_id"]),
                centroid=prep.parsed.face_centroids[i].tolist(), **auxiliary))
        result = dict(schema_version=1, part=step_path.name, part_sha256=sha, num_faces=len(faces),
            ckpt=self.ckpt_name, val_f1=self.val_f1, model_variant=self.model_variant, device=str(self.device),
            instance_method="semantic_connected_components" if self.model_variant == "semantic" else self.model_variant,
            per_face=faces, class_counts=counts, instances=instances, provenance=dict(self.provenance),
            unmatched_feature_faces=[i for i, c in enumerate(pred.tolist()) if c != 24 and i not in assignment])
        if unified:
            result.update(taxonomy_id="mfinstseg25_hole12_v1", solids=solids,
                          capabilities=self.unified_capabilities, hole_crosswalk=self.hole_crosswalk)
        if include_mesh:
            attach_mesh(result, prep.parsed)
        if diagnostics:
            _, gates, norms = self.model.backbone.face_tokenizer.forward_with_diagnostics(p)
            features = outputs
            trace = geometry_diagnostics(prep, aag, perm, physical_pairs)
            for face, weights, branch_norms in zip(trace['faces'], gates.tolist(), norms.tolist()):
                face.update(gate_weights=weights, branch_norms=branch_norms)
            if unified:
                from src.holes.evidence import EDGE_EVIDENCE_FIELDS, FACE_EVIDENCE_FIELDS
                from src.holes.taxonomy import HOLE_CLASSES

                trace["rule_geometry_summary"], rule_by_face = rule_trace
                if geometry_evidence is not None:
                    trace["hole_relation_inputs"] = dict(
                        fields=list(EDGE_EVIDENCE_FIELDS),
                        edge_index=aag.edge_index.tolist(),
                        values=geometry_evidence["hole_edge_evidence"].tolist(),
                    )
                size = len(FACE_EVIDENCE_FIELDS)
                for face in trace["faces"]:
                    i = face["face_id"]
                    if geometry_evidence is not None:
                        values = geometry_evidence["hole_face_evidence"][i]
                        face["hole_input_evidence"] = {
                            name: float(values[j]) if values[j + size] else None
                            for j, name in enumerate(FACE_EVIDENCE_FIELDS)
                        }
                    if i in rule_by_face:
                        rule = rule_by_face[i]
                        face["hole_rule_observation"] = dict(
                            subtype=HOLE_CLASSES[rule["class_id"]]["cn"],
                            role=rule["face_roles"].get(i),
                            thread_status=(rule.get("thread") or {}).get("status"),
                            fastener_status=(rule.get("fastener_relation") or {}).get("status"),
                        )
            similarities = {}
            if len(faces) <= 512:
                for key in ("face_tokens", "gat_tokens", "face_context"):
                    normalized = F.normalize(features[key], dim=-1)
                    similarities[key] = (normalized @ normalized.T).cpu().tolist()
            result['diagnostics'] = dict(trace, embedding_similarity=similarities, similarity_omitted=len(faces)>512)
        if ground_truth is not None:
            gt = normalize_ground_truth(ground_truth, len(faces), sha)
            result["ground_truth"] = gt
            if gt["complete"]:
                result["errors"] = evaluate_instances(instances, gt["instances"], len(faces))
            else:
                result["evaluation_status"] = "incomplete_annotation_not_scored"
        attach_timings(result, start, after_parse, after_graph, after_model)
        return result


class HoleInferenceEngine:
    """Geometric hole instances and suggested machining groups on the shared STEP pipeline."""

    model_variant = 'hole'
    ckpt_name = 'B-Rep 孔特征几何规则'
    val_f1 = None
    device = torch.device('cpu')

    def __init__(self, device=None):
        from src.holes.taxonomy import HOLE_CLASSES, HOLE_METHODS
        if device not in (None, 'cpu', self.device):
            raise ValueError('孔特征几何识别使用 CPU，请使用 --device cpu 或省略该参数')
        self.taxonomy = HOLE_CLASSES
        self.methods = HOLE_METHODS

    def infer_part(self, step_path, diagnostics=False, include_mesh=False, ground_truth=None):
        from src.holes.assembly import recognize_hole_assembly
        from src.holes.taxonomy import HOLE_BACKGROUND_ID, hole_class
        from src.parsing.step_parser import STEPParser

        if ground_truth is not None:
            raise ValueError('孔专用模式的人工标注与验收已暂缓')
        step_path = Path(step_path)
        sha = hashlib.sha256(step_path.read_bytes()).hexdigest()
        start = time.perf_counter()
        parsed = STEPParser(heal_topology=False).parse(step_path)
        after_parse = time.perf_counter()
        after_graph = time.perf_counter()
        instances, solids, solid_owners = recognize_hole_assembly(parsed)
        after_model = time.perf_counter()

        assignment, counts, groups = {}, {}, {}
        for i, instance in enumerate(instances):
            instance.update(hole_class(instance['class_id']), instance_id=i, color=color_for(i))
            counts[instance['class_cn']] = counts.get(instance['class_cn'], 0) + 1
            group = groups.setdefault(instance['method_id'], dict(method_id=instance['method_id'],
                method_cn=instance['method_cn'], instance_count=0, subtype_counts={}))
            group['instance_count'] += 1
            subtype = instance['class_cn']
            group['subtype_counts'][subtype] = group['subtype_counts'].get(subtype, 0) + 1
            for face_id in instance['face_ids']:
                if not 0 <= face_id < parsed.num_faces or face_id in assignment:
                    raise ValueError(f'孔实例面集合冲突：面 #{face_id}')
                assignment[face_id] = instance

        faces = []
        for i, info in enumerate(parsed.face_analytical_info):
            instance = assignment.get(i, {})
            cls = instance.get('class_id', HOLE_BACKGROUND_ID)
            en, cn = instance.get('class_en', 'non_hole'), instance.get('class_cn', '非孔面')
            faces.append(dict(i=i, face_id=i, face_index=i, class_id=cls, en=en, cn=cn,
                class_en=en, class_cn=cn, conf=None, confidence=None, color=color_for(cls, cls == HOLE_BACKGROUND_ID),
                instance_id=instance.get('instance_id'), method_id=instance.get('method_id'),
                method_cn=instance.get('method_cn'), solid_id=solid_owners[i], surface_type=int(info['type_id']),
                centroid=parsed.face_centroids[i].tolist()))
        result = dict(schema_version=1, taxonomy_id='hole_geometry_v2', part=step_path.name, part_sha256=sha,
            num_faces=parsed.num_faces, num_holes=len(instances), ckpt=self.ckpt_name, val_f1=None,
            model_variant=self.model_variant, device=str(self.device), instance_method='brep_hole_geometry',
            per_face=faces, class_counts=counts, instances=instances, unmatched_feature_faces=[], solids=solids,
            method_groups=[groups[m['method_id']] for m in self.methods if m['method_id'] in groups],
            provenance={'recognition': 'brep_geometry_and_topology', 'machining_method': 'geometry_based_suggestion'},
            evaluation_status='human_review_deferred')
        if include_mesh:
            attach_mesh(result, parsed)
        if diagnostics:
            physical_pairs = physical_face_pairs(parsed)
            if parsed.num_faces > 512:
                trace = hole_assembly_diagnostics(parsed, instances, physical_pairs)
            else:
                prep = extract_part_preprocessing_inputs(parsed, diagnostics=True)
                aag = CoaxialEnhancedAAGBuilder().build(parsed, prep.lrf_list)
                perm, _ = DegreeHeuristicDFSLinearizer.linearize(aag)
                trace = geometry_diagnostics(prep, aag, perm, physical_pairs)
            trace['hole_edges'] = [(i, j) for i, j in physical_pairs
                                   if i in assignment and assignment[i] is assignment.get(j)]
            result['diagnostics'] = dict(trace, encoding_kind='geometry_topology', embedding_similarity={})
        attach_timings(result, start, after_parse, after_graph, after_model)
        return result


def create_inference_engine(checkpoint=None, device=None, model_variant="auto"):
    if model_variant != 'hole' and checkpoint is None:
        raise ValueError('A checkpoint is required for the neural inference modes')
    if model_variant == 'hole':
        return HoleInferenceEngine(device=device)
    return InferenceEngine(checkpoint, device=device, model_variant=model_variant)


def infer_part(step_path, checkpoint=None, model_variant="auto", diagnostics=False, **kwargs):
    engine = create_inference_engine(checkpoint, model_variant=model_variant)
    return engine.infer_part(step_path, diagnostics=diagnostics, **kwargs)
