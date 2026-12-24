"""Shared CLI/Web inference. All arrays and meshes use the parser's face IDs."""
from __future__ import annotations

import colorsys
import hashlib
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset.public_benchmarks import MFCADPP_25_CLASSES, MFCADPP_CN_NAMES
from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
from src.encoding.transformer_encoder import BRepTopologyBackbone
from src.parsing.face_tokenizer import extract_part_preprocessing_inputs
from src.semantics.graph import build_semantic_graph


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


def annotation_integer(value, field):
    """Accept legacy integer strings without rounding fractional IDs."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{field} must be an integer')
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{field} must be an integer') from error
    if not isinstance(value, str) and number != value:
        raise ValueError(f'{field} must be an integer')
    return number


def normalize_ground_truth(data, n, sha256, owners=None):
    """Accept human face-set annotations; never fill missing labels from predictions."""
    from src.instances.data import decode_instance_matrix
    from src.instances.annotation_review import normalize_annotation_provenance, normalize_review, validate_instance_owners
    if not isinstance(data, dict):
        raise ValueError("Ground truth must be a JSON object")
    part_sha256 = data.get("part_sha256")
    # A normalized overlay identifies the displayed STEP and retains the original binding separately.
    source_part_sha256 = data.get("source_part_sha256", part_sha256)
    if part_sha256 not in (None, "", sha256) or source_part_sha256 not in (None, "", part_sha256):
        raise ValueError("Ground truth belongs to a different STEP file")
    step_sha256_verified = source_part_sha256 == sha256
    labels = data.get("semantic_labels", data.get("seg"))
    if isinstance(labels, dict):
        if set(labels) != {str(i) for i in range(n)}:
            raise ValueError("Ground-truth semantic keys must match the canonical STEP face IDs")
        labels = [labels[str(i)] for i in range(n)]
    if not isinstance(labels, (list, tuple, np.ndarray)) or len(labels) != n:
        raise ValueError("Ground truth must contain one semantic label per parsed face")
    labels = [annotation_integer(x,"Semantic class ID") if x is not None else -1 for x in labels]
    ignored_ids = data.get("ignored_face_ids", [])
    if not isinstance(ignored_ids, list):
        raise ValueError('Ignored faces must be a list of canonical face IDs')
    ignored = sorted({annotation_integer(i,"Ignored face ID") for i in ignored_ids})
    unlabeled = sorted({i for i, x in enumerate(labels) if x < 0} - set(ignored))
    if any(i < 0 or i >= n for i in ignored) or any(x < -1 or x > 24 for x in labels):
        raise ValueError("Invalid ground-truth face or category ID")
    instances = data.get("instances")
    if instances is None and "inst" in data:
        instances = decode_instance_matrix(data["inst"], labels)
    if not isinstance(instances, list):
        raise ValueError("Missing true instance masks")
    seen, instance_ids, result = set(), set(), []
    for item in instances:
        if not isinstance(item, dict) or not isinstance(item.get('face_ids'),list):
            raise ValueError('Invalid instance face list')
        faces = sorted(annotation_integer(i,"Instance face ID") for i in item["face_ids"])
        cls = annotation_integer(item.get("class_id"),"Instance class ID")
        if not faces or len(set(faces)) != len(faces) or not 0 <= cls < 24 or any(i < 0 or i >= n for i in faces):
            raise ValueError("Invalid instance")
        instance_id = annotation_integer(item.get("instance_id", len(result)),"Instance ID")
        if instance_id < 0 or instance_id in instance_ids:
            raise ValueError("Invalid or duplicate instance ID")
        if seen.intersection(faces) or set(ignored).intersection(faces) or any(labels[i] != cls for i in faces):
            raise ValueError("Overlapping or semantically inconsistent instance annotation")
        seen.update(faces)
        instance_ids.add(instance_id)
        result.append(dict(instance_id=instance_id, class_id=cls, face_ids=faces))
        if item.get('solid_id') is not None:
            result[-1]['solid_id'] = item['solid_id']
    missing = {i for i, c in enumerate(labels) if 0 <= c < 24} - seen - set(ignored)
    if missing:
        raise ValueError(f"Feature faces have no instance annotation: {sorted(missing)}")
    complete = not ignored and not unlabeled
    review = normalize_review(data, result, n, owners=owners)
    review.update(normalize_annotation_provenance(data, labels, ignored))
    if review['review_confirmed'] and (not complete or not step_sha256_verified):
        raise ValueError('Review confirmation requires a complete annotation bound to the STEP SHA256')
    if review['review_confirmed'] and owners is not None:
        validate_instance_owners(result, owners)
    return dict(semantic_labels=labels, instances=result, ignored_face_ids=ignored,
                unlabeled_face_ids=unlabeled, part_sha256=sha256, source_part_sha256=source_part_sha256 or None,
                step_sha256_verified=step_sha256_verified, complete=complete, **review)


def physical_face_pairs(parsed):
    return sorted({tuple(sorted((i, j))) for i, neighbors in enumerate(parsed.face_adj_list)
                   for j, _ in neighbors if i != j})


def attach_mesh(result, parsed):
    result['mesh'] = triangulate_faces(parsed)
    for mesh, face in zip(result['mesh'], result['per_face']):
        mesh.update(color=face['color'], label=face['cn'], conf=face['conf'])


def geometry_diagnostics(prep, aag, perm, physical_pairs, *, geometric_pairs=None):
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
    if geometric_pairs is None:
        geometric_pairs = np.argwhere(np.triu(aag.coaxial_adj_matrix, 1) > 0).tolist()
    return dict(faces=faces, physical_edges=physical_pairs, geometric_edges=geometric_pairs,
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


@dataclass(frozen=True)
class MeasuredAssemblyRules:
    part_sha256: str
    observations: tuple


@dataclass(frozen=True)
class PreparedPart:
    """In-memory canonical inputs reusable for a matched whole/solid comparison."""

    part_sha256: str
    diagnostics: bool
    prep: object
    aag: object | None
    perm: np.ndarray | None
    inverse: np.ndarray | None
    partition: tuple | None
    geometry_evidence: dict | None
    timings: dict
    local_graphs: dict | None = None
    fast_face_preprocessing: bool = False

    def edge_index(self):
        if self.aag is not None:
            return self.aag.edge_index
        edges = [ids[graph.edge_index] for ids, graph in self.local_graphs.values()]
        return np.concatenate(edges, axis=1) if edges else np.empty((2, 0), dtype=np.int64)


def _assembly_scope(scope, variant):
    if scope not in ('whole', 'solid'):
        raise ValueError("assembly_scope must be 'whole' or 'solid'")
    if scope == 'solid' and variant != 'unified':
        raise ValueError("solid assembly scope requires unified mode")
    return scope


def _solid_face_groups(partition):
    regions, owners = partition
    groups = {region.solid_id: [] for region in regions}
    for face_id, owner in enumerate(owners):
        if owner is not None:
            groups[owner].append(face_id)
    return groups


def _is_fully_owned_single_solid(partition):
    regions, owners = partition
    return len(regions) == 1 and all(owner is not None for owner in owners)


class InferenceEngine:
    def __init__(self, checkpoint, device=None, model_variant="auto", assembly_scope=None, *,
                 direct_local_graph=False, fast_face_preprocessing=False):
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
        training_scope = state.get("assembly_scope")
        self.training_assembly_scope = "whole" if training_scope is None else training_scope
        self.assembly_scope = _assembly_scope(
            self.training_assembly_scope if assembly_scope is None else assembly_scope, self.model_variant)
        if "profile_refiner" in self.config and self.assembly_scope != "solid":
            raise ValueError("Profile review needs solid-local geometry and query IDs")
        self.direct_local_graph = direct_local_graph
        self.fast_face_preprocessing = fast_face_preprocessing
        if (direct_local_graph or fast_face_preprocessing) and self.assembly_scope != 'solid':
            raise ValueError("Direct local graphs and fast face preprocessing require solid assembly scope")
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
            from src.instances.subtype_calibration import checkpoint_subtype_calibration

            if self.model.use_geometry and state.get("hole_evidence_version") != HOLE_EVIDENCE_VERSION:
                raise ValueError("unified checkpoint hole evidence version differs from the extractor")
            calibration = checkpoint_subtype_calibration(state, head_enabled=self.model.hole_subtypes)
            self.trained_subtypes = frozenset(calibration['validated_class_ids'])
            self.subtype_threshold = calibration['threshold'] if self.trained_subtypes else .5
            self.thresholds.pop('subtype_threshold', None)
            self.hole_subtypes = [*HOLE_CLASSES, dict(class_id=HOLE_UNCONFIRMED_ID, en="unconfirmed", cn="孔型未确认")]
            self.hole_crosswalk = hole_crosswalk()
            self.unified_capabilities = dict(
                query_checkpoint_bootstrap=query_bootstrap, geometry_fusion=self.model.use_geometry,
                trained_subtype_ids=calibration['trained_class_ids'], enabled_subtype_ids=calibration['validated_class_ids'],
                subtype_threshold=calibration['threshold'], subtype_calibration=calibration,
                hole_evidence_version=HOLE_EVIDENCE_VERSION if self.model.use_geometry else None,
                training_source=self.provenance.get("source"), training_assembly_scope=self.training_assembly_scope,
            )

    def prepare_part(self, step_path, diagnostics=False, *, direct_local_graph=None, fast_face_preprocessing=None):
        from src.parsing.step_parser import STEPParser

        if fast_face_preprocessing is None:
            fast_face_preprocessing = self.fast_face_preprocessing and self.assembly_scope == 'solid'
        if fast_face_preprocessing:
            _assembly_scope('solid', self.model_variant)
        step_path = Path(step_path)
        start = time.perf_counter()
        sha = hashlib.sha256(step_path.read_bytes()).hexdigest()
        parsed = STEPParser(heal_topology=False).parse(step_path)
        after_parse = time.perf_counter()
        if "profile_refiner" in self.config and self.assembly_scope == "solid":
            from src.instances.plate_engine import prepare_overflow
            routed = prepare_overflow(parsed, sha, diagnostics, start, after_parse,
                                      self.model.num_queries, self.config["profile_refiner"]["plate_sha256"])
            if routed is not None:
                return routed
        prep = extract_part_preprocessing_inputs(parsed, diagnostics=diagnostics, fast_fov=fast_face_preprocessing)
        after_features = time.perf_counter()
        partition = None
        if self.model_variant == 'unified':
            from src.holes.solids import partition_solids

            regions, owners = partition_solids(parsed)
            partition = (tuple(regions), tuple(owners))
        if self.config.get('backbone_kwargs', {}).get('solid_geo_normalization', False):
            from src.holes.solids import partition_solids
            from src.parsing.face_tokenizer import solid_normalized_geo

            prep.geo_features = solid_normalized_geo(parsed, partition[1] if partition else partition_solids(parsed)[1])
        before_graph = time.perf_counter()
        timings = dict(parse_ms=(after_parse-start)*1000, face_features_ms=(after_features-after_parse)*1000,
                       partition_ms=(before_graph-after_features)*1000)
        prepared = PreparedPart(sha, diagnostics, prep, None, None, None, partition, None, timings,
                                fast_face_preprocessing=fast_face_preprocessing)
        if direct_local_graph is None:
            direct_local_graph = self.direct_local_graph and self.assembly_scope == 'solid'
        return self._prepare_graph(prepared, direct_local_graph)

    def _prepare_graph(self, prepared, direct_local_graph):
        start = time.perf_counter()
        if direct_local_graph:
            _assembly_scope('solid', self.model_variant)
            direct_local_graph = not _is_fully_owned_single_solid(prepared.partition)
        builder = CoaxialEnhancedAAGBuilder()
        prep = prepared.prep
        aag = perm = inverse = local_graphs = None
        if direct_local_graph:
            local_graphs = {
                sid: (np.asarray(ids, dtype=np.int64), builder.build(prep.parsed, prep.lrf_list, face_ids=ids))
                for sid, ids in _solid_face_groups(prepared.partition).items() if ids
            }
        else:
            aag = builder.build(prep.parsed, prep.lrf_list)
            perm, inverse = DegreeHeuristicDFSLinearizer.linearize(aag)
        after_graph = time.perf_counter()
        candidate = replace(prepared, aag=aag, perm=perm, inverse=inverse, local_graphs=local_graphs)
        evidence = None
        if prepared.partition is not None and self.model.use_geometry:
            from src.holes.evidence import extract_hole_evidence

            edge_index = candidate.edge_index()
            if direct_local_graph and prepared.aag is not None and prepared.geometry_evidence is not None:
                edge_rows = {tuple(pair): i for i, pair in enumerate(prepared.aag.edge_index.T)}
                selection = [edge_rows[tuple(pair)] for pair in edge_index.T]
                evidence = dict(hole_face_evidence=prepared.geometry_evidence['hole_face_evidence'],
                                hole_edge_evidence=prepared.geometry_evidence['hole_edge_evidence'][selection])
            else:
                evidence = extract_hole_evidence(prep.parsed, edge_index, solid_partition=prepared.partition)
        timings = dict(prepared.timings, graph_ms=(after_graph-start)*1000)
        if evidence is not None:
            timings['hole_evidence_ms'] = (time.perf_counter()-after_graph)*1000
        return replace(candidate, geometry_evidence=evidence, timings=timings)

    def _profile_scope(self, instances, outputs, ids, parsed, observed=None):
        if "profile_refiner" not in self.config or "candidate_review" not in outputs:
            return instances
        from src.instances.profile_geometry import observed_geometry, local_geometry
        from src.instances.profile_refiner import refine
        cfg = self.config["profile_refiner"]
        if len(ids) > cfg["max_review_faces"]:
            outputs["profile_status"] = "candidate_fallback_large_solid"
            return instances
        f,e = observed if observed is not None else observed_geometry(parsed)
        faces,edges = local_geometry(f[ids], e)
        reviewed,audit = refine(instances, outputs["candidate_rows"], faces, edges,
                                self.model, self.model.num_queries)
        outputs["profile_audit"] = audit
        outputs["profile_status"] = "reviewed"
        return reviewed

    def _predict_solids(self, p, g, groups, diagnostics, prepared, independent_masks=None):
        from src.encoding.local_graph import induce_graph
        from src.instances.decoding import decode_predictions

        instances, dfs_order, subtypes = [], [], []
        query_offset = 0
        edge_offset = 0
        face_count = len(p['geo'])
        outputs = {'semantic_logits': p['geo'].new_full((face_count, 25), -torch.inf)}
        outputs['semantic_logits'][:, 24] = 0
        face_keys = ('semantic_logits',)
        if diagnostics:
            face_keys += ('face_tokens', 'gat_tokens', 'face_context')
        observed = None
        if "profile_refiner" in self.config:
            from src.instances.profile_geometry import observed_geometry
            observed = observed_geometry(prepared.prep.parsed)
        for solid_id, ids in groups.items():
            if not ids:
                continue
            index = torch.as_tensor(ids, device=self.device)
            local_p = {key: value.index_select(0, index) for key, value in p.items()}
            if prepared.local_graphs is None:
                local_g, perm, inverse = induce_graph(g, index)
            else:
                _, graph = prepared.local_graphs[solid_id]
                local_g = graph.to_tensor_dict(self.device)
                perm, inverse = (index.new_tensor(order) for order in DegreeHeuristicDFSLinearizer.linearize(graph))
                if prepared.geometry_evidence is not None:
                    edge_count = graph.edge_index.shape[1]
                    evidence = prepared.geometry_evidence
                    local_g.update(hole_face_evidence=torch.as_tensor(evidence['hole_face_evidence'][ids], device=self.device),
                                   hole_edge_evidence=torch.as_tensor(
                                       evidence['hole_edge_evidence'][edge_offset:edge_offset+edge_count], device=self.device))
                    edge_offset += edge_count
            local = self.model(local_p, local_g, perm, inverse, diagnostics=diagnostics)
            for key in face_keys:
                values = local[key]
                if key not in outputs:
                    outputs[key] = values.new_zeros((face_count, *values.shape[1:]))
                outputs[key][index] = values
            dfs_order.extend(index[perm].tolist())
            decoded = decode_predictions(local, 'unified', **self.thresholds)
            decoded = self._profile_scope(decoded, local, ids, prepared.prep.parsed, observed)
            if "profile_status" in local:
                outputs.setdefault("profile_scopes", []).append(dict(solid_id=solid_id,
                        status=local["profile_status"], face_count=len(ids)))
            for instance in decoded:
                if "candidate_revision" in instance:
                    from src.instances.candidate_review import globalize
                    globalize(instance, ids, query_offset)
                instance['face_ids'] = [ids[i] for i in instance['face_ids']]
                instance['local_query_id'] = instance['query_id']
                instance['query_id'] += query_offset
                instance['solid_id'] = solid_id
                instances.append(instance)
            if "candidate_review" in local:
                from src.instances.candidate_review import observation_rows
                if independent_masks is not None:
                    independent_masks.extend({ids[i] for i in row["face_ids"]}
                                             for row in local["candidate_rows"] if row["independent"])
                outputs.setdefault("feature_candidates", []).extend(
                    observation_rows(prepared.prep.parsed, local, solid_id, ids, query_offset))
            query_offset += len(local['query_class_logits'])
            if 'hole_subtype_logits' in local:
                subtypes.append(local['hole_subtype_logits'])
        if subtypes:
            outputs['hole_subtype_logits'] = torch.cat(subtypes)
        return outputs, instances, np.asarray(dfs_order, dtype=np.int64)

    def measure_assembly_rules(self, prepared):
        if "profile_refiner" in self.config:
            from src.instances.plate_engine import PreparedPlate
            if isinstance(prepared, PreparedPlate):
                return None
        if self.model_variant != 'unified' or prepared.partition is None:
            raise ValueError('Assembly rule measurements require unified preparation')
        from src.holes.assembly import recognize_hole_assembly

        observations = recognize_hole_assembly(prepared.prep.parsed, solid_partition=prepared.partition)
        return MeasuredAssemblyRules(prepared.part_sha256, observations)

    @torch.no_grad()
    def infer_part(self, step_path, diagnostics=False, include_mesh=False, ground_truth=None, *,
                   prepared=None, assembly_scope=None, direct_local_graph=None, fast_face_preprocessing=None,
                   measured_rules=None, independent_masks=None):
        from src.instances.decoding import decode_predictions, connected_components_instances
        from src.instances.metrics import evaluate_instances
        step_path = Path(step_path)
        unified = self.model_variant == 'unified'
        scope = _assembly_scope(self.assembly_scope if assembly_scope is None else assembly_scope, self.model_variant)
        reused = prepared is not None
        if "profile_refiner" in self.config:
            from src.instances.plate_engine import PreparedPlate
            if scope != "solid":
                raise ValueError("Profile review requires solid assembly scope")
            if isinstance(prepared, PreparedPlate):
                return prepared.present(step_path, diagnostics, include_mesh, ground_truth, self.model.num_queries)
        if direct_local_graph is None:
            direct_local_graph = self.direct_local_graph or (reused and prepared.local_graphs is not None)
        if direct_local_graph:
            _assembly_scope('solid', self.model_variant)
        native_graph = direct_local_graph and scope == 'solid'
        scope_start = time.perf_counter()
        if reused:
            sha = hashlib.sha256(step_path.read_bytes()).hexdigest()
            if (prepared.part_sha256 != sha or prepared.diagnostics != diagnostics
                    or (prepared.partition is not None) != unified
                    or (prepared.geometry_evidence is not None) != (unified and self.model.use_geometry)):
                raise ValueError('Prepared input differs in STEP hash, diagnostic mode or geometry requirements')
            if fast_face_preprocessing is not None and fast_face_preprocessing != prepared.fast_face_preprocessing:
                raise ValueError('Prepared input differs in face preprocessing backend')
            native_graph = native_graph and not _is_fully_owned_single_solid(prepared.partition)
            if native_graph != (prepared.local_graphs is not None):
                prepared = self._prepare_graph(prepared, native_graph)
        else:
            if fast_face_preprocessing is None:
                fast_face_preprocessing = self.fast_face_preprocessing and scope == 'solid'
            prepared = self.prepare_part(step_path, diagnostics, direct_local_graph=native_graph,
                                         fast_face_preprocessing=fast_face_preprocessing)
            if "profile_refiner" in self.config and isinstance(prepared, PreparedPlate):
                return prepared.present(step_path, diagnostics, include_mesh, ground_truth, self.model.num_queries)
            scope_start = time.perf_counter()
        sha, prep, aag = prepared.part_sha256, prepared.prep, prepared.aag
        if measured_rules is not None and (not unified or measured_rules.part_sha256 != sha):
            raise ValueError('Rule measurements differ in STEP hash or model variant')
        perm, inv, partition = prepared.perm, prepared.inverse, prepared.partition
        geometry_evidence = prepared.geometry_evidence
        model_start = time.perf_counter()
        p, g = prep.to_tensor_dict(self.device), None
        if unified and "step_ownership" in self.config:
            from src.instances.step_geometry import plane_data
            if scope == "solid" or _is_fully_owned_single_solid(partition):
                p["step_planes"] = plane_data(prep.parsed).to(self.device)
        if aag is not None:
            g = aag.to_tensor_dict(self.device)
            perm_t, inv_t = torch.as_tensor(perm, device=self.device), torch.as_tensor(inv, device=self.device)
            if geometry_evidence is not None:
                g.update({key: torch.as_tensor(value, device=self.device) for key, value in geometry_evidence.items()})
        groups, unassigned = {}, {}
        scoped_queries = False
        if unified:
            regions, owners = partition
            groups = _solid_face_groups(partition)
            scoped_queries = scope == 'solid' and not _is_fully_owned_single_solid(partition)
            if scoped_queries:
                memberships = Counter(face_id for region in regions for face_id in region.face_ids)
                unassigned = {i: 'shared_solid_face' if memberships[i] > 1 else 'no_solid_owner'
                              for i, owner in enumerate(owners) if owner is None}
        if self.model_variant == "semantic":
            features = self.model.backbone(p, g, perm_t, inv_t)
            fused = torch.cat([features["gat_tokens"], features["face_context"], p["geo"], p["loop_lrf"], p["probe"]], -1)
            outputs = dict(semantic_logits=self.model.cls_head(fused), **features)
        elif scoped_queries:
            outputs, instances, perm = self._predict_solids(p, g, groups, diagnostics, prepared, independent_masks)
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
        elif not scoped_queries:
            instances = decode_predictions(outputs, self.model_variant, **self.thresholds)
            if "candidate_review" in outputs:
                from src.instances.candidate_review import observation_rows
                solid_id, ids = next(iter(groups.items()))
                if independent_masks is not None:
                    independent_masks.extend({ids[i] for i in row["face_ids"]}
                                             for row in outputs["candidate_rows"] if row["independent"])
                instances = self._profile_scope(instances, outputs, ids, prep.parsed)
                if "profile_status" in outputs:
                    outputs["profile_scopes"] = [dict(solid_id=solid_id, status=outputs["profile_status"],
                                                       face_count=len(ids))]
                outputs["feature_candidates"] = observation_rows(prep.parsed, outputs, solid_id, ids, 0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        after_model = time.perf_counter()
        if unified:
            from src.holes.unified import attach_hole_diagnostics

            solids, owners, rule_trace = attach_hole_diagnostics(
                prep.parsed, instances, outputs, self.trained_subtypes, self.subtype_threshold,
                diagnostics=diagnostics, solid_partition=partition,
                supervised_subtypes=self.unified_capabilities['trained_subtype_ids'],
                rule_observations=measured_rules.observations if measured_rules is not None else None,
                include_geometry_view=True,
            )
        after_rules = time.perf_counter()
        assignment = {}
        for k, instance in enumerate(instances):
            instance.update(instance_id=k, color=color_for(k))
            if "step_ownership" in instance:
                instance["evidence"]["mask_source"] = "transformer_query_with_step_ownership"
            en = MFCADPP_25_CLASSES[instance["class_id"]]
            instance.update(class_en=en, class_cn=MFCADPP_CN_NAMES.get(en, en))
            for i in instance["face_ids"]:
                assignment[i] = k
        faces, counts = [], {}
        for i, (cls, score) in enumerate(zip(pred.tolist(), conf.tolist())):
            auxiliary = {}
            if unified:
                auxiliary = dict(solid_id=owners[i], semantic_aux_class_id=cls, semantic_aux_score=score)
                if i in unassigned:
                    auxiliary.update(semantic_aux_class_id=None, semantic_aux_score=None,
                                     unassigned_reason=unassigned[i])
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
            emitted = Counter(instance['solid_id'] for instance in instances)
            per_solid = [dict(solid_id=solid_id, face_count=len(ids), emitted_instances=emitted[solid_id],
                              query_capacity=(self.model.num_queries if ids else 0) if scope == 'solid' else None)
                         for solid_id, ids in groups.items()]
            query_capacity = self.model.num_queries if scope == 'whole' else sum(row['query_capacity'] for row in per_solid)
            result.update(taxonomy_id="mfinstseg25_hole12_v1", solids=solids,
                          capabilities=self.unified_capabilities, hole_crosswalk=self.hole_crosswalk,
                          assembly_scope=scope, per_solid=per_solid, query_capacity=query_capacity,
                          face_preprocessing_backend='aabb' if prepared.fast_face_preprocessing else 'dense',
                          graph_origin=('native_local' if prepared.local_graphs is not None
                                        else 'induced' if scoped_queries else 'full'),
                          unassigned_face_ids=list(unassigned),
                          unassigned_faces=[dict(face_id=i, reason=reason) for i, reason in unassigned.items()])
        if include_mesh:
            attach_mesh(result, prep.parsed)
        if diagnostics:
            _, gates, norms = self.model.backbone.face_tokenizer.forward_with_diagnostics(p)
            features = outputs
            geometric_pairs, edge_indices = None, prepared.edge_index()
            relation_order = slice(None)
            if scoped_queries:
                owner_ids = np.asarray([-1 if owner is None else owner for owner in owners])
                source, target = owner_ids[edge_indices]
                selected = np.flatnonzero((source >= 0) & (source == target))
                relation_order = selected[np.lexsort(edge_indices[::-1, selected])]
                edge_indices = edge_indices[:, relation_order]
                physical_pairs = [(i, j) for i, j in physical_pairs if owner_ids[i] >= 0 and owner_ids[i] == owner_ids[j]]
                if aag is not None:
                    geometric_pairs = [(i, j) for i, j in np.argwhere(np.triu(aag.coaxial_adj_matrix, 1) > 0)
                                       if owner_ids[i] >= 0 and owner_ids[i] == owner_ids[j]]
                else:
                    geometric_pairs = sorted(tuple(pair) for ids, graph in prepared.local_graphs.values()
                                             for pair in ids[np.argwhere(np.triu(graph.coaxial_adj_matrix, 1) > 0)])
                geometric_pairs = [[int(i), int(j)] for i, j in geometric_pairs]
            trace = geometry_diagnostics(prep, aag, perm, physical_pairs, geometric_pairs=geometric_pairs)
            for face, weights, branch_norms in zip(trace['faces'], gates.tolist(), norms.tolist()):
                observed = face['face_id'] not in unassigned
                face.update(gate_weights=weights if observed else [], branch_norms=branch_norms if observed else [])
            if unified:
                from src.holes.evidence import EDGE_EVIDENCE_FIELDS, FACE_EVIDENCE_FIELDS
                from src.holes.taxonomy import HOLE_CLASSES

                trace["rule_geometry_summary"], rule_by_face, trace["hole_geometry_view"] = rule_trace
                if geometry_evidence is not None:
                    trace["hole_relation_inputs"] = dict(
                        fields=list(EDGE_EVIDENCE_FIELDS),
                        edge_index=edge_indices.tolist(),
                        values=geometry_evidence["hole_edge_evidence"][relation_order].tolist(),
                    )
                size = len(FACE_EVIDENCE_FIELDS)
                for face in trace["faces"]:
                    i = face["face_id"]
                    if geometry_evidence is not None and i not in unassigned:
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
            if len(faces) <= 512 and 'face_context' in features:
                if scoped_queries:
                    different_scope = np.argwhere((owner_ids[:, None] != owner_ids[None, :]) | (owner_ids[:, None] < 0))
                for key in ("face_tokens", "gat_tokens", "face_context"):
                    normalized = F.normalize(features[key], dim=-1)
                    similarities[key] = (normalized @ normalized.T).cpu().tolist()
                    if scoped_queries:
                        for i, j in different_scope:
                            similarities[key][i][j] = None
            result['diagnostics'] = dict(trace, embedding_similarity=similarities, similarity_omitted=not similarities)
        if ground_truth is not None:
            gt = normalize_ground_truth(ground_truth, len(faces), sha, owners if unified else None)
            result["ground_truth"] = gt
            draft = (bool(gt.get("provisional_face_sources"))
                     or "review_confirmed" in ground_truth and not gt["review_confirmed"]
                     or ground_truth.get("annotation_status") == "human_draft_requires_review")
            if not gt["step_sha256_verified"]:
                result["evaluation_status"] = "unbound_annotation_not_scored"
            elif gt["complete"] and not draft:
                result["errors"] = evaluate_instances(instances, gt["instances"], len(faces))
            else:
                result["evaluation_status"] = ("draft_annotation_not_scored" if gt["complete"]
                                               else "incomplete_annotation_not_scored")
        if "feature_candidates" in outputs:
            from src.instances.candidate_review import reconcile
            reconcile(instances, outputs["feature_candidates"])
            result["feature_candidates"] = outputs["feature_candidates"]
        if "profile_refiner" in self.config:
            result["profile_route"] = dict(branch="general", reason="solid_profiles",
                scopes=outputs.get("profile_scopes", []), query_capacity=self.model.num_queries,
                max_review_faces=self.config["profile_refiner"]["max_review_faces"],
                instance_count=len(instances))
            result["provenance"]["profile_route"] = result["profile_route"]
            result["provenance"]["uncalibrated_scores"] = True
        result['semantic_graph'] = build_semantic_graph(result, rule_trace[2] if unified else None)
        scope_end = time.perf_counter()
        if unified:
            result['timings'] = dict(prepared.timings, model_decode_ms=(after_model-model_start)*1000,
                                     rule_measurement_ms=(after_rules-after_model)*1000,
                                     presentation_ms=(scope_end-after_rules)*1000)
            result.update(preprocessing_reused=reused, scope_elapsed_ms=(scope_end-scope_start)*1000)
        else:
            result['timings'] = dict(preprocessing_ms=prepared.timings['parse_ms'] + prepared.timings['face_features_ms'],
                                     graph_ms=prepared.timings['graph_ms'],
                                     model_decode_ms=(after_model-scope_start)*1000,
                                     presentation_ms=(scope_end-after_model)*1000)
        result['elapsed_ms'] = sum(result['timings'].values())
        result['inference_time_ms'] = round(result['elapsed_ms'], 2)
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
        from src.holes.unified import hole_geometry_view

        result['semantic_graph'] = build_semantic_graph(result, hole_geometry_view(instances, [], {}))
        attach_timings(result, start, after_parse, after_graph, after_model)
        return result


def create_inference_engine(checkpoint=None, device=None, model_variant="auto", assembly_scope=None, *,
                            direct_local_graph=False, fast_face_preprocessing=False):
    if model_variant != 'hole' and checkpoint is None:
        raise ValueError('A checkpoint is required for the neural inference modes')
    if model_variant == 'plate':
        from src.instances.plate_engine import PlateInferenceEngine
        if assembly_scope == 'whole' or direct_local_graph or fast_face_preprocessing:
            raise ValueError("轴向板件模式使用独立的单实体几何图")
        return PlateInferenceEngine(checkpoint, device)
    if model_variant == 'hole':
        _assembly_scope('whole' if assembly_scope is None else assembly_scope, model_variant)
        if direct_local_graph or fast_face_preprocessing:
            _assembly_scope('solid', model_variant)
        return HoleInferenceEngine(device=device)
    return InferenceEngine(checkpoint, device=device, model_variant=model_variant, assembly_scope=assembly_scope,
                           direct_local_graph=direct_local_graph, fast_face_preprocessing=fast_face_preprocessing)


def infer_part(step_path, checkpoint=None, model_variant="auto", diagnostics=False, *, assembly_scope=None,
               direct_local_graph=False, fast_face_preprocessing=False, **kwargs):
    engine = create_inference_engine(checkpoint, model_variant=model_variant, assembly_scope=assembly_scope,
                                     direct_local_graph=direct_local_graph, fast_face_preprocessing=fast_face_preprocessing)
    return engine.infer_part(step_path, diagnostics=diagnostics, **kwargs)
