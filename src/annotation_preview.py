"""Canonical STEP geometry for review work that needs no model prediction."""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zlib import error as GzipError

from src.inference import attach_mesh, boundary_wires, normalize_ground_truth, physical_face_pairs


@dataclass(frozen=True)
class AnnotationGeometry:
    part_sha256: str
    owners: tuple
    payload: dict
    parsed: object | None


# Bump when the canonical face mapping, serialized geometry or meshing changes.
PREVIEW_CACHE_VERSION = 1
STEP_DIGEST = re.compile('[0-9a-f]{64}')


class AnnotationPreviewCache:
    """Optional restart-safe cache for meshes and topology, with no label state."""

    def __init__(self, root):
        from OCC import VERSION

        self.directory = Path(root) / f'v{PREVIEW_CACHE_VERSION}-occ{VERSION}'

    def _path(self, sha256):
        if not STEP_DIGEST.fullmatch(sha256):
            raise ValueError('invalid STEP digest')
        # Keep deep Windows workspace paths short and verify the full digest on read.
        return self.directory / f'{sha256[:24]}.json.gz'

    def load(self, sha256):
        try:
            with gzip.open(self._path(sha256), 'rt', encoding='utf-8') as source:
                record = json.load(source)
            payload, owners = record['payload'], record['owners']
            count = payload['num_faces']
            if (payload['part_sha256'] != sha256 or payload['annotation_preview'] is not True
                    or len(owners) != count or len(payload['mesh']) != count or len(payload['per_face']) != count
                    or any(mesh['face_id'] != i or face['face_id'] != i or face['solid_id'] != owners[i]
                           for i, (mesh, face) in enumerate(zip(payload['mesh'], payload['per_face'])))):
                return None
            return AnnotationGeometry(sha256, tuple(owners), payload, None)
        except (OSError, EOFError, GzipError, ValueError, KeyError, TypeError):
            return None

    def store(self, geometry):
        path = self._path(geometry.part_sha256)
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
            # Cache pure geometry before attaching any current draft.
            data = json.dumps(dict(payload=geometry.payload, owners=geometry.owners),
                              ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            with gzip.open(temporary, 'wb', compresslevel=1) as target:
                target.write(data)
            temporary.replace(path)
        except OSError:
            # The cache is an optimization. A full/locked directory must not block review.
            return
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


def preview_face_geometry(parsed, face_id):
    from src.parsing.lrf_builder import AxisStabilizedLRFBuilder

    if type(face_id) is not int or not 0 <= face_id < parsed.num_faces:
        raise ValueError('面 ID 不属于当前 STEP')
    frame, = AxisStabilizedLRFBuilder().build_faces(parsed, (face_id,))
    return dict(face_id=face_id, lrf=dict(origin=frame.origin.tolist(),axes=frame.rot_matrix.T.tolist()),
                boundary_wires=boundary_wires(parsed.faces[face_id]), uv_points=[], ray_segments=[],
                probe_rays=[], probe_samples=[], decision_probes=[])


def prepare_annotation_geometry(path, sha256):
    from src.holes.solids import partition_solids
    from src.parsing.step_parser import STEPParser

    start=perf_counter()
    part=STEPParser(heal_topology=False).parse(path)
    regions, owners=partition_solids(part)
    after_parse=perf_counter()
    faces=[dict(i=i, face_id=i, face_index=i, class_id=24, en='stock', cn='待查看面',
                class_en='stock', class_cn='待查看面', conf=None, confidence=None, color='#788391',
                instance_id=None, solid_id=owners[i], surface_type=int(part.face_analytical_info[i]['type_id']),
                centroid=part.face_centroids[i].tolist()) for i in range(part.num_faces)]
    solids=[dict(solid_id=region.solid_id, name=f'实体 #{region.solid_id+1}', kind='other',
                 num_instances=0, face_ids=[i for i in region.face_ids if owners[i]==region.solid_id],
                 external_threads=[]) for region in regions]
    diagnostics=dict(faces=[], physical_edges=[list(edge) for edge in physical_face_pairs(part)], geometric_edges=[],
                     dfs_order=[], lazy_face_geometry=True, fov_omitted=True, encoding_kind='geometry_topology')
    payload=dict(schema_version=1, part_sha256=sha256, num_faces=part.num_faces, ckpt='STEP 草稿预览',
                 model_variant='annotation', annotation_preview=True, instance_method='annotation_preview',
                 device='cpu', val_f1=None, per_face=faces, instances=[], solids=solids,
                 class_counts={}, diagnostics=diagnostics)
    attach_mesh(payload, part)
    end=perf_counter()
    payload.update(timings=dict(parse_ms=(after_parse-start)*1000, presentation_ms=(end-after_parse)*1000),
                   elapsed_ms=(end-start)*1000)
    return AnnotationGeometry(sha256, tuple(owners), payload, part)


def annotation_preview(geometry, draft, *, cache_source='raw'):
    """Overlay the current draft on cached geometry without reusing old labels."""
    payload=dict(geometry.payload, evaluation_status='annotation_preview_not_scored',
                 server_preprocessing_cache_hit=cache_source != 'raw', preview_cache_source=cache_source)
    if draft is not None:
        truth=normalize_ground_truth(draft, len(geometry.owners), geometry.part_sha256, geometry.owners)
        payload['ground_truth']=truth
        counts=Counter()
        for instance in truth['instances']:
            owners={geometry.owners[i] for i in instance['face_ids']}
            if len(owners)==1 and None not in owners:
                counts[next(iter(owners))]+=1
        payload['solids']=[dict(solid, num_instances=counts[solid['solid_id']]) for solid in payload['solids']]
    return payload
