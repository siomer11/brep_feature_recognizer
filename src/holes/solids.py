"""Index assembly solids without changing the STEP parser's global face IDs."""
from dataclasses import dataclass, field

from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_SOLID
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import TopoDS_Solid, topods
from OCC.Core.gp import gp_Pnt


@dataclass
class SolidRegion:
    solid_id: int
    shape: TopoDS_Solid
    face_ids: tuple[int, ...]
    _classifier: BRepClass3d_SolidClassifier | None = field(init=False, default=None, repr=False)

    def contains(self, xyz, tolerance):
        if self._classifier is None:
            self._classifier = BRepClass3d_SolidClassifier(self.shape)
        point = gp_Pnt(*(float(value) for value in xyz))
        self._classifier.Perform(point, tolerance)
        return self._classifier.State() in (TopAbs_IN, TopAbs_ON)


def partition_solids(part):
    """Return unique solids and their unambiguous owners for the parsed faces."""
    solid_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(part.shape, TopAbs_SOLID, solid_map)
    faces = TopTools_IndexedMapOfShape()
    for face in part.faces:
        faces.Add(face)

    regions = []
    owners = [None] * part.num_faces
    shared = set()
    for solid_id in range(solid_map.Size()):
        solid = topods.Solid(solid_map.FindKey(solid_id + 1))
        local = TopTools_IndexedMapOfShape()
        topexp.MapShapes(solid, TopAbs_FACE, local)
        ids = tuple(sorted(index - 1 for j in range(1, local.Size() + 1)
                           if (index := faces.FindIndex(local.FindKey(j))) > 0))
        regions.append(SolidRegion(solid_id, solid, ids))
        for face_id in ids:
            if face_id in shared:
                continue
            if owners[face_id] is None:
                owners[face_id] = solid_id
            else:
                owners[face_id] = None
                shared.add(face_id)
    return regions, owners
