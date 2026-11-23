"""Index assembly solids without changing the STEP parser's global face IDs."""
from dataclasses import dataclass, field
import math
from sys import float_info

from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN, TopAbs_ON, TopAbs_OUT, TopAbs_SOLID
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


def bounded_material_probe(region, tolerance):
    """Skip point classifications clearly outside a valid bounded solid."""
    def classify(point):
        return region.contains(point, tolerance)

    shape = region.shape
    bounds = Bnd_Box()
    try:
        if shape.IsNull() or shape.Orientation() != TopAbs_FORWARD or not 0 <= tolerance < math.inf:
            return classify
        # Exact B-Rep bounds are independent of any display mesh on the shape.
        brepbndlib.AddOptimal(shape, bounds, False, True)
        if bounds.IsVoid() or bounds.IsOpen():
            return classify
        limits = bounds.Get()
        if not all(map(math.isfinite, limits)):
            return classify
    except (RuntimeError, ValueError):
        return classify

    # Keep near-boundary, within-tolerance and numerically uncertain points on
    # the original classifier. The box itself already includes shape tolerances.
    rounding = 32 * float_info.epsilon * max(1., *map(abs, limits))
    pad = 4 * tolerance + rounding
    lower = tuple(value - pad for value in limits[:3])
    upper = tuple(value + pad for value in limits[3:])
    may_reject = None

    def inside(point):
        nonlocal may_reject
        if (may_reject is not False and any(value < lo or value > hi for value, lo, hi in zip(point, lower, upper))
                and all(map(math.isfinite, point))):
            if may_reject is None:
                try:
                    # Reversed and invalid shells can classify infinity as
                    # material. Keep an independent classifier for this check.
                    if BRepCheck_Analyzer(shape).IsValid():
                        infinite = BRepClass3d_SolidClassifier(shape)
                        infinite.PerformInfinitePoint(tolerance)
                        may_reject = infinite.State() == TopAbs_OUT
                    else:
                        may_reject = False
                except (RuntimeError, ValueError):
                    may_reject = False
            if may_reject:
                return False
        return classify(point)

    return inside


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
