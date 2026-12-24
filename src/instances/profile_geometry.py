"""Compact solid-local geometric observations for the post-segmentation contour head.

No STEP identifiers, face ordinals or CAD operation order are model inputs.
Column 0 of each face and the adjacent face references in edges are join keys
only. Discard them after slicing a solid.
"""
import numpy as np


def observed_geometry(raw):
    """Return analytic face records and two face references per physical edge."""
    faces=np.zeros((raw.num_faces,19),dtype=np.float64)
    faces[:,0]=np.arange(raw.num_faces)
    faces[:,2:5]=raw.face_normals
    faces[:,5:8]=raw.face_centroids
    faces[:,8]=raw.face_areas
    for i,info in enumerate(raw.face_analytical_info):
        faces[i,1]=info["type_id"]
        if info["has_axis"]:
            faces[i,9:12]=info["axis_dir"]
            faces[i,12:15]=info["axis_loc"]
        faces[i,15:19]=(info["radius"],info["angular_span_rad"],
                        info["is_concave_rotational"],info["semi_angle_rad"])
    edges=np.zeros((len(raw.edge_info_list),16),dtype=np.float64)
    for k,e in enumerate(raw.edge_info_list):
        adj=e["adj_faces"]
        edges[k,:2]=(list(adj)+[-1,-1])[:2]
        edges[k,2:7]=(e["curve_type_id"],e["convexity_id"],e["length"],e["radius"],e["dihedral_angle"])
        edges[k,7:10]=e["mid_xyz"]
        edges[k,10:13]=e["tangent"]
        if e["center"] is not None:
            edges[k,13:16]=e["center"]
    if not np.isfinite(faces).all() or not np.isfinite(edges).all():
        raise ValueError("Nonfinite profile observations")
    return faces,edges


def local_geometry(faces,edges):
    """Remap canonical STEP identifiers inside one requested solid."""
    ids={int(i):k for k,i in enumerate(faces[:,0])}
    linked=np.array([(ids.get(int(i),-1),ids.get(int(j),-1)) for i,j in edges[:,:2]],dtype=np.int64).reshape(-1,2)
    keep=np.any(linked>=0,axis=1)
    result=edges[keep].copy()
    result[:,:2]=linked[keep]
    return faces,result
