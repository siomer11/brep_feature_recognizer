"""Neural association and classification for dominant-axis machined plates."""
import torch
from torch import nn


class ReviewHead(nn.Module):
    """Small normalized MLP for either symmetric link or instance evidence."""

    def __init__(self, features, outputs):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.layers = nn.Sequential(
            nn.Linear(features, 64), nn.GELU(), nn.Dropout(.10),
            nn.Linear(64, 48), nn.GELU(), nn.Linear(48, outputs),
        )

    def forward(self, x):
        return self.layers(((x-self.center)/self.scale).clamp(-5,5))


class Panel(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.fields = tuple(bundle["fields"])
        self.labels = tuple(bundle["labels"])
        self.heads = nn.ModuleList()
        for state in bundle["states"]:
            head = ReviewHead(len(self.fields), len(self.labels) or 1)
            head.load_state_dict(state, strict=True)
            self.heads.append(head)
        self.threshold = float(bundle["threshold"])
        self.eval()

    def forward(self, x):
        predictions = torch.stack([head(x) for head in self.heads])
        return (predictions.softmax(dim=-1) if self.labels else predictions.sigmoid()).mean(0)

    @torch.no_grad()
    def predict(self, records):
        if not records:
            return torch.empty((0,len(self.labels) or 1))
        x = torch.tensor([[r[name] for name in self.fields] for r in records],dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite plate evidence")
        return self(x)


def prior_inputs(g):
    """Vectorize the subset of the physical AAG read by the frozen contour heads.

    All rotational faces in scope have parallel axes. Only cylinder pairs use
    alignment and coaxial channels in the frozen encoder. Preserve double
    precision for the support planes and physical-edge order from the parser.
    """
    import numpy as np
    from scipy.spatial.distance import cdist
    from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
    from .step_geometry import plane_data
    raw = g.raw
    xyz, n = raw.face_centroids, raw.face_normals
    scale = max(raw.characteristic_scale, 1.e-6)
    count = raw.num_faces
    pairs = np.zeros((count,count,6), dtype=np.float32)
    pairs[:,:,0] = np.tanh(cdist(xyz,xyz)/scale)
    pairs[:,:,1] = n @ n.T
    if g.circles:
        ids = sorted(g.circles)
        info = [raw.face_analytical_info[i] for i in ids]
        r = np.maximum(1e-4,[v["radius"] for v in info])
        centers = np.array([v["axis_loc"] for v in info])
        centers -= centers[0].copy()
        centers -= (centers @ g.axis)[:,None]*g.axis
        aligned = cdist(centers,centers)/scale <= CoaxialEnhancedAAGBuilder().dist_tol_ratio
        np.fill_diagonal(aligned,False)
        x,y = np.ix_(ids,ids)
        pairs[x,y,2] = 1.
        pairs[x,y,4] = np.minimum(r[:,None],r)/np.maximum(r[:,None],r)
        pairs[x,y,5] = aligned
    edges = {}
    for i,adj in enumerate(raw.face_adj_list):
        for j,k in adj:
            if j != i:
                edges.setdefault((i,j),raw.edge_info_list[k])
    attr = np.zeros((len(edges),16),dtype=np.float32)
    for k,e in enumerate(edges.values()):
        attr[k,0] = 1.
        attr[k,2+int(e["convexity_id"])] = 1.
        attr[k,11] = np.tanh(e["length"]/scale)
    prep = dict(geo=torch.as_tensor(raw.geo_features,dtype=torch.float32),step_planes=plane_data(raw))
    graph = dict(pair_geo_matrix=torch.from_numpy(pairs), edge_attr=torch.from_numpy(attr),
                 edge_index=torch.tensor(list(edges),dtype=torch.long).reshape(-1,2).T)
    return prep,graph


class ContourPrior(nn.Module):
    def __init__(self, state):
        super().__init__()
        from .candidate_contour import OutlineHead
        self.heads = nn.ModuleList(OutlineHead(len(v),use_envelope=True)
                                   for k,v in state.items() if k.endswith(".center"))
        self.heads.load_state_dict(state,strict=True)
        self.eval()

    @torch.no_grad()
    def forward(self, g, groups, prepared=None):
        from .candidate_contour import outline
        if not groups:
            return torch.empty((0,24))
        prep, graph = prepared if prepared is not None else prior_inputs(g)
        masks = torch.zeros((len(groups),g.raw.num_faces),dtype=torch.bool)
        for k,faces in enumerate(groups):
            masks[k,list(faces)] = True
        x = outline(prep,graph,masks,use_envelope=True)
        return torch.stack([head(x).softmax(-1) for head in self.heads]).mean(0)

