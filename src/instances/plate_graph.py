"""Solid-local 2.5D face graph for dominant-axis machined plates.

No drawing, machining sequence, world coordinate or training labels are required.
Projected heights are along the material normal inferred from the solid.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


class PlateGeometryError(ValueError):
    """The input cannot be represented by this planar / axial model."""


def components(items, links):
    adjacency = defaultdict(set)
    for a,b in links:
        adjacency[a].add(b)
        adjacency[b].add(a)
    todo=set(items)
    while todo:
        stack=[min(todo)]
        part=set()
        while stack:
            i=stack.pop()
            if i in todo:
                todo.remove(i)
                part.add(i)
                stack.extend(adjacency[i])
        yield frozenset(part)


@dataclass
class PlateGraph:
    raw: object
    axis: np.ndarray
    z: np.ndarray
    low: np.ndarray
    high: np.ndarray
    height: float
    tolerance: float
    horizontal: frozenset
    walls: frozenset
    floors: frozenset
    stock: frozenset
    circles: frozenset
    neighbors: list

    @classmethod
    def from_solid(cls, raw):
        if not raw.num_faces or len(raw.face_adj_list)!=raw.num_faces:
            raise PlateGeometryError("Missing canonical solid faces")
        n=raw.face_normals
        xyz=raw.face_centroids
        surfaces=raw.face_analytical_info
        planar=np.array([s["type_id"]==0 for s in surfaces])
        circles=np.array([s["type_id"]==1 for s in surfaces])
        if not planar.any() or not (planar | circles).all():
            raise PlateGeometryError("Requires planes and axial cylinders only")
        # Prefer cylinder axes over any single broad wall. The two opposite
        # material normals are interchangeable and never define a CAD label.
        areas=raw.face_areas
        if circles.any():
            axis=surfaces[int(np.argmax(areas*circles))]["axis_dir"].copy()
        else:
            axis=n[int(np.argmax(areas*planar))].copy()
        axis=axis / np.linalg.norm(axis)
        axial=np.abs(n @ axis)
        if np.any(planar & (axial>1e-5) & (axial<1-1e-8)) or any(
                abs(s["axis_dir"]@axis)<1-1e-8 for s in surfaces if s["type_id"]==1):
            raise PlateGeometryError("Multiple machining axes or inclined faces")
        ids=set(range(raw.num_faces))
        horizontal=frozenset(np.flatnonzero(planar & (axial>1-1e-8)).tolist())
        if len(horizontal)<2:
            raise PlateGeometryError("No slab planes")
        z=(xyz-xyz[0])@axis
        lo,hi=min(z[i] for i in horizontal),max(z[i] for i in horizontal)
        z=z-lo
        height=hi-lo
        tol=max(1e-6,float(raw.characteristic_scale)*1e-8)
        if not np.isfinite(height) or height<=tol:
            raise PlateGeometryError("Degenerate stock thickness")
        floors=frozenset(f for f in horizontal if tol<z[f]<height-tol)
        stock=set(horizontal-floors)
        walls=ids-horizontal
        low,high=z.copy(),z.copy()
        neighbors=[set(j for j,_ in entry if i!=j) for i,entry in enumerate(raw.face_adj_list)]
        for i in walls:
            levels=[z[j] for j in neighbors[i] if j in horizontal]
            if len(levels)<2 or max(levels)-min(levels)<tol:
                raise PlateGeometryError("A wall does not have two identifiable axial limits")
            low[i],high[i]=min(levels),max(levels)
            # Blank sides support all face centroids and all boundary midpoints.
            if planar[i] and low[i]<tol and high[i]>height-tol:
                if ((xyz-xyz[i]) @ n[i]).max()<=tol:
                    if all((e["mid_xyz"]-xyz[i]) @ n[i]<=tol for e in raw.edge_info_list):
                        stock.add(i)
        # A quarter-round between two different supporting planes is outside.
        # STEP exporters may reverse the UV parameterization, so a cylinder's
        # REVERSED flag alone cannot distinguish a fillet from a cut.
        sides=stock-horizontal
        for i in np.flatnonzero(circles).tolist():
            adjacent=neighbors[i] & sides
            if (low[i]<tol and high[i]>height-tol and
                any(abs(n[j] @ n[k])<1-1e-8 for j in adjacent for k in adjacent) and
                (xyz[i]-surfaces[i]["axis_loc"]) @ n[i]>tol):
                stock.add(i)
        return cls(raw,axis,z,low,high,float(height),tol,horizontal,frozenset(walls-stock),
                   floors,frozenset(stock),frozenset(np.flatnonzero(circles).tolist()),neighbors)

    def fragments(self):
        """One patch per floor and connected axial boundary, prior to cross-cut proposals."""
        # The wall belongs to the deeper cut, even where an intersecting
        # shallower floor also touches its side.
        attached=defaultdict(set)
        for f in self.floors:
            end=self.low if self.raw.face_normals[f] @ self.axis>0 else self.high
            for w in self.neighbors[f] & self.walls:
                if abs(end[w]-self.z[f])<self.tolerance:
                    attached[w].add(f)
        groups=[frozenset({f}|{w for w in self.neighbors[f] if attached.get(w)=={f}})
                for f in sorted(self.floors)]
        free=self.walls-set().union(*groups)
        links=[]
        for w in free:
            for j,e in self.raw.face_adj_list[w]:
                if j not in free or j<=w:
                    continue
                edge=self.raw.edge_info_list[e]
                if (edge["convexity_id"] in (0,2) and
                    abs(self.low[w]-self.low[j])<self.tolerance and
                    abs(self.high[w]-self.high[j])<self.tolerance):
                    links.append((w,j))
        groups.extend(components(free,links))
        return sorted(groups,key=min)
