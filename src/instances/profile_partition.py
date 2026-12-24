"""Form and compare disjoint neural instance proposals within one solid."""
from __future__ import annotations

import numpy as np


def connected_masks(semantics, links):
    """Average-link partition with a veto against a clearly distinct pair."""
    foreground = np.flatnonzero(semantics.argmax(1) != 24)
    if not len(foreground):
        return []
    owner = {int(i):int(i) for i in foreground}
    clusters = {i:[i] for i in owner}
    a,b = np.triu_indices(len(foreground),1)
    left,right = foreground[a],foreground[b]
    possible = links[left,right] >= .5
    i,j = left[possible],right[possible]
    order = np.argsort(-links[i,j],kind="stable")
    for pos in order:
        x,y = owner[i[pos]],owner[j[pos]]
        if x == y:
            continue
        if len(clusters[x])+len(clusters[y]) > 2:
            evidence = links[np.ix_(clusters[x],clusters[y])]
            if evidence.min() < .05 or evidence.mean() < .5:
                continue
        for face in clusters.pop(y):
            clusters[x].append(face)
            owner[face] = x
    return sorted(tuple(sorted(v)) for v in clusters.values())


def differences(before, after):
    """Yield disjoint changes. Never act on half of a split or a merge."""
    old = set(before)
    new = set(after)
    changed = old ^ new
    through = {}
    for mask in changed:
        for i in mask:
            through.setdefault(i,[]).append(mask)
    for first in sorted(changed):
        if first not in changed:
            continue
        todo = [first]
        found = set()
        while todo:
            mask = todo.pop()
            if mask not in changed:
                continue
            changed.remove(mask)
            found.add(mask)
            for i in mask:
                todo.extend(through[i])
        yield sorted(old & found),sorted(new & found)


def change_support(old, new, semantic, links):
    """Collect evidence only for ownership decisions that actually change."""
    a = {i:k for k,mask in enumerate(old) for i in mask}
    b = {i:k for k,mask in enumerate(new) for i in mask}
    ids = sorted(a.keys() | b.keys())
    joins, cuts = [], []
    for pos,i in enumerate(ids):
        for j in ids[:pos]:
            was = i in a and a[i] == a.get(j)
            now = i in b and b[i] == b.get(j)
            if was != now:
                (joins if now else cuts).append(float(links[i,j] if now else 1-links[i,j]))
    gained = [float(1-semantic[i,24]) for i in b.keys()-a.keys()]
    lost = [float(semantic[i,24]) for i in a.keys()-b.keys()]
    def stats(x):
        return dict(count=len(x),minimum=min(x,default=1.),mean=sum(x)/len(x) if x else 1.)
    return dict(join=stats(joins),cut=stats(cuts),add=stats(gained),release=stats(lost))
