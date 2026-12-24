"""Neural re-evaluation of local candidate partitions; no CAD history is needed."""
from dataclasses import dataclass

import numpy as np

from .profile_features import profile_features
from .profile_links import LINK_VERSION, link_features
from .profile_network import link_posterior
from .profile_partition import change_support, connected_masks, differences
from .profile_review import decisions, posterior


@dataclass
class ProfileEvidence:
    original: dict
    proposed: list
    masks: list
    shape: np.ndarray
    semantic: np.ndarray
    moves: list
    validity: np.ndarray


def _mask(item):
    return tuple(sorted(item["face_ids"]))


def _validate(items, size, capacity):
    faces = [f for item in items for f in item["face_ids"]]
    if (len(faces) != len(set(faces)) or any(not item["face_ids"] for item in items)
            or any(i < 0 or i >= size for i in faces)):
        raise ValueError("Invalid or overlapping profile masks")
    queries = [item["query_id"] for item in items]
    if len(queries) != len(set(queries)) or any(q < 0 or q >= capacity for q in queries):
        raise ValueError("Duplicate or invalid query after profile review")


def prepare(items, faces, edges, heads, link_heads, *, cached=None):
    """Align the two independent learned views on the union of proposed masks."""
    initial = {_mask(p):p for p in items}
    semantic, links = (link_posterior(link_heads, link_features(faces,edges))
                       if cached is None else cached)
    proposed = connected_masks(semantic, links)
    masks = sorted(set(proposed) | initial.keys())
    if not masks:
        return None
    ids = np.zeros((len(masks), len(faces)), dtype=bool)
    for k,m in enumerate(masks):
        ids[k,list(m)] = True
    conditional = posterior(heads, profile_features(faces, edges, ids))
    votes = ids.astype(np.float64) @ semantic / ids.sum(1,keepdims=True)
    validity = 1. - votes[:,24]
    category = votes[:,:24] / votes[:,:24].sum(1,keepdims=True).clip(min=1.e-12)
    changes = [(a,b,change_support(a,b,semantic,links)) for a,b in differences(initial, proposed)]
    return ProfileEvidence(initial, proposed, masks, conditional, category, changes, validity)


def _classify(evidence, features, cfg):
    """Use the original candidate as a tie breaker on its own mask only."""
    old = evidence.original
    lookup = {m:i for i,m in enumerate(evidence.masks)}
    shape, semantic = evidence.shape,evidence.semantic
    amount = cfg["contour_weight"]
    combined = amount*shape + (1.-amount)*semantic
    choice = combined.argmax(1)
    fallback = np.zeros(len(choice), dtype=bool)
    if old:
        keys = list(old)
        indices = np.array([lookup[m] for m in keys])
        prior = np.array([old[m]["class_id"] for m in keys])
        scores = np.array([features[m]["scores"] for m in keys])
        original = np.array([features[m]["semantic"] for m in keys])
        reviewed = decisions(prior, shape[indices], scores, original, cfg["conditional"])
        # If both new views are indecisive or disagree about a partition,
        # consult only evidence available for the original candidate.
        uncertain = combined[indices].max(1) < cfg["confidence"]
        diverge = ~np.isin(indices, [lookup[m] for m in evidence.proposed])
        fallback[indices] = uncertain | diverge
        choice[indices] = np.where(fallback[indices], reviewed, choice[indices])
    return lookup,combined,choice,fallback


def _action(before,after):
    if not before:
        return "recover"
    if len(before)>len(after):
        return "merge"
    if len(after)>len(before):
        return "split"
    return "redistribute"


def _limit(support):
    return min(info["mean"] for info in support.values())


def _eligible(support, after, confidence, cfg):
    if not after:
        # Never erase a prediction simply to improve the class confusion count.
        return False
    return (_limit(support) >= cfg["relation"] and
            support["release"]["minimum"] >= cfg["stock"] and
            min(confidence[m] for m in after) >= cfg["new_class"])


def _prior(items):
    return [dict(query_id=item["query_id"],class_id=item["class_id"],
                 class_score=item["class_score"],face_ids=list(item["face_ids"]),
                 previous_action=item.get("candidate_revision",{}).get("action"))
            for item in items]


def resolve(evidence, rows, capacity, cfg, *, details=True):
    """Accept all replacements for a conflicting region together, or none.

    Query IDs name output slots. A reused slot is never evidence for a new
    hole subtype. The caller must pass revisions to candidate_review.reconcile.
    """
    if evidence is None:
        return [],{}
    features = {_mask(row):row for row in rows}
    previous = evidence.original
    lookup, mixture, winner, fallback = _classify(evidence, features, cfg)
    confidence = {m:float(mixture[i,winner[i]]) for m,i in lookup.items()}
    # Keep a conditional decision's score separate from the distribution
    # that triggered the fallback. Neither is calibrated as an accuracy.
    methods = {m:"fused" for m in lookup}
    for mask,original in previous.items():
        k = lookup[mask]
        if fallback[k]:
            if winner[k] == original["class_id"]:
                methods[mask] = "retained"
                confidence[mask] = original["class_score"]
            else:
                methods[mask] = "conditional"
                confidence[mask] = float(evidence.shape[k,winner[k]])
    active = dict(previous)
    audit = {}
    occupied = {item["query_id"] for item in previous.values()}
    proposed = set(evidence.proposed)

    def report(mask, status, support=None):
        k = lookup[mask]
        pred = int(winner[k])
        obs = dict(source=LINK_VERSION,decision=status,category_id=pred,
                   classification_source=methods[mask],fused_support=float(mixture[k,pred]),
                   class_score=confidence[mask],semantic_support=float(evidence.semantic[k,pred]),
                   contour_support=float(evidence.shape[k,pred]),same_partition=mask in previous and mask in proposed,
                   proposed=mask in proposed)
        if support is not None:
            obs["membership"] = support
            obs["membership_status"] = audit.get(mask,{}).get("membership_status",status)
        if details:
            p = mixture[k]
            rank = np.argsort(-p,kind="stable")[:3]
            obs.update(alternatives=[dict(class_id=int(c),score=float(p[c])) for c in rank],
                       contour_class=int(evidence.shape[k].argmax()),
                       semantic_class=int(evidence.semantic[k].argmax()))
            flags = []
            if obs.get("membership_status") in ("conflict","no_query_capacity"):
                flags.append(obs["membership_status"])
            if support and _limit(support)<.9:
                flags.append("weak_membership")
            if status=="uncertain" or float(p[rank[0]])<cfg["confidence"]:
                flags.append("low_support")
            if float(p[rank[0]]-p[rank[1]])<.2:
                flags.append("close_votes")
            if int(rank[0]) != pred or obs["contour_class"] != obs["semantic_class"]:
                flags.append("disagreement")
            obs.update(needs_review=bool(flags), review_reasons=flags)
            if mask in previous:
                obs["previous_class"] = previous[mask]["class_id"]
                obs["previous_score"] = previous[mask]["class_score"]
        audit[mask] = obs
        return obs

    def replacement(mask,qid,action,prior,observed,support=None):
        slot = lookup[mask]
        label = int(winner[slot])
        conf = confidence[mask]
        old = previous.get(mask)
        if old is not None:
            valid = old["mask_score"]
        else:
            valid = min(_limit(support),float(evidence.validity[slot]))
        existing = features.get(mask,{})
        origins = sorted(set(existing.get("origins",[])) |
                         ({"profile_links"} if mask in proposed else set()))
        rev = dict(source=LINK_VERSION,action=action,initial=_prior(prior),confidence=conf,origins=origins,
                   independent=existing.get("independent",False),conditional=old is not None,
                   changed_membership=old is None,semantic_support=observed["semantic_support"])
        return dict(query_id=qid,class_id=label,face_ids=list(mask),class_score=conf,mask_score=valid,
                    score=conf*valid,candidate_revision=rev,profile_review=observed)

    # Regions which release slots run first. A blocked region cannot leave
    # dangling pieces or consume a slot assigned to a different region.
    changes = sorted(evidence.moves,key=lambda v:(len(v[1])-len(v[0]),-_limit(v[2])))
    for before,after,support in changes:
        action = _action(before,after)
        sources = [previous[m] for m in before]
        slots = sorted(obj["query_id"] for obj in sources)
        available = slots + sorted(set(range(capacity)) - occupied)
        failure = None
        if not _eligible(support,after,confidence,cfg):
            failure = "conflict"
        elif len(available)<len(after):
            failure = "no_query_capacity"
        if failure:
            for mask in before+after:
                report(mask,failure,support)
            continue
        for mask in before:
            del active[mask]
            report(mask,"superseded",support)
        occupied.difference_update(slots)
        for mask,qid in zip(after,available):
            obs = report(mask,action,support)
            active[mask] = replacement(mask,qid,action,sources,obs,support)
            occupied.add(qid)

    for mask,original in previous.items():
        if mask not in active:
            continue
        k = lookup[mask]
        if original["class_id"] != int(winner[k]):
            obs = report(mask,"reclassify",audit.get(mask,{}).get("membership"))
            active[mask] = replacement(mask,original["query_id"],"reclassify",[original],obs)
        else:
            if mask not in audit:
                report(mask,"uncertain" if fallback[k] else "confirmed")
            active[mask] = dict(original,profile_review=audit[mask],
                                class_score=confidence[mask],score=confidence[mask]*original["mask_score"])
    ordered = sorted(active.values(),key=lambda item:item["query_id"])
    return [dict(item,instance_id=i) for i,item in enumerate(ordered)],audit


def refine(items, rows, faces, edges, model, capacity, *, cached=None):
    """The same final step in live inference, validation and the locked test."""
    _validate(items, len(faces), capacity)
    evidence = prepare(items, faces, edges, model.profile_heads, model.link_heads, cached=cached)
    result, audit = resolve(evidence, rows, capacity, model.config["profile_refiner"]["thresholds"])
    _validate(result, len(faces), capacity)
    return result, audit
