"""Translate local candidate decisions to immutable STEP face references."""
import math

from src.dataset.public_benchmarks import MFCADPP_25_CLASSES, MFCADPP_CN_NAMES
from src.holes.crosswalk import HOLE_PARENT_IDS, HOLE_UNCONFIRMED_ID
from .feature_candidates import TARGETS, FAMILY, VERSION

ACTIONS = {"confirmed":"与初判一致", "uncertain":"证据不足，保留初判", "rejected":"未通过网络复核",
           "conflict":"多个候选争用同一面，待复核", "protected_or_incomplete":"原实例仍有支持或剩余面归属不明",
           "no_query_capacity":"没有空闲实例位置", "recover":"补回遗漏实例", "split":"拆分实例",
           "merge":"合并片段", "redistribute":"调整面归属", "reclassify":"重新分类",
           "superseded":"已由面关联网络重新分配"}


def label(index):
    name = MFCADPP_25_CLASSES[index]
    return MFCADPP_CN_NAMES.get(name,name)


def globalize(instance, ids, offset):
    revision = instance.get("candidate_revision")
    if revision:
        instance["candidate_revision"] = dict(revision,initial=[
            {**source,"query_id":source["query_id"]+offset,
             "face_ids":[ids[i] for i in source["face_ids"]]} for source in revision["initial"]])


def measurements(parsed, faces, family):
    """Report only directly supported dimensions, never invert normalized edge values."""
    planar = [f for f in faces if parsed.face_analytical_info[f]["type_id"] == 0]
    normals, centers = parsed.face_normals, parsed.face_centroids
    supports = sorted({j for i in faces for j,_ in parsed.face_adj_list[i]}-set(faces))
    gaps, heights, radii, angles = set(),set(),set(),set()
    for f in faces:
        info = parsed.face_analytical_info[f]
        if info["type_id"] == 1 and info.get("radius",0)>0:
            radii.add(round(float(info["radius"]),6))
    for f in planar:
        for j in planar + supports:
            if parsed.face_analytical_info[j]["type_id"]!=0 or f==j:
                continue
            cosine = float(normals[f] @ normals[j])
            gap = round(abs(float(normals[f] @ (centers[f]-centers[j]))),6)
            if j in planar and cosine<-.99999 and gap>0:
                gaps.add(gap)
            if j in supports and cosine>.99999 and gap>0:
                heights.add(gap)
            if family=="chamfer" and j in supports and .001<cosine<.99999:
                angles.add(round(math.degrees(math.acos(cosine)),4))
    parameters = {}
    if len(gaps)==1:
        parameters["wall_spacing_mm"]=next(iter(gaps))
    if len(heights)==1:
        parameters["support_offset_mm"]=next(iter(heights))
    if len(radii)==1:
        parameters["wall_radius_mm"]=next(iter(radii))
    if len(angles)==1:
        parameters["support_angle_deg"]=next(iter(angles))
    return supports, parameters


def observation_rows(parsed, local, solid, ids, offset):
    if "candidate_review" not in local:
        return []
    initial, status = local["candidate_review"]
    rows = []
    original_masks = {frozenset(obj["face_ids"]) for obj in initial}
    records = list(local["candidate_rows"])
    profiles = {frozenset(k):v for k,v in local.get("profile_audit",{}).items()}
    if profiles:
        existing = {frozenset(row["face_ids"]) for row in records}
        for key in sorted(profiles.keys()-existing,key=lambda m: sorted(m)):
            records.append(dict(face_ids=sorted(key),origins=["profile_links"],independent=False,
                                hypotheses=[],scores=None))
    for row in records:
        key = frozenset(row["face_ids"])
        action = status.get(key,"uncertain")
        profile = profiles.get(key)
        if not profile and not row["independent"] and action not in ("reclassify","split","merge","redistribute"):
            continue
        scores = row["scores"]
        conditional = key in original_masks and "outline" in row
        if profile:
            action = profile["decision"]
            best,probability = profile["category_id"],profile["class_score"]
            if best not in TARGETS and action in ("confirmed","uncertain") and not profile.get("needs_review"):
                continue
        else:
            distribution = row["outline"] if conditional else scores
            best = max(range(24),key=distribution.__getitem__)
            probability = distribution[best]
            if best not in TARGETS and action not in ("reclassify","split","merge","redistribute"):
                continue
            if scores[24]>.99 and action in ("rejected","uncertain") and not conditional:
                continue
        faces = [ids[i] for i in row["face_ids"]]
        family = FAMILY.get(best,"hole" if best in HOLE_PARENT_IDS else "round")
        support,params=measurements(parsed,faces,family)
        prior = [dict(query_id=i["query_id"]+offset, class_id=i["class_id"],label=label(i["class_id"]),
                      face_ids=[ids[f] for f in i["face_ids"]], score=i["class_score"])
                 for i in initial if key.intersection(i["face_ids"])]
        rows.append(dict(source="candidate", kind=family,taxonomy_id="mfinstseg25",
                         category_id=best,label=label(best),name=MFCADPP_25_CLASSES[best],
                         solid_id=solid,face_ids=faces,parameters=params,class_score=probability,
                         geometry_status=action,conflicts=[] if action in ("confirmed","recover","split",
                         "merge","redistribute","reclassify") else [action],
                         evidence=dict(source=VERSION, origins=row["origins"], initial=prior,
                            independent=row["independent"], conditional=conditional,
                            semantic_support=row["semantic"][best] if "semantic" in row else None,
                            hypotheses=row["hypotheses"], support_faces=support,
                            reject_score=scores[24] if scores is not None else None,
                            decision=ACTIONS[action], measurement_scope="candidate_faces",
                            measurement_status="measured" if params else "no_unique_dimension")))
        if profile:
            ev=rows[-1]["evidence"]
            ev.update(source=profile["source"],profile_review=profile,
                      previous_decision=status.get(key), semantic_support=profile["semantic_support"])
            if profile.get("needs_review") and not rows[-1]["conflicts"]:
                rows[-1]["conflicts"].append(profile.get("membership_status")
                    if profile.get("membership_status") in ("conflict","no_query_capacity")
                    else "uncertain")
            if profile["proposed"]:
                ev["origins"]=sorted(set(ev["origins"])|{"profile_links"})
    return rows


def reconcile(instances, observations):
    """Never re-use an old query's subtype on a newly assigned or relabelled hole."""
    for instance in instances:
        revision = instance.get("candidate_revision")
        if not revision:
            continue
        revision.update(description=ACTIONS[revision["action"]])
        for source in revision["initial"]:
            source["label"]=label(source["class_id"])
        instance["evidence"]["mask_source"] = revision.get("source",VERSION)
        hole=instance.get("hole")
        if not hole:
            continue
        if instance["class_id"] not in HOLE_PARENT_IDS:
            del instance["hole"]
            continue
        hole["subtype"] = dict(subtype_id=HOLE_UNCONFIRMED_ID, status="recheck_after_revision",
                              label="孔型待复核",score=None)
        hole.pop("machining_suggestion",None)
        # These conflicts came only from the old query's subtype logits.
        hole["conflicts"] = [s for s in hole["conflicts"] if s not in {
            "taxonomy_scope", "neural_rule_subtype_difference", "internal_thread_geometry_missing",
            "internal_thread_geometry_unconfirmed", "recheck_after_revision"}]
        hole["conflicts"].append("recheck_after_revision")
        if hole.get("geometry_status")!="same_faces" or "rule_parent_taxonomy_conflict" in hole["conflicts"]:
            hole.pop("geometry",None)
            hole["geometry_status"]="unresolved_rule_overlap"
    for idx, row in enumerate(observations):
        row["id"]=f"candidate:{idx}"
        faces=set(row["face_ids"])
        final=[]
        for i in instances:
            shared=faces.intersection(i["face_ids"])
            if shared:
                final.append(dict(instance_id=i["instance_id"], class_id=i["class_id"],label=i["class_cn"],
                                  face_ids=i["face_ids"],intersection_faces=len(shared),
                                  iou=len(shared)/len(faces.union(i["face_ids"]))))
        row["evidence"]["final"]=final
