"""Show accepted, independently proposed masks omitted from the legacy candidate list.

A query by itself is not a candidate. Only masks reported as proposed by
the separate membership network are eligible. Never alter its predictions.
"""
from copy import deepcopy


def prepare_workbench_result(result):
    """Keep the CLI model independent of the two workbench presentations."""
    if result.get("model_variant") == "plate":
        from src.instances.plate_inspection import attach_plate_inspection
        return attach_plate_inspection(result)
    return include_profile_proposals(result)


def include_profile_proposals(result):
    if result.get("profile_route",{}).get("branch")!="general":
        return result
    graph=result["semantic_graph"]
    features=graph["features"]
    def key(node):
        return node["solid_id"],node["kind"],tuple(sorted(node["face_ids"]))
    seen={key(row) for row in features if row["source"] in ("geometry","candidate")}
    for query in tuple(features):
        if query["source"]!="query":
            continue
        ev=query["evidence"].get("profile_review")
        if not ev or not ev.get("proposed") or ev["category_id"]!=query["category_id"]:
            continue
        if query["kind"]=="hole":
            kind="hole"
        elif query["category_id"]==23:
            kind="round"
        else:
            continue
        faces=query["face_ids"]
        identity=(query["solid_id"],kind,tuple(sorted(faces)))
        if identity in seen:
            continue
        seen.add(identity)
        instance_id=int(query["id"].split(":")[-1])
        overlap=dict(instance_id=instance_id,class_id=query["category_id"],label=query["label"],
                     face_ids=list(faces),iou=1.,intersection_faces=len(faces))
        previous=query["evidence"].get("candidate_revision",{}).get("initial",[])
        if not previous and ev.get("previous_class")==query["category_id"]:
            previous=[dict(label=query["label"],face_ids=list(faces),class_id=query["category_id"],
                           score=ev["previous_score"],query_id=query["query_id"])]
        item=dict(id=f"candidate:profile:{instance_id}",source="candidate",kind=kind,taxonomy_id="mfinstseg25",
                  category_id=query["category_id"],label=query["label"],name=query["name"],
                  face_ids=list(faces),solid_id=query["solid_id"],class_score=ev["class_score"],
                  geometry_status=ev["decision"],parameters={},
                  conflicts=["profile_needs_review"] if ev["needs_review"] else [],
                  evidence=dict(source=ev["source"],origins=["profile_links"],initial=deepcopy(previous),
                                final=[overlap],decision="面关联网络提议",profile_review=deepcopy(ev),
                                independent=False,semantic_support=ev["semantic_support"],support_faces=[],
                                measurement_status="no_rule_measurement"))
        result["feature_candidates"].append(item)
        features.append(dict(deepcopy(item),surface_counts=deepcopy(query["surface_counts"])))
        edges=graph["relations"]
        edges.append(dict(id=f"relation:{len(edges)}",type="face_overlap",source=item["id"],
                          target=query["id"],target_face_ids=list(faces),verified=False,
                          evidence=dict(iou=1.,intersection_faces=len(faces),identical_face_set=True)))
    return result
