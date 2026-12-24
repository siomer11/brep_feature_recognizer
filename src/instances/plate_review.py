"""Plate-local classes are distinct from the 25-class MFInstSeg vocabulary."""
PLATE_GROUPS = {
    "hole": ("直通孔","平底盲孔","腔底盲孔","柱形沉头通孔","阶梯盲孔","长圆通孔","阶梯长圆通孔",
             "六边形通孔","圆角矩形通孔","带止口矩形通窗"),
    "slot": ("圆端盲槽","圆弧通槽","横向圆端盲槽","矩形开口盲槽","圆环槽","圆角矩形环槽","长圆环槽",
             "六边形环槽","L 形环槽","C 形环槽"),
    "pocket": ("圆角矩形盲腔","圆形浅腔","三角盲腔","六边形盲腔","腰形圆端腔","留岛背腔"),
}
PLATE_FAMILY = {k:family for family,names in PLATE_GROUPS.items() for k in names}
PLATE_NAMES = tuple(PLATE_FAMILY)+("板坯",)
PLATE_BACKGROUND = len(PLATE_NAMES)-1

VERSION = "axial-plate-v1"
PLATE_KEYS = (
    "through_bore", "flat_blind_bore", "pocket_floor_bore", "counterbore", "blind_stepped_bore",
    "obround_window", "stepped_obround_window", "hex_window", "rounded_window", "rabbeted_window",
    "blind_round_end_slot", "open_through_slot", "side_round_slot", "open_square_slot",
    "annular_groove", "rounded_rectangular_groove", "obround_groove", "hexagonal_groove",
    "l_groove", "c_groove", "rounded_pocket", "shallow_round_pocket", "triangular_pocket",
    "hexagonal_pocket", "obround_pocket", "island_pocket", "stock"
)
TAXONOMY = [dict(class_id=i, en=k, cn=name) for i,(k,name) in
            enumerate(zip(PLATE_KEYS,PLATE_NAMES,strict=True))]


def candidate_id(i):
    return f"candidate:plate:{i}"


class PlateRecognizer:
    """Propose disjoint axial patches, then learn their association and label."""

    def __init__(self, bundle):
        from .plate_network import ContourPrior, Panel
        if bundle["schema"] != VERSION:
            raise ValueError("Unknown plate checkpoint schema")
        self.link = Panel(bundle["link"])
        self.review = Panel(bundle["review"])
        self.prior = ContourPrior(bundle["prior"])
        if set(self.review.labels) != set(PLATE_FAMILY) or self.link.labels:
            raise ValueError("Wrong plate vocabulary")

    def predict(self,g, *, evidence=True):
        from .candidate_review import label
        from .plate_features import associate, propose_links, class_evidence, describe
        patches,pairs = propose_links(g)
        scores = self.link.predict([f for i,j,f in pairs])[:,0].tolist()
        threshold = self.link.threshold
        grouped = list(associate(patches,pairs,scores,threshold))
        groups = [faces for faces,ids in grouped]
        frozen = self.prior(g,groups)
        records = list(class_evidence(g,groups,frozen.tolist()))
        post = self.review.predict([row for row,_ in records])
        touching = [[] for _ in patches]
        for (i,j,geom),score in zip(pairs,scores,strict=True):
            for a,b in ((i,j),(j,i)):
                touching[a].append((b,score,geom))
        instances,candidates = [],[]
        for num,((faces,ids),row,prior,(_,measures)) in enumerate(zip(grouped,post,frozen,records,strict=True)):
            top,ordering = row.topk(3)
            name = self.review.labels[int(ordering[0])]
            category = PLATE_NAMES.index(name)
            item = dict(instance_id=num, class_id=category, class_cn=name, class_en=PLATE_KEYS[category],
                        family=PLATE_FAMILY[name], plate_label=name, face_ids=sorted(faces),
                        score=float(top[0]), class_score=float(top[0]), solid_id=0)
            instances.append(item)
            if not evidence:
                continue
            accepted = [dict(a=i,b=j,score=pr,geometry=geom)
                        for i in ids for j,pr,geom in touching[i] if j>i and pr>=threshold]
            competitors = sorted([(pr,i,j) for i in ids for j,pr,_ in touching[i] if j not in ids],reverse=True)
            untrusted = []
            if top[0] < .80:
                untrusted.append("细类分数偏低")
            if any(link["score"] < max(.9,threshold) for link in accepted):
                untrusted.append("片段连接分数偏低")
            if competitors and competitors[0][0] > .2:
                untrusted.append("存在竞争面集")
            if not (faces & g.walls):
                untrusted.append("缺少侧壁证据")
            prior_id = int(prior.argmax())
            review = dict(patches=ids, links=accepted, threshold=threshold, measures=measures,
                          competitors=[dict(a=i,b=j,score=score) for score,i,j in competitors[:3]],
                          alternatives=[dict(name=self.review.labels[int(k)],score=float(pr))
                                        for k,pr in zip(ordering,top)],
                          prior=label(prior_id),prior_score=float(prior[prior_id]),
                          review_reasons=untrusted, needs_review=bool(untrusted), calibrated=False)
            decision = "网络续接 %d 个片段并复判"%len(ids) if accepted else "网络复判独立片段"
            initial = [dict(label=label(prior_id),class_id=prior_id,taxonomy_id="mfinstseg_25",
                            face_ids=item["face_ids"],score=review["prior_score"])]
            item.update(plate_evidence=review,mask_score=min((e["score"] for e in accepted),default=None),
                        evidence=dict(mask_source="axial_patch_link_network",covered_solid_ids=[0]),
                        candidate_revision=dict(initial=initial, description=decision, independent=True,
                                                candidate_ids=[candidate_id(i) for i in ids]))
            for i in ids:
                patch = patches[i]
                match = dict(instance_id=num,class_id=category,label=name,face_ids=item["face_ids"],
                             iou=len(patch.faces)/len(faces),intersection_faces=len(patch.faces))
                support = sorted(patch.neighbors)
                _,params = describe(g,patch.faces)
                ev = dict(initial=initial,final=[match],decision=decision,independent=True,
                          support_faces=support, floor_faces=sorted(patch.floors),
                          candidate_links=[dict(target=candidate_id(j),score=score,accepted=score>=threshold,
                                                geometry=geom) for j,score,geom in touching[i]],
                          plate_review=review)
                candidates.append(dict(id=candidate_id(i),source="candidate",recognition="independent_axial_patch",
                    label=name+" · "+("底面片段" if patch.floors else "通壁片段"),category_id=category,
                    kind=item["family"],solid_id=0,face_ids=sorted(patch.faces),evidence=ev,
                    parameters={"axial_span_mm":params["axial_span_mm"]},class_score=None))
        candidates.sort(key=lambda c:int(c["id"].rsplit(":",1)[1]))
        return instances,candidates

