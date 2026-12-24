"""Prepare anonymized industrial prototypes and audit pre-arbitration desktop drafts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED


# Fixed purposive strata from catalog descriptions. Prefix lengths define the pilot.
STRATA = {
    "hole": (6, "HYD-01 AUT-03 MED-03 AER-12 ENE-08 MAR-04 HYD-04 HYD-05 HYD-06 AUT-04 MED-04 MED-05 ENE-06 ENE-10 MAR-06"),
    "slot_pocket": (4, "MOL-01 MOL-13 AUT-13 MED-10 MOL-02 MOL-03 MOL-08 MOL-12 HYD-03 MAR-10"),
    "step_chamfer": (3, "HYD-02 ENE-09 MAR-03 ENE-04 PRE-08 PRE-09 HYD-11 HYD-12"),
    "complex": (1, "TW-01 AER-01 MAR-01 ENE-03 AUT-08"),
    "stress": (1, "ENE-07 TW-03"),
}


def roster():
    rows = []
    for group, (n, names) in STRATA.items():
        for index, name in enumerate(names.split()):
            rows.append((index >= n, name, group))
    return sorted(rows, key=lambda r: (r[0], hashlib.sha256(("blind-v1:" + r[1]).encode()).digest()))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare(data, output):
    catalog = {}
    for folder in ("industrial-single-100-v1", "industrial-thinwall-prototypes-10-v1"):
        root = data / folder
        for item in read(root / "manifest.json")["parts"]:
            if item["id"] in catalog:
                raise ValueError("Duplicate catalog ID")
            catalog[item["id"]] = (root / item["step"], item)
    rows = []
    for i, (later, name, group) in enumerate(roster(), 1):
        path, item = catalog[name]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"] or item["solid_count"] != 1:
            raise ValueError(name)
        rows.append(dict(code=f"B{i:02}", pilot=not later, stratum=group, part_id=name,
                         sha256=digest, num_faces=item["face_count"]))
    if len(set(r["sha256"] for r in rows)) != 40:
        raise ValueError("Expected 40 distinct STEP files")
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "roster.json"
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("roster SHA-256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    for batch, subset in (("pilot", rows[:15]), ("extension", rows[15:])):
        with ZipFile(output / (batch + ".zip"), "x", ZIP_DEFLATED) as package:
            for row in subset:
                package.write(catalog[row["part_id"]][0], row["code"] + ".step")
            package.writestr("time.csv", "code,seconds\n" + "".join(r["code"] + ",\n" for r in subset))


def draft(folder, row):
    doc = read(folder / (row["code"] + ".draft.json"))
    labels = doc["semantic_labels"]
    if (doc["part_sha256"] != row["sha256"] or doc["source"] != "desktop_manual_v1"
            or doc["review_confirmed"] is not False or doc["ignored_face_ids"]
            or len(labels) != row["num_faces"] or any(type(c) != int or not 0 <= c <= 24 for c in labels)):
        raise ValueError(f"{row['code']}: incomplete or incompatible draft")
    masks = []
    assigned = set()
    for item in doc["instances"]:
        faces = item["face_ids"]
        category = item["class_id"]
        if (type(category) != int or not 0 <= category < 24 or not faces
                or len(set(faces)) != len(faces) or assigned.intersection(faces)
                or any(type(i) != int or not 0 <= i < len(labels) or labels[i] != category for i in faces)):
            raise ValueError("Invalid draft assignment")
        assigned.update(faces)
        masks.append((category, sorted(faces)))
    if assigned != {i for i, label in enumerate(labels) if label != 24}:
        raise ValueError("Incomplete instances")
    return labels, sorted(masks)


def agreement(rows, left, right):
    if left.samefile(right):
        raise ValueError("Separate annotator directories required")
    times = []
    for folder in (left, right):
        with (folder / "time.csv").open(encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        seconds = {item["code"]: float(item["seconds"]) for item in records}
        if (len(records) != len(rows) or set(seconds) != {r["code"] for r in rows}
                or any(not math.isfinite(v) or v <= 0 for v in seconds.values())):
            raise ValueError("Invalid timing records")
        times.append(median(seconds.values()))
    counts = Counter()
    conflicts = {}
    for row in rows:
        a, ma = draft(left, row)
        b, mb = draft(right, row)
        counts.update(zip(a, b))
        if ma != mb:
            conflicts[row["code"]] = dict(left=ma, right=mb)
    n = counts.total()
    observed = sum(counts[i, i] for i in range(25)) / n
    ca, cb = Counter(), Counter()
    for (i, j), value in counts.items():
        ca[i] += value
        cb[j] += value
    expected = sum(ca[i] * cb[i] for i in ca) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return dict(parts=len(rows), median_seconds=times, kappa=kappa, conflicts=conflicts,
                kappa_gate=len(rows) == 40 and kappa is not None and kappa >= .85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.compare:
        manifest = args.output / "roster.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != args.sha256:
            parser.error("Supply the registered roster SHA-256")
        rows = read(manifest)
        print(json.dumps(agreement(rows[:15] if args.pilot else rows, *args.compare), indent=2))
    else:
        prepare(args.data, args.output)
