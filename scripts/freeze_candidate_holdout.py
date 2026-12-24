"""Select an untouched official test subset by identity only, before any scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.import_mfinstseg_archive import import_member, read_partitions
from src.instances.data import file_sha256, read_label_record, validate_labels

ID = re.compile(rb"20\d{6}_\d{6}_\d+")
HEX = re.compile(rb"\b[a-f0-9]{64}\b")


PREVIOUS = tuple(Path("outputs") / run / "holdout/manifest.json" for run in (
    "feature_candidates_20261223", "feature_candidates_confirm_20261223"))


def historical(root, output, *, exhaustive=False):
    ids, hashes, sources = set(), set(), []
    for path in sorted(root.rglob("*" if exhaustive else "*.json")):
        if path.resolve().is_relative_to(output.resolve()) or not path.is_file():
            continue
        if exhaustive:
            ids.update(x.decode() for x in ID.findall(path.name.encode()))
            if path.suffix.lower() not in (".json", ".jsonl", ".csv", ".txt", ".log", ".md", ".html", ".htm"):
                continue
        elif "tmp" in path.name or not any(k in path.name.lower() for k in (
                "report", "manifest", "summary", "selection", "official", "provenance", "val_parts", "cases")):
            continue
        raw = path.read_bytes()
        names = {x.decode() for x in ID.findall(raw)}
        if names or (exhaustive and HEX.search(raw)):
            sources.append(dict(path=path.as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
            ids.update(names)
            hashes.update(x.decode() for x in HEX.findall(raw))
    return ids, hashes, sources


def freeze(destination, count, *, third=False, history=()):
    from src.instances.training import read_manifest, save_json
    if count <= 0 or (third and count != 1000):
        raise ValueError("Third holdout requires 1000 parts")
    if (destination / "manifest.json").exists() or (third and destination.exists()):
        raise FileExistsError("Use the existing frozen manifest or a fresh destination")
    public = Path("data/external_benchmarks")
    archive = public/"MFInstSeg/data2.zip"
    splits, _, source = read_partitions(public/"AAGNet/AAGNet-main/MFInstseg_partition")
    frozen = read_manifest("data/MFInstSeg_frozen/manifest.json")
    ids, hashes, audit = historical(Path("outputs"), destination, exhaustive=third)
    if third:
        for path in PREVIOUS:
            rows = read_manifest(path)["splits"]["test"]
            if len(rows) != 1000:
                raise ValueError(f"Incomplete previous holdout: {path}")
            ids.update(r["part_id"] for r in rows)
            hashes.update(r["step_sha256"] for r in rows)
        for root in (*history, Path("docs")):
            if not root.is_dir():
                raise FileNotFoundError(root)
            names, digests, sources = historical(root, destination, exhaustive=True)
            ids.update(names)
            hashes.update(digests)
            audit.extend(sources)
        path = Path("data/MFInstSeg_frozen/manifest.json")
        audit.append(dict(path=path.as_posix(), sha256=file_sha256(path)))
        destination.mkdir(parents=True, exist_ok=False)
    for group in frozen["splits"].values():
        ids.update(x["part_id"] for x in group)
        hashes.update(x["step_sha256"] for x in group)
    ids.update(x["part_id"] for x in frozen["excluded"] if "part_id" in x)
    hashes.update(x["step_sha256"] for x in frozen["excluded"] if "step_sha256" in x)
    import torch
    for checkpoint in ("outputs/step_completion_20261214/step_completion.pt",
                       "outputs/cad_4090_reports/weight_search_18000/best.pt"):
        lineage = torch.load(checkpoint, map_location="cpu", weights_only=False)["provenance"]
        ids.update(lineage.get("train_part_ids", []))
        for split in ("train", "val"):
            hashes.update(lineage.get(split+"_step_hashes", []))
        audit.append(dict(path=checkpoint,sha256=file_sha256(checkpoint),
                          initialization=lineage.get("initialization",{}).get("kind")))
    candidates = set(splits["test"]) - ids - set(splits["train"]) - set(splits["val"])
    print("available after exclusions", len(candidates), flush=True)
    records, excluded = [], []
    def rank(name):
        return hashlib.sha256(("candidate-independent-v1:"+name).encode()).digest()
    with zipfile.ZipFile(archive) as z:
        for name in sorted(candidates, key=rank):
            if len(records) == count:
                break
            step, label = f"steps/{name}.step", f"labels/{name}.json"
            digest = hashlib.sha256(z.read(step)).hexdigest()
            if digest in hashes:
                excluded.append(name)
                continue
            import_member(z,z.getinfo(step),destination/step,expected_sha256=digest)
            import_member(z,z.getinfo(label),destination/label)
            if third:
                records.append(dict(part_id=name, step_path=step, label_path=label, step_sha256=digest,
                                    label_sha256=file_sha256(destination/label)))
                hashes.add(digest)
                continue
            checked = validate_labels(read_label_record(destination/label,name))
            items = checked["instances"]
            hashes.add(digest)
            records.append(dict(part_id=name, step_path=step,label_path=label, step_sha256=digest,
                                label_sha256=file_sha256(destination/label), num_faces=len(checked["semantic"]),
                                num_instances=len(items),class_ids=sorted({x["class_id"] for x in items})))
    if len(records)!=count:
        raise ValueError("Insufficient independent samples")
    save_json(destination/"manifest.json",dict(source="official_MFInstSeg", path_base=".",
              selection="candidate-independent-v1", batch=3 if third else None, archive_sha256=file_sha256(archive),
              split_source=source, history=audit, excluded_duplicates=excluded, available=len(candidates),
              scope="Official ID and byte-level audit against local records. No family IDs. "
                    "Verify STEP face order in load_instance_sample before inference.",
              splits=dict(train=[],val=[],test=records)))
    digest = file_sha256(destination / "manifest.json")
    (destination / "manifest.sha256").write_text(digest + "\n", encoding="ascii")
    print("frozen", len(records), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--third", action="store_true")
    parser.add_argument("--history", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.history and not args.third:
        parser.error("--history requires --third")
    freeze(args.destination, args.count, third=args.third, history=args.history)
