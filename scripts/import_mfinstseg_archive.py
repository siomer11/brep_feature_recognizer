"""Safely import only split-listed STEP/JSON pairs from an official MFInstSeg ZIP.

Large graph/feature arrays are deliberately left compressed. Existing files are
never overwritten; matching size/CRC files are verified and reused. Missing,
ambiguous, corrupt and conflicting files are recorded in the import manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def digest_stream(stream):
    digest, crc, size = hashlib.sha256(), 0, 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        crc = zlib.crc32(block, crc)
        size += len(block)
    return {"sha256": digest.hexdigest(), "crc32": crc & 0xffffffff, "bytes": size}


def digest_file(path):
    with Path(path).open("rb") as stream:
        return digest_stream(stream)


def safe_member(info):
    name = info.filename
    path = PurePosixPath(name)
    if (not name or "\\" in name or "\x00" in name or ":" in name
            or path.is_absolute() or ".." in path.parts):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
        raise ValueError(f"Non-regular ZIP member: {name!r}")
    if info.flag_bits & 1:
        raise ValueError(f"Encrypted ZIP member: {name!r}")
    return path


def validate_part_id(value, source):
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value)
            or value.endswith(".") or ".." in value):
        raise ValueError(f"Unsafe part ID in {source}: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if value.split(".")[0].upper() in reserved:
        raise ValueError(f"Reserved part ID in {source}: {value!r}")


def read_partitions(partition_dir):
    raw, ids, sources = {}, set(), {}
    for split in SPLITS:
        path = Path(partition_dir) / (split + ".txt")
        contents = path.read_bytes()
        values = [line.strip() for line in contents.decode("utf-8-sig").splitlines() if line.strip()]
        for value in values:
            validate_part_id(value, path)
        raw[split] = values
        ids.update(values)
        sources[split] = {"path": str(path.resolve()), "sha256": hashlib.sha256(contents).hexdigest(),
                          "raw_count": len(values), "unique_count": len(set(values))}
    if not ids:
        raise ValueError("Official partition lists are empty")
    if len({value.casefold() for value in ids}) != len(ids):
        raise ValueError("Part IDs collide on case-insensitive filesystems")
    return raw, ids, sources


def member_kind(path, step_prefix=None, label_prefix=None):
    # Match by parent directory, independent of the archive's top-level folder.
    parent = path.parent.as_posix()
    if path.suffix.lower() in (".step", ".stp"):
        if parent == step_prefix or (step_prefix is None and path.parent.name.lower() in ("steps", "step")):
            return "step"
    if path.suffix.lower() == ".json":
        if parent == label_prefix or (label_prefix is None and path.parent.name.lower() in ("labels", "labels-paper")):
            return "label"
    return None


def import_member(archive, info, target, *, expected_sha256=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Refusing existing symlink: {target}")
    if target.exists():
        actual = digest_file(target)
        if actual["bytes"] != info.file_size or actual["crc32"] != info.CRC:
            raise ValueError(f"Existing file conflicts with archive; preserved: {target}")
        if expected_sha256 is not None:
            if actual['sha256'] != expected_sha256:
                raise ValueError(f"Existing file differs from frozen SHA-256; preserved: {target}")
            with archive.open(info) as stream:
                if digest_stream(stream)['sha256'] != expected_sha256:
                    raise ValueError(f"Archive member differs from frozen SHA-256: {info.filename}")
        return {**actual, "status": "verified_existing"}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".mfinstseg-", suffix=".partial", dir=target.parent, delete=False) as out:
            temporary = Path(out.name)
            digest, crc, size = hashlib.sha256(), 0, 0
            with archive.open(info) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    out.write(block)
                    digest.update(block)
                    crc = zlib.crc32(block, crc)
                    size += len(block)
            out.flush()
            os.fsync(out.fileno())
        if size != info.file_size or (crc & 0xffffffff) != info.CRC:
            raise ValueError(f"CRC/size validation failed: {info.filename}")
        sha256 = digest.hexdigest()
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise ValueError(f"Archive member differs from frozen SHA-256: {info.filename}")
        # Both operations fail if a target exists: Windows rename has exclusive
        # semantics; POSIX rename overwrites, so use an exclusive link there.
        if os.name == "nt":
            os.rename(temporary, target)
        else:
            os.link(temporary, target)
        return {"sha256": sha256, "crc32": crc & 0xffffffff,
                "bytes": size, "status": "extracted"}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def check_output_directories(output):
    for directory in ("steps", "labels"):
        child = output / directory
        if child.is_symlink() or not child.resolve().is_relative_to(output):
            raise ValueError(f"Unsafe output directory: {child}")


def selected_archive_members(members, ids, step_prefix=None, label_prefix=None):
    selected, seen_paths = {}, set()
    for info in members:
        path = safe_member(info)
        if info.is_dir():
            continue
        normalized = path.as_posix().casefold()
        if normalized in seen_paths:
            raise ValueError(f"Duplicate ZIP member path: {info.filename}")
        seen_paths.add(normalized)
        kind = member_kind(path, step_prefix, label_prefix)
        if kind and path.stem in ids:
            selected.setdefault((path.stem, kind), []).append(info)
    return selected


def import_archive(archive_path, output, partition_dir, step_prefix=None, label_prefix=None):
    archive_path, output = Path(archive_path).resolve(), Path(output).resolve()
    raw, ids, sources = read_partitions(partition_dir)
    output.mkdir(parents=True, exist_ok=True)
    check_output_directories(output)
    report = {"schema_version": 1, "archive_path": str(archive_path), "output_root": str(output),
              "partition_sources": sources, "requested_unique_parts": len(ids),
              "crc_scope": "selected STEP/JSON files only; unused graph arrays are not decompressed",
              "archive_sha256": digest_file(archive_path)["sha256"],
              "files": [], "missing": [], "errors": [], "ambiguous": [], "ready": False}
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        selected = selected_archive_members(members, ids, step_prefix, label_prefix)
        report["archive_member_count"] = len(members)
        report["selected_member_count"] = sum(len(values) for values in selected.values())
        report["selected_uncompressed_bytes"] = sum(info.file_size for values in selected.values() for info in values)
        for part_id in sorted(ids):
            for kind, directory, suffix in (("step", "steps", ".step"), ("label", "labels", ".json")):
                matches = selected.get((part_id, kind), [])
                if not matches:
                    report["missing"].append({"part_id": part_id, "kind": kind})
                elif len(matches) > 1:
                    report["ambiguous"].append({"part_id": part_id, "kind": kind,
                                               "members": [info.filename for info in matches]})
        if report["ambiguous"]:
            report["errors"].append({"error": "Ambiguous archive layout; use --step-prefix/--label-prefix; no files extracted"})
        else:
            for number, ((part_id, kind), matches) in enumerate(sorted(selected.items()), 1):
                info = matches[0]
                target = output / ("steps" if kind == "step" else "labels") / (part_id + (".step" if kind == "step" else ".json"))
                entry = {"part_id": part_id, "kind": kind, "member": info.filename, "path": str(target)}
                try:
                    entry.update(import_member(archive, info, target))
                    report["files"].append(entry)
                except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
                    report["errors"].append({**entry, "error": str(error)})
                if number % 2000 == 0:
                    print(f"Verified {number}/{len(selected)} selected files", flush=True)
    report["extracted_count"] = sum(row["status"] == "extracted" for row in report["files"])
    report["verified_existing_count"] = sum(row["status"] == "verified_existing" for row in report["files"])
    report["ready"] = not (report["missing"] or report["errors"] or report["ambiguous"])
    report_path = output / "import_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(report_path), "ready": report["ready"],
                      "extracted": report["extracted_count"], "verified_existing": report["verified_existing_count"],
                      "missing": len(report["missing"]), "errors": len(report["errors"])}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/MFInstSeg")
    parser.add_argument("--partition-dir", type=Path, default=ROOT / "data/external_benchmarks/AAGNet/AAGNet-main/MFInstseg_partition")
    parser.add_argument("--step-prefix", help="Exact archive parent path, e.g. data2/steps; use only for ambiguous layouts")
    parser.add_argument("--label-prefix", help="Exact archive parent path, e.g. data2/labels")
    args = parser.parse_args()
    result = import_archive(args.archive, args.output, args.partition_dir, args.step_prefix, args.label_prefix)
    if not result["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
