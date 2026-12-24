"""Rebuild the beginner guide's local teaching snapshot and single-file edition."""

import argparse
import base64
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DOC = ROOT / "docs/原理学习网站"
GUIDE = DOC / "项目全流程图解.html"
ASSETS = DOC / "guide"
OUT = ROOT / "outputs/learn_brep"
STEP = ROOT / "data/synthetic_steps/part_033.step"
CHECKPOINT = ROOT / "outputs/cad_4090_reports/weight_search_18000/best.pt"


def snapshot():
    """Run the same CPU model as the workbench, keeping only public teaching fields."""
    import torch
    from src.dataset.public_benchmarks import MFINSTSEG_25_CLASSES, MFINSTSEG_CN_NAMES
    from src.inference import create_inference_engine, triangulate_faces
    from src.instances.data import file_sha256, validate_face_order
    from src.parsing.step_parser import STEPParser
    from web_25class import DEFAULT_UNIFIED_CHECKPOINT_SHA256

    if file_sha256(CHECKPOINT) != DEFAULT_UNIFIED_CHECKPOINT_SHA256:
        raise ValueError("The teaching example requires the default 18k checkpoint")
    torch.set_num_threads(1)
    engine = create_inference_engine(CHECKPOINT, "cpu", "unified")
    result = engine.infer_part(STEP, diagnostics=True, include_mesh=True)
    diag = result["diagnostics"]
    query, geom = result["semantic_graph"]["features"]
    assert query["face_ids"] == [7] and geom["face_ids"] == [6, 7, 8]
    assert result["num_faces"] == 9 and result["instances"][0]["query_id"] == 55
    assert len(diag["physical_edges"]) == 16 and len(diag["geometric_edges"]) == 3
    example = {k: result[k] for k in ("part", "part_sha256", "num_faces", "instances", "semantic_graph")}
    example["classes"] = [MFINSTSEG_CN_NAMES[name] for name in MFINSTSEG_25_CLASSES]
    example["mesh"] = result["mesh"]
    example["gates"] = [f["gate_weights"] for f in diag["faces"]]
    example.update({k: diag[k] for k in ("physical_edges", "geometric_edges", "dfs_order")})
    example["step"] = base64.b64encode(STEP.read_bytes()).decode()
    changes = json.loads((ROOT / "outputs/step_ownership_20261214/changes.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/MFInstSeg_frozen/manifest.json").read_text(encoding="utf-8"))
    val = {r["part_id"]: r for r in manifest["splits"]["val"]}
    examples = []
    for suffix, focus in (("11777", [2, 4, 7]), ("20480", [15, 16, 18, 28, 29])):
        row, = [r for r in changes if r["part_id"].endswith("_" + suffix)]
        record = val[row["part_id"]]
        path = ROOT / "data/MFInstSeg_frozen" / record["step_path"]
        if file_sha256(path) != record["step_sha256"]:
            raise ValueError("STEP changed")
        parsed = STEPParser(heal_topology=False).parse(path)
        validate_face_order(parsed)
        case = dict(id=row["part_id"], mesh=triangulate_faces(parsed))
        for key in ("previous", "predictions", "ground_truth"):
            case[key] = [{k: p[k] for k in ("face_ids", "class_id")} for p in row[key]
                         if set(p["face_ids"]).intersection(focus)]
        assert sorted((p["class_id"], p["face_ids"]) for p in case["predictions"]) == sorted(
            (p["class_id"], p["face_ids"]) for p in case["ground_truth"])
        examples.append(case)
    example["cases"] = examples
    for item in [example, *examples]:
        for face in item["mesh"]:
            face["vertices"] = [[round(x, 5) for x in xyz] for xyz in face["vertices"]]
    ASSETS.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(example, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (ASSETS / "sample.js").write_text("window.BREP_DEMO=" + payload.replace("<", r"\u003c") + ";\n", encoding="utf-8")


def bundle():
    html = GUIDE.read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="guide/guide.css">',
                        "<style>" + (ASSETS / "guide.css").read_text(encoding="utf-8") + "</style>")
    image = base64.b64encode((ASSETS / "workbench.png").read_bytes()).decode()
    html = html.replace('src="guide/workbench.png"', 'src="data:image/png;base64,' + image + '"')
    license_text = (ROOT / "web/vendor/THREE-LICENSE.txt").read_text(encoding="utf-8")
    html = html.replace("<head>", "<head>\n<!--\n" + license_text + "\n-->")

    def inline(match):
        js = (DOC / match[1]).read_text(encoding="utf-8")
        return "<script>" + js.replace("</script", r"<\/script") + "</script>"

    html = re.sub(r'<script src="([^"]+)"></script>', inline, html)
    html = html.replace('<html lang="zh-CN">', '<html lang="zh-CN" data-portable="true">')
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / "项目全流程图解_离线版.html"
    target.write_text(html, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true", help="Requires the original local model and validation files")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    if args.refresh_data:
        snapshot()
    if not args.data_only:
        bundle()
