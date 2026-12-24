"""Local inference worker. No GUI modules, web assets or network listener."""
import hashlib
import json
from pathlib import Path
import sys
import traceback

from src.checkpoints import DEFAULT_UNIFIED_CHECKPOINT, DEFAULT_UNIFIED_CHECKPOINT_SHA256
from src.checkpoints import STEP_CHECKPOINT, STEP_SHA256
from src.checkpoints import FEATURE_CANDIDATE_CHECKPOINT, FEATURE_CANDIDATE_SHA256
from src.checkpoints import PLATE_CHECKPOINT, PLATE_SHA256
from src.checkpoints import PROFILE_CANDIDATE_CHECKPOINT, PROFILE_CANDIDATE_SHA256

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data/synthetic_steps"
MODES = {
    "unified": ("统一识别 · 18k", DEFAULT_UNIFIED_CHECKPOINT, DEFAULT_UNIFIED_CHECKPOINT_SHA256),
    "step": ("阶梯增强 · 实验", STEP_CHECKPOINT, STEP_SHA256),
    "candidates": ("综合候选 · 实验", FEATURE_CANDIDATE_CHECKPOINT, FEATURE_CANDIDATE_SHA256),
    "profiles": ("轮廓复判 · 自动", PROFILE_CANDIDATE_CHECKPOINT, PROFILE_CANDIDATE_SHA256),
    "plate": ("轴向板件 · 26 类 · CPU", PLATE_CHECKPOINT, PLATE_SHA256),
    "hole": ("仅孔几何 · CPU", None, None),
    "blind": ("独立盲标 · 仅显示原始面", None, None),
}


def checkpoint(mode):
    _, file, expected = MODES[mode]
    if file is None:
        return None
    path = ROOT / file
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型 {file}，可切换到「仅孔几何」")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{file} 校验失败，拒绝加载。请恢复原权重或切换到「仅孔几何」。")
    return path


def blind_part(step):
    """Use the canonical mesh without loading any recognizer or reference."""
    from src.dataset.public_benchmarks import MFINSTSEG_25_CLASSES, MFINSTSEG_CN_NAMES
    from src.annotation_preview import prepare_annotation_geometry
    from src.semantics.graph import build_semantic_graph

    digest = hashlib.sha256(step.read_bytes()).hexdigest()
    result = prepare_annotation_geometry(step, digest).payload
    # The web preview loads diagnostics on demand. Desktop expects complete arrays.
    del result["diagnostics"]
    for face in result["per_face"]:
        face.update(class_id=None, class_en="unlabeled", en="unlabeled", cn="未标", class_cn="未标")
    result.update(part=step.name, model_variant="blind",
                  desktop_profile=dict(mode="blind", checkpoint_sha256=None,
                                       classes=[MFINSTSEG_CN_NAMES[k] for k in MFINSTSEG_25_CLASSES]))
    result["semantic_graph"] = build_semantic_graph(result)
    return result


def recognize(step, mode, device, annotation=None, diagnostics=False):
    if not step.is_file() or step.suffix.lower() not in (".step", ".stp"):
        raise ValueError("请选择可读取的 .step 或 .stp 文件")
    if annotation and mode in ("hole","plate","blind"):
        raise ValueError("请切换到通用 25 类识别模式后载入标注")
    if mode == "blind":
        return blind_part(step)
    gt = json.loads(annotation.read_text(encoding="utf-8-sig")) if annotation else None
    weights = checkpoint(mode)
    import torch
    from src.inference import create_inference_engine

    if mode in ("hole","plate"):
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请选择 CPU 后重新识别。")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = create_inference_engine(weights, device, mode if mode in ("hole","plate") else "unified")
    result = engine.infer_part(step, diagnostics=diagnostics, include_mesh=True, ground_truth=gt)
    if "profile_route" in result or result.get("model_variant") == "plate":
        from src.semantics.candidate_view import prepare_workbench_result
        prepare_workbench_result(result)
    plate = result["model_variant"]=="plate"
    result["desktop_profile"] = dict(mode=mode, checkpoint_sha256=PLATE_SHA256 if plate else MODES[mode][2])
    if mode=="profiles":
        result["desktop_profile"]["router_checkpoint_sha256"] = PROFILE_CANDIDATE_SHA256
    from src.dataset.public_benchmarks import MFINSTSEG_25_CLASSES, MFINSTSEG_CN_NAMES
    result["desktop_profile"]["classes"] = ([c["cn"] for c in result["taxonomy"]] if plate else
                                            [MFINSTSEG_CN_NAMES[key] for key in MFINSTSEG_25_CLASSES])
    if not any(face["triangles"] for face in result["mesh"]):
        raise ValueError("该文件没有可显示的三角网格，请检查 STEP 的实体几何。")
    return result


def worker(folder, step, mode, device, annotation="", diagnostics="0"):
    """Only invoked by the application, with a private per-job temporary directory."""
    folder = Path(folder)
    try:
        result = recognize(Path(step), mode, device, Path(annotation) if annotation else None, diagnostics == "1")
        with (folder / "result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return 0
    except Exception as exc:
        with (folder / "error.json").open("x", encoding="utf-8") as stream:
            json.dump([str(exc), traceback.format_exc()], stream, ensure_ascii=False)
        return 1


def command(folder, step, mode, device, annotation=None, diagnostics=False):
    args = [] if getattr(sys, "frozen", False) else [str(ROOT / "desktop.py")]
    return [*args, "--worker", str(folder), str(step), mode, device, str(annotation or ""), str(int(diagnostics))]
