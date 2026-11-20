"""full3000 权重加载与 25 类推理冒烟测试 (`test_infer_full3000.py`).

验证最佳模型 mfcadpp_full3000_best.pt 能被正确加载，并对一个 MFCAD++ 官方 test
真实 STEP 完成逐面推理，输出形状、类别范围、置信度均合法。不依赖任何已归档的旧模块。
"""

import importlib.util
import sys
from pathlib import Path

import torch
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.parsing.face_tokenizer import extract_part_preprocessing_inputs
from src.encoding.aag_builder import CoaxialEnhancedAAGBuilder
from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
from src.encoding.transformer_encoder import BRepTopologyBackbone
from src.dataset.public_benchmarks import MFCADPP_25_CLASSES

NUM_CLASSES = 25


def _load_transfer_class():
    """从 scripts/evaluate_mfcadpp.py 复用 TransferRecognizer 定义."""
    eval_path = PROJECT_ROOT / "scripts" / "evaluate_mfcadpp.py"
    spec = importlib.util.spec_from_file_location("eval_mfcadpp", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TransferRecognizer


def test_full3000_inference_on_real_test_step() -> None:
    test_dir = PROJECT_ROOT / "data/external_benchmarks/MFCAD++/MFCAD++_dataset/step/test"
    step_files = sorted(test_dir.glob("*.step"))
    if not step_files:
        pytest.skip("local MFCAD++ benchmark unavailable")
    step_path = step_files[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    TransferRecognizer = _load_transfer_class()
    backbone = BRepTopologyBackbone(token_dim=256).to(device)
    model = TransferRecognizer(backbone, NUM_CLASSES).to(device)

    ckpt = PROJECT_ROOT / "checkpoints/mfcadpp_full3000_best.pt"
    if not ckpt.is_file():
        pytest.skip("local MFCAD++ checkpoint unavailable")
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    prep = extract_part_preprocessing_inputs(step_path, heal_topology=False)
    aag = CoaxialEnhancedAAGBuilder().build(prep.parsed, prep.lrf_list)
    perm, inv_perm = DegreeHeuristicDFSLinearizer.linearize(aag)

    with torch.no_grad():
        logits = model(
            prep.to_tensor_dict(device=device),
            aag.to_tensor_dict(device=device),
            torch.from_numpy(perm).long().to(device),
            torch.from_numpy(inv_perm).long().to(device),
        )
    probs = torch.softmax(logits, dim=-1)
    conf, pred = probs.max(dim=-1)

    n_faces = prep.parsed.num_faces
    assert logits.shape == (n_faces, NUM_CLASSES)
    assert pred.shape[0] == n_faces
    assert torch.all((pred >= 0) & (pred < NUM_CLASSES))
    assert torch.all((conf >= 0.0) & (conf <= 1.0))
    assert torch.isfinite(logits).all()
    for c in pred.cpu().tolist():
        assert MFCADPP_25_CLASSES[c]
