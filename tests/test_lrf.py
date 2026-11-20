"""阶段一核心基准测试：确定性 LRF、双半球 FoV、孔截面探针与 256D Face Token 的严格 SO(3) 旋转不变性验证 (`tests/test_lrf.py`).

验证目标：
生成包含阶梯孔(柱形沉头孔)、锥形埋头孔、钻尖盲孔、相交孔的复杂 STEP 模型，
施加多个随机 SO(3) 三维旋转变换（利用 gp_Trsf 与四元数旋转），
对比旋转前后的 LRF 局部坐标特征、LRF-UV 网格、FoV 视野网格、孔截面探针特征与最终 256D Face Token，
断言最大 L2 距离 < 1e-5。
"""

import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.step_generator import ParametricHoleSTEPGenerator
from src.parsing.face_tokenizer import (
    extract_part_preprocessing_inputs,
    InnovativeFaceTokenizer,
)
from src.utils.geo_utils import (
    random_so3_rotation_matrix,
    apply_so3_transform_to_shape,
)


def test_so3_rotation_invariance_on_complex_hole_part() -> None:
    """对包含阶梯沉头孔、锥形埋头孔、118°钻尖盲孔与相交孔的复杂模型验证严格 SO(3) 不变性 (L2 < 1e-5)."""
    torch.manual_seed(42)
    tokenizer = InnovativeFaceTokenizer(token_dim=256).eval()

    # 1. 创建包含阶梯孔、埋头孔、钻尖盲孔、相交孔的复杂模型
    shape_orig, _ = ParametricHoleSTEPGenerator.create_complex_benchmark_part()
    prep_orig = extract_part_preprocessing_inputs(shape_orig, heal_topology=False)

    with torch.no_grad():
        tokens_orig = (
            tokenizer(prep_orig.to_tensor_dict(device="cpu")).detach().cpu().numpy()
        )

    # 2. 施加多个随机 SO(3) 三维旋转矩阵与随机平移
    for seed in [11, 29, 73, 105]:
        R = random_so3_rotation_matrix(seed=seed)
        # 验证 R 为合法正交旋转矩阵: R^T R = I, det(R) = +1
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12

        translation = np.array([15.0 * seed, -8.5 * seed, 22.0], dtype=np.float64)
        shape_rot = apply_so3_transform_to_shape(shape_orig, R, translation=translation)
        prep_rot = extract_part_preprocessing_inputs(shape_rot, heal_topology=False)

        # (a) 验证 LRF 坐标系本身满足严格等变性: R_i(R * M) == R * R_i(M)
        for i in range(prep_orig.parsed.num_faces):
            R_lrf_orig = prep_orig.lrf_list[i].rot_matrix
            R_lrf_rot = prep_rot.lrf_list[i].rot_matrix
            equiv_err = np.linalg.norm(R @ R_lrf_orig - R_lrf_rot)
            assert equiv_err < 1e-6, f"面片 {i} 的 LRF 正交基未满足严格等变: err={equiv_err}"

        # (b) 验证各路前处理特征张量的最大 L2 误差 < 1e-5
        geo_l2 = float(np.max(np.linalg.norm(prep_orig.geo_features - prep_rot.geo_features, axis=-1)))
        loop_lrf_l2 = float(
            np.max(np.linalg.norm(prep_orig.loop_lrf_features - prep_rot.loop_lrf_features, axis=-1))
        )
        uv_l2 = float(
            np.max(
                np.linalg.norm(
                    (prep_orig.uv_grids - prep_rot.uv_grids).reshape(prep_orig.parsed.num_faces, -1),
                    axis=-1,
                )
            )
        )
        fov_l2 = float(np.max(np.linalg.norm(prep_orig.fov_features - prep_rot.fov_features, axis=-1)))
        probe_l2 = float(
            np.max(np.linalg.norm(prep_orig.probe_features - prep_rot.probe_features, axis=-1))
        )

        assert geo_l2 < 1e-5, f"原生几何特征旋转误差超标: {geo_l2}"
        assert loop_lrf_l2 < 1e-5, f"内外环拓扑谱+LRF特征旋转误差超标: {loop_lrf_l2}"
        assert uv_l2 < 1e-5, f"LRF-UV 网格旋转误差超标: {uv_l2}"
        assert fov_l2 < 1e-5, f"FoV 双半球视野旋转误差超标: {fov_l2}"
        assert probe_l2 < 1e-5, f"孔轴向-径向截面探针旋转误差超标: {probe_l2}"

        # (c) 验证最终 256D Face Token 的最大 L2 距离 < 1e-5
        with torch.no_grad():
            tokens_rot = (
                tokenizer(prep_rot.to_tensor_dict(device="cpu")).detach().cpu().numpy()
            )
        token_l2_max = float(np.max(np.linalg.norm(tokens_orig - tokens_rot, axis=-1)))
        assert token_l2_max < 1e-5, f"256D Face Token 旋转后 L2 距离 ({token_l2_max:.3e}) 超过 1e-5 阈值!"
