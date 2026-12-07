"""多流异构旋转不变特征融合与面级 Token 化模块 (阶段一核心输出).

将阶段一提取的五路严格 SO(3) 旋转不变前处理特征流：
1. 原生微分与解析几何特征 f_geo (M, 32)
2. 内外边界环拓扑谱 + LRF 不变标量 f_loop_lrf (M, 36) [创新点 1 & 3A]
3. LRF 对齐的本征微分几何 UV 网格 f_uv (M, 7, 8, 8)   [创新点 3B]
4. 双半球 Fibonacci 射线视野网格 f_fov (M, 512)        [创新点 2A]
5. 孔轴向-径向截面探针与共轴链指纹 f_probe (M, 64)     [创新点 2B]

通过模态门控融合网络 InnovativeFaceTokenizer 映射为统一的 D=256 维面级 Token 向量。
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import torch
import torch.nn as nn

from OCC.Core.TopoDS import TopoDS_Shape

from .step_parser import STEPParser, ParsedBRepModel
from .lrf_builder import AxisStabilizedLRFBuilder, LRFUVGridExtractor, FaceLRFData
from .fov_raycaster import HybridFoVProber


@dataclass
class PartPreprocessedData:
    """单个零件经阶段一前处理后的全套张量与结构化数据容器."""

    parsed: ParsedBRepModel
    lrf_list: List[FaceLRFData]
    geo_features: np.ndarray        # (M, 32) float32
    loop_lrf_features: np.ndarray   # (M, 36) float32 (24D loop spectrum + 12D LRF desc)
    uv_grids: np.ndarray            # (M, 7, 8, 8) float32
    fov_features: np.ndarray        # (M, 512) float32
    probe_features: np.ndarray      # (M, 64) float32
    ray_trace: Optional[List[Dict[str, Any]]] = None

    def to_tensor_dict(self, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        """转换为 PyTorch 张量字典供神经网络前向推理."""
        return {
            "geo": torch.tensor(self.geo_features, dtype=torch.float32, device=device),
            "loop_lrf": torch.tensor(self.loop_lrf_features, dtype=torch.float32, device=device),
            "uv": torch.tensor(self.uv_grids, dtype=torch.float32, device=device),
            "fov": torch.tensor(self.fov_features, dtype=torch.float32, device=device),
            "probe": torch.tensor(self.probe_features, dtype=torch.float32, device=device),
        }


def extract_part_preprocessing_inputs(
    shape_or_path: ParsedBRepModel | TopoDS_Shape | str | Path,
    num_fov_rays: int = 64,
    uv_grid_size: int = 8,
    radial_probe_angles: int = 16,
    heal_topology: bool = True,
    diagnostics: bool = False,
    *,
    fast_fov: bool = False,
) -> PartPreprocessedData:
    """从 STEP 文件或 TopoDS_Shape 一站式提取全部五路创新前处理特征."""
    parsed = (shape_or_path if isinstance(shape_or_path, ParsedBRepModel)
              else STEPParser(heal_topology=heal_topology).parse(shape_or_path))

    lrf_builder = AxisStabilizedLRFBuilder()
    lrf_list = lrf_builder.build_all(parsed)

    uv_extractor = LRFUVGridExtractor(grid_size=uv_grid_size)
    uv_grids = uv_extractor.extract_all(parsed, lrf_list)

    fov_prober = HybridFoVProber(
        num_rays=num_fov_rays,
        radial_angles=radial_probe_angles,
        use_ray_bounds=fast_fov,
    )
    fov_features, probe_features = fov_prober.extract_all(parsed, lrf_list, diagnostics=diagnostics)

    lrf_descs = np.stack([item.lrf_invariant_desc for item in lrf_list], axis=0)  # (M, 12)
    loop_lrf_features = np.concatenate([parsed.loop_spectrum_features, lrf_descs], axis=-1)  # (M, 36)

    return PartPreprocessedData(
        parsed=parsed,
        lrf_list=lrf_list,
        geo_features=parsed.geo_features.astype(np.float32),
        loop_lrf_features=loop_lrf_features.astype(np.float32),
        uv_grids=uv_grids.astype(np.float32),
        fov_features=fov_features.astype(np.float32),
        probe_features=probe_features.astype(np.float32),
        ray_trace=fov_prober.trace if diagnostics else None,
    )


def solid_normalized_geo(parsed, owners):
    """Re-express the analytic face stream in each uniquely assigned solid's scale."""
    by_solid = {}
    for face_id, owner in enumerate(owners):
        if owner is not None:
            by_solid.setdefault(owner, []).append(face_id)
    result = parsed.geo_features.astype(np.float32, copy=True)
    for ids in by_solid.values():
        if len(ids) == parsed.num_faces:
            break
        areas = parsed.face_areas[ids]
        total = max(float(areas.sum()), 1e-8)
        scale = math.sqrt(max(total / 6, 1e-6))
        center = (parsed.face_centroids[ids] * areas[:, None]).sum(0) / total
        result[ids, 10] = areas / total
        result[ids, 11] = np.log1p(areas / scale**2)
        result[ids, 12] = np.linalg.norm(parsed.face_centroids[ids] - center, axis=1) / scale
        for index in (13, 14, 16, 17):
            result[ids, index] *= scale / parsed.characteristic_scale
        result[ids, 15] *= (scale / parsed.characteristic_scale)**2
        for index in (20, 21, 26):
            result[ids, index] *= parsed.characteristic_scale / scale
    return result


class InnovativeFaceTokenizer(nn.Module):
    """五流异构旋转不变特征门控融合面级 Token 化网络 (FaceTokenizer)."""

    def __init__(
        self,
        geo_dim: int = 32,
        loop_lrf_dim: int = 36,
        uv_channels: int = 7,
        fov_dim: int = 512,
        probe_dim: int = 64,
        branch_dim: int = 64,
        token_dim: int = 256,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.branch_dim = branch_dim

        # 分支 1: 原生微分与解析几何属性编码器
        self.geo_encoder = nn.Sequential(
            nn.Linear(geo_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Linear(branch_dim, branch_dim),
            nn.LayerNorm(branch_dim),
        )

        # 分支 2: 内外边界环拓扑谱 + LRF 不变标量编码器 (创新 1 & 3A)
        self.loop_encoder = nn.Sequential(
            nn.Linear(loop_lrf_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Linear(branch_dim, branch_dim),
            nn.LayerNorm(branch_dim),
        )

        # 分支 3: LRF-UV 本征微分几何网格 2D 卷积编码器 (创新 3B)
        # 采用 GroupNorm 替代 BatchNorm 确保单样本/任意面片数下的确定性推理
        self.uv_conv = nn.Sequential(
            nn.Conv2d(uv_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, branch_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, branch_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.LayerNorm(branch_dim),
        )

        # 分支 4: 双半球 Fibonacci 视野网格编码器 (创新 2A)
        self.fov_encoder = nn.Sequential(
            nn.Linear(fov_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, branch_dim),
            nn.LayerNorm(branch_dim),
        )

        # 分支 5: 孔轴向-径向截面探针与共轴指纹编码器 (创新 2B)
        self.probe_encoder = nn.Sequential(
            nn.Linear(probe_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Linear(branch_dim, branch_dim),
            nn.LayerNorm(branch_dim),
        )

        # 模态自适应门控注意力权重 (5 路特征动态加权)
        total_branch_dim = branch_dim * 5
        self.modality_gate = nn.Sequential(
            nn.Linear(total_branch_dim, 64),
            nn.GELU(),
            nn.Linear(64, 5),
            nn.Softmax(dim=-1),
        )

        # 最终 Token 投影与残差增强
        self.fusion_mlp = nn.Sequential(
            nn.Linear(total_branch_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )
        self.shortcut = nn.Linear(total_branch_dim, token_dim)
        self.final_norm = nn.LayerNorm(token_dim)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """前向传播：将五路前处理张量融合为 (M, token_dim) 的面级 Token."""
        f_geo = self.geo_encoder(inputs["geo"])             # (M, B)
        f_loop = self.loop_encoder(inputs["loop_lrf"])      # (M, B)
        f_uv = self.uv_conv(inputs["uv"])                   # (M, B)
        f_fov = self.fov_encoder(inputs["fov"])             # (M, B)
        f_probe = self.probe_encoder(inputs["probe"])       # (M, B)

        concat_raw = torch.cat([f_geo, f_loop, f_uv, f_fov, f_probe], dim=-1)  # (M, 5*B)
        gates = self.modality_gate(concat_raw)                                  # (M, 5)

        # 按模态门控缩放各分支表征（保留残差底数 0.5 + 门控增益）
        stacked = torch.stack([f_geo, f_loop, f_uv, f_fov, f_probe], dim=1)    # (M, 5, B)
        weighted = stacked * (0.5 + gates.unsqueeze(-1))                        # (M, 5, B)
        fused_flat = weighted.reshape(concat_raw.size(0), -1)                   # (M, 5*B)

        tokens = self.fusion_mlp(fused_flat) + self.shortcut(fused_flat)
        return self.final_norm(tokens)

    @torch.no_grad()
    def forward_with_diagnostics(
        self, inputs: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播并返回 (面级 256D Token, 五流模态门控权重 (M,5), 各分支特征激活能量 (M,5))."""
        f_geo = self.geo_encoder(inputs["geo"])             # (M, B)
        f_loop = self.loop_encoder(inputs["loop_lrf"])      # (M, B)
        f_uv = self.uv_conv(inputs["uv"])                   # (M, B)
        f_fov = self.fov_encoder(inputs["fov"])             # (M, B)
        f_probe = self.probe_encoder(inputs["probe"])       # (M, B)

        concat_raw = torch.cat([f_geo, f_loop, f_uv, f_fov, f_probe], dim=-1)  # (M, 5*B)
        gates = self.modality_gate(concat_raw)                                  # (M, 5)

        stacked = torch.stack([f_geo, f_loop, f_uv, f_fov, f_probe], dim=1)    # (M, 5, B)
        branch_norms = torch.norm(stacked, p=2, dim=-1)                         # (M, 5)
        weighted = stacked * (0.5 + gates.unsqueeze(-1))                        # (M, 5, B)
        fused_flat = weighted.reshape(concat_raw.size(0), -1)                   # (M, 5*B)

        tokens = self.final_norm(self.fusion_mlp(fused_flat) + self.shortcut(fused_flat))
        return tokens, gates, branch_norms
