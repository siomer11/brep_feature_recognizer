"""带最短路径距离偏置 (SPD Bias) 与共轴几何偏置的全局 Transformer 编码器 (阶段二).

严格实现计划书公式：
    Attention(Q, K, V) = softmax( Q * K^T / sqrt(d_k) + b_SPD + b_coax ) * V
其中：
- b_SPD = Embedding(SPD) 显式编码图上的最短拓扑跳数距离；
- b_coax = MLP(pair_geo_matrix) 显式编码面片对之间的共轴度、法向夹角余弦与归一化质心距离；
- 同时注入 CLS 全局 Token 与 DFS 序列相对位置偏置，并在输出前通过逆置换无损恢复面片原始索引顺序。
"""

import math
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..parsing.face_tokenizer import InnovativeFaceTokenizer
from .brep_gat import BrepGAT


class TopologyBiasedMultiHeadAttention(nn.Module):
    """注入拓扑最短路径偏置 (SPD) 与成对共轴几何偏置的多头自注意力层."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        max_spd: int = 16,
        pair_geo_dim: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.max_spd = max_spd

        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # 最短路径距离偏置表: [0..max_spd] -> num_heads
        self.spd_embedding = nn.Embedding(max_spd + 2, num_heads)
        # 成对旋转不变几何/共轴偏置投影: (M, M, 6) -> (M, M, num_heads)
        self.pair_geo_proj = nn.Sequential(
            nn.Linear(pair_geo_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_heads),
        )
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        spd_matrix: torch.Tensor,
        pair_geo_matrix: torch.Tensor,
        local_reach: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (M + 1, hidden_dim) 第 0 位为 CLS Token，1..M 为 DFS 排序后的面片 Token
            spd_matrix: (M, M) long 排序后的最短路径距离矩阵
            pair_geo_matrix: (M, M, 6) float 排序后的成对几何关系矩阵
        """
        L, D = x.shape
        M = L - 1
        H = self.num_heads
        d_k = self.head_dim

        qkv = self.qkv_proj(x).view(L, 3, H, d_k)
        q = qkv[:, 0].transpose(0, 1)  # (H, L, d_k)
        k = qkv[:, 1].transpose(0, 1)  # (H, L, d_k)
        v = qkv[:, 2].transpose(0, 1)  # (H, L, d_k)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (H, L, L)

        # 构建包含 CLS Token 的 (H, M+1, M+1) 结构偏置
        spd_clamped = torch.clamp(spd_matrix, 0, self.max_spd)
        b_spd_faces = self.spd_embedding(spd_clamped).permute(2, 0, 1)   # (H, M, M)
        b_geo_faces = self.pair_geo_proj(pair_geo_matrix).permute(2, 0, 1)  # (H, M, M)

        attn_scores[:, 1:, 1:] = attn_scores[:, 1:, 1:] + b_spd_faces + b_geo_faces
        if local_reach is not None:
            # Face heads use either one or three physical hops. CLS reads globally,
            # but faces do not read CLS and therefore cannot bypass the local mask.
            half = H // 2
            heads = torch.arange(H, device=x.device) >= half
            allowed = torch.ones((H, L, L), device=x.device, dtype=torch.bool)
            allowed[:, 1:, 0] = False
            allowed[:, 1:, 1:] = local_reach[heads.long()]
            attn_scores = attn_scores.masked_fill(~allowed, -torch.inf)

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)  # (H, L, d_k)
        context = context.transpose(0, 1).contiguous().view(L, D)
        return self.out_proj(context)


class TopologyTransformerBlock(nn.Module):
    """单层带拓扑偏置的 Transformer Encoder Block."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 512,
        max_spd: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = TopologyBiasedMultiHeadAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            max_spd=max_spd,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        spd_matrix: torch.Tensor,
        pair_geo_matrix: torch.Tensor,
        local_reach: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), spd_matrix, pair_geo_matrix, local_reach)
        x = x + self.ffn(self.norm2(x))
        return x


class TopologyBiasTransformerEncoder(nn.Module):
    """阶段二全局上下文编码器：融合 CLS Token、DFS 序列位置编码与双拓扑偏置 Transformer."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 512,
        max_spd: int = 16,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.use_absolute_position = True

        self.cls_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.deg_embedding = nn.Embedding(32, hidden_dim)

        self.blocks = nn.ModuleList(
            [
                TopologyTransformerBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    max_spd=max_spd,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        gat_tokens: torch.Tensor,
        spd_matrix: torch.Tensor,
        pair_geo_matrix: torch.Tensor,
        node_degrees: torch.Tensor,
        dfs_perm: Optional[torch.Tensor] = None,
        dfs_inv_perm: Optional[torch.Tensor] = None,
        local_reach: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            gat_tokens: (M, D) 经 BrepGAT 聚合后的面片特征
            spd_matrix: (M, M) 最短路径矩阵
            pair_geo_matrix: (M, M, 6) 成对几何偏置矩阵
            node_degrees: (M,) 面片物理拓扑度数
            dfs_perm: (M,) DFS 线性化置换索引
            dfs_inv_perm: (M,) 逆置换索引

        Returns:
            face_context: (M, D) 恢复原始面片顺序后的全局上下文增强表征
            cls_global: (D,) 零件级全局 CLS 语义表征
        """
        M, D = gat_tokens.shape
        device = gat_tokens.device

        if dfs_perm is not None:
            seq_tokens = gat_tokens[dfs_perm]
            seq_spd = spd_matrix[dfs_perm][:, dfs_perm]
            seq_pair_geo = pair_geo_matrix[dfs_perm][:, dfs_perm]
            seq_deg = node_degrees[dfs_perm]
            if local_reach is not None:
                local_reach = local_reach[:, dfs_perm][:, :, dfs_perm]
        else:
            seq_tokens = gat_tokens
            seq_spd = spd_matrix
            seq_pair_geo = pair_geo_matrix
            seq_deg = node_degrees

        pos_ids = torch.clamp(torch.arange(M, device=device), 0, self.max_seq_len - 1)
        deg_ids = torch.clamp(seq_deg, 0, 31)

        # 加入轻量级序列位置嵌入与拓扑度数嵌入
        seq_tokens = seq_tokens + 0.1 * self.deg_embedding(deg_ids)
        if self.use_absolute_position:
            seq_tokens = seq_tokens + 0.1 * self.pos_embedding(pos_ids)

        x = torch.cat([self.cls_token, seq_tokens], dim=0)  # (M + 1, D)
        for blk in self.blocks:
            x = blk(x, seq_spd, seq_pair_geo, local_reach)

        x = self.final_norm(x)
        cls_global = x[0]         # (D,)
        seq_out = x[1:]           # (M, D)

        if dfs_inv_perm is not None:
            face_context = seq_out[dfs_inv_perm]
        else:
            face_context = seq_out

        # 残差融合局部 GAT 特征与全局 Transformer 特征，强化细粒度局部判别力
        face_context = face_context + gat_tokens
        return face_context, cls_global


class BRepTopologyBackbone(nn.Module):
    """阶段一 + 阶段二联合主干网络：从五路前处理输入直接输出全局拓扑增强面级表征."""

    def __init__(
        self,
        token_dim: int = 256,
        gat_layers: int = 3,
        gat_heads: int = 4,
        tf_layers: int = 4,
        tf_heads: int = 8,
        max_spd: int = 16,
        dropout: float = 0.1,
        separate_relations: bool = False,
        use_absolute_position: bool = True,
        multiscale_physical_attention: bool = False,
        solid_geo_normalization: bool = False,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.separate_relations = separate_relations
        self.multiscale_physical_attention = multiscale_physical_attention
        self.solid_geo_normalization = solid_geo_normalization
        self.face_tokenizer = InnovativeFaceTokenizer(token_dim=token_dim)
        self.brep_gat = BrepGAT(
            hidden_dim=token_dim,
            edge_dim=16,
            num_layers=gat_layers,
            num_heads=gat_heads,
            dropout=dropout,
        )
        self.transformer = TopologyBiasTransformerEncoder(
            hidden_dim=token_dim,
            num_layers=tf_layers,
            num_heads=tf_heads,
            max_spd=max_spd,
            dropout=dropout,
        )
        self.transformer.use_absolute_position = use_absolute_position
        if separate_relations:
            self.geometry_gat = BrepGAT(hidden_dim=token_dim, edge_dim=16,
                num_layers=gat_layers, num_heads=gat_heads, dropout=dropout)
            self.relation_gate = nn.Sequential(nn.Linear(token_dim * 2, token_dim), nn.Sigmoid())

    def forward(
        self,
        prep_inputs: Dict[str, torch.Tensor],
        aag_inputs: Dict[str, torch.Tensor],
        dfs_perm: Optional[torch.Tensor] = None,
        dfs_inv_perm: Optional[torch.Tensor] = None,
        override_face_tokens: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """执行从前处理张量到局部+全局拓扑编码的完整前向流程."""
        if override_face_tokens is not None:
            face_tokens = override_face_tokens
        else:
            face_tokens = self.face_tokenizer(prep_inputs)

        edges, attrs = aag_inputs["edge_index"], aag_inputs["edge_attr"]
        if self.separate_relations:
            physical, geometric = attrs[:, 0] > 0.5, attrs[:, 1] > 0.5
            local = self.brep_gat(face_tokens, edges[:, physical], attrs[physical])
            relation = self.geometry_gat(face_tokens, edges[:, geometric], attrs[geometric])
            gate = self.relation_gate(torch.cat([local, relation], dim=-1))
            gat_tokens = local + gate * relation
        else:
            gat_tokens = self.brep_gat(face_tokens, edges, attrs)
        local_reach = None
        if self.multiscale_physical_attention:
            local_reach = physical_attention_reach(edges, attrs, len(gat_tokens))
        face_context, cls_global = self.transformer(
            gat_tokens=gat_tokens,
            spd_matrix=aag_inputs["spd_matrix"],
            pair_geo_matrix=aag_inputs["pair_geo_matrix"],
            node_degrees=aag_inputs["node_degrees"],
            dfs_perm=dfs_perm,
            dfs_inv_perm=dfs_inv_perm,
            local_reach=local_reach,
        )
        return {
            "face_tokens": face_tokens,
            "gat_tokens": gat_tokens,
            "face_context": face_context,
            "cls_global": cls_global,
        }


def physical_attention_reach(edges, attributes, face_count):
    """Self-inclusive physical neighborhoods, independent of virtual coaxial edges."""
    physical = edges[:, attributes[:, 0] > .5]
    one_hop = torch.eye(face_count, device=edges.device)
    one_hop[physical[0], physical[1]] = 1
    two_hops = (one_hop @ one_hop > 0).float()
    three_hops = two_hops @ one_hop > 0
    return torch.stack((one_hop.bool(), three_hops))
