"""边属性与虚拟共轴感知的图注意力网络 BrepGAT (阶段二局部拓扑聚合模块).

严格实现计划书公式：
    h_i^{(l+1)} = sigma( sum_{j in N(i)} alpha_{ij} W^{(l)} (h_j^{(l)} + W_e e_{ij}) )
其中注意力权重 alpha_{ij} 融合源节点特征、目标节点特征与 16 维边特征（凹凸性、二面角、虚拟共轴标记）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrepGATLayer(nn.Module):
    """单层多头边感知图注意力层 (Multi-Head Edge-Aware Graph Attention Layer)."""

    def __init__(
        self,
        in_dim: int = 256,
        out_dim: int = 256,
        edge_dim: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim 必须能被 num_heads 整除"
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.negative_slope = negative_slope

        self.W_src = nn.Linear(in_dim, out_dim, bias=False)
        self.W_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.W_edge = nn.Linear(edge_dim, out_dim, bias=False)

        # 注意力打分向量 a: (1, num_heads, 3 * head_dim)
        self.att_vec = nn.Parameter(torch.empty(1, num_heads, 3 * self.head_dim))
        nn.init.xavier_uniform_(self.att_vec)

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (M, in_dim) 面片节点特征
            edge_index: (2, E) 有向边索引 [src, dst]
            edge_attr: (E, edge_dim) 边属性特征

        Returns:
            out: (M, out_dim) 局部拓扑增强后的面片特征
        """
        M = x.size(0)
        E = edge_index.size(1)
        if E == 0:
            return self.norm(x + self.out_proj(x))

        H = self.num_heads
        D = self.head_dim

        h_src_all = self.W_src(x).view(M, H, D)       # (M, H, D)
        h_dst_all = self.W_dst(x).view(M, H, D)       # (M, H, D)
        h_edge = self.W_edge(edge_attr).view(E, H, D) # (E, H, D)

        src_idx = edge_index[0]  # j
        dst_idx = edge_index[1]  # i

        h_j = h_src_all[src_idx]                      # (E, H, D)
        h_i = h_dst_all[dst_idx]                      # (E, H, D)

        # 拼接 [h_i || h_j || e_ij] 计算注意力 logit
        cat_feat = torch.cat([h_i, h_j, h_edge], dim=-1)  # (E, H, 3*D)
        logits = F.leaky_relu(
            torch.sum(cat_feat * self.att_vec, dim=-1),
            negative_slope=self.negative_slope,
        )  # (E, H)

        # 按目标节点 dst_idx 执行数值稳定的分段 Softmax
        max_per_dst = torch.full((M, H), -1e9, dtype=logits.dtype, device=logits.device)
        max_per_dst.scatter_reduce_(
            0, dst_idx.unsqueeze(-1).expand(E, H), logits, reduce="amax", include_self=True
        )
        exp_logits = torch.exp(logits - max_per_dst[dst_idx])
        sum_exp = torch.zeros((M, H), dtype=logits.dtype, device=logits.device)
        sum_exp.index_add_(0, dst_idx, exp_logits)
        alpha = exp_logits / (sum_exp[dst_idx] + 1e-9)    # (E, H)
        alpha = self.dropout(alpha)

        # 消息传递与聚合: m_{ij} = alpha_{ij} * (h_j + 0.5 * h_edge)
        messages = alpha.unsqueeze(-1) * (h_j + 0.5 * h_edge)  # (E, H, D)
        agg = torch.zeros((M, H, D), dtype=x.dtype, device=x.device)
        agg.index_add_(0, dst_idx, messages)

        agg_flat = agg.reshape(M, self.out_dim)
        out = self.norm(x + self.act(self.out_proj(agg_flat)))
        return out


class BrepGAT(nn.Module):
    """多层 BrepGAT 图注意力编码器."""

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 16,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                BrepGATLayer(
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    edge_dim=edge_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """执行多层图注意力局部特征聚合."""
        h = x
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return h
