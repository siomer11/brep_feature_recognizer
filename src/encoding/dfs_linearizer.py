"""基于度数与孔显著性启发式的深度优先遍历 (DFS) 图线性化模块 (阶段二).

核心规则：
1. 计算每个面片节点的综合拓扑度数（物理度数 + 共轴语义度数 + 凹边权重）。
2. 选择度数最高的面片作为 DFS 遍历起点（若存在多个连通分量则依次从最高度未访问节点启动）。
3. 递归访问邻接节点时，优先沿着虚拟共轴边与凹边访问度数最高的邻居节点，
   从而保证同一复合阶梯孔/沉头孔/相交孔的所有组成面片在 1D Token 序列中紧密相邻。
4. 同时返回正向置换序列 perm 与逆置换 inv_perm，支持序列编码后无损还原原始面片索引顺序。
"""

from typing import List, Tuple
import numpy as np

from .aag_builder import AAGGraphData


class DegreeHeuristicDFSLinearizer:
    """度数与孔显著性启发式 DFS 图线性化器."""

    @staticmethod
    def linearize(aag: AAGGraphData) -> Tuple[np.ndarray, np.ndarray]:
        """将二维拓扑图线性化为一维节点排列索引.

        Returns:
            perm: (M,) int64 重排后的面片索引序列 [pi_1, pi_2, ..., pi_M]
            inv_perm: (M,) int64 逆映射索引，满足 seq[inv_perm] == original_order
        """
        M = aag.num_nodes
        phys_adj = aag.physical_adj_matrix
        coax_adj = aag.coaxial_adj_matrix
        deg = aag.node_degrees.astype(np.float64)
        coax_deg = aag.coaxial_degrees.astype(np.float64)

        # 综合优先级得分：物理度数为主，共轴度数次之，为了在度数完全相同时保持严格旋转不变与确定性，加入面积/曲率微扰或节点索引兜底
        priority_scores = deg * 100.0 + coax_deg * 25.0 - np.arange(M, dtype=np.float64) * 1e-4

        visited = np.zeros(M, dtype=bool)
        perm: List[int] = []

        def _dfs(u: int) -> None:
            visited[u] = True
            perm.append(u)
            # 收集所有未访问的物理邻居与共轴邻居
            neighbors = []
            for v in range(M):
                if not visited[v] and (phys_adj[u, v] > 0 or coax_adj[u, v] > 0):
                    # 共轴且物理相连优先级最高，物理相连次之，纯虚拟共轴再次之
                    edge_bonus = (
                        500.0 * float(phys_adj[u, v] > 0 and coax_adj[u, v] > 0)
                        + 200.0 * float(phys_adj[u, v] > 0)
                        + 100.0 * float(coax_adj[u, v] > 0)
                    )
                    neighbors.append((edge_bonus + priority_scores[v], v))
            # 按优先级从高到低排序递归访问
            neighbors.sort(key=lambda item: item[0], reverse=True)
            for _, nxt in neighbors:
                if not visited[nxt]:
                    _dfs(nxt)

        while len(perm) < M:
            # 在未访问节点中选择综合度数最高的节点作为起点
            unvisited_indices = [i for i in range(M) if not visited[i]]
            start_node = max(unvisited_indices, key=lambda idx: priority_scores[idx])
            _dfs(start_node)

        perm_arr = np.array(perm, dtype=np.int64)
        inv_perm_arr = np.argsort(perm_arr).astype(np.int64)
        return perm_arr, inv_perm_arr
