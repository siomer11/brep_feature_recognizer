"""阶段二：共轴增强属性邻接图 (AAG)、BrepGAT 图注意力、DFS 线性化与双偏置 Transformer 编码模块."""

from .aag_builder import CoaxialEnhancedAAGBuilder, AAGGraphData
from .brep_gat import BrepGAT, BrepGATLayer
from .dfs_linearizer import DegreeHeuristicDFSLinearizer
from .transformer_encoder import TopologyBiasTransformerEncoder, BRepTopologyBackbone

__all__ = [
    "CoaxialEnhancedAAGBuilder",
    "AAGGraphData",
    "BrepGAT",
    "BrepGATLayer",
    "DegreeHeuristicDFSLinearizer",
    "TopologyBiasTransformerEncoder",
    "BRepTopologyBackbone",
]
