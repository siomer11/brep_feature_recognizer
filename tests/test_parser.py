"""阶段一 STEP 模型解析与内外边界环拓扑谱单元测试 (`tests/test_parser.py`)."""

import re
import sys
from pathlib import Path
import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.step_generator import ParametricHoleSTEPGenerator
from src.parsing.step_parser import STEPParser


def test_step_parser_and_loop_spectrum(tmp_path: Path) -> None:
    """验证 STEP 文件导出、读取、拓扑修复与 24 维内外环拓扑谱特征提取."""
    shape, gt = ParametricHoleSTEPGenerator.create_single_hole_part(
        "counterbore_hole",
        params={"radius": 4.0, "cbore_radius": 7.5, "cbore_depth": 6.0, "is_through": True},
    )
    step_file = tmp_path / "test_counterbore.step"
    ParametricHoleSTEPGenerator.save_step(shape, step_file)
    assert step_file.exists()

    parser = STEPParser(heal_topology=True)
    parsed = parser.parse(step_file)

    # 立方体 6 面 + 沉头柱面 1 + 环形台阶底面 1 + 主孔柱面 1 = 9 面
    assert parsed.num_faces >= 8
    assert parsed.geo_features.shape == (parsed.num_faces, 32)
    assert parsed.loop_spectrum_features.shape == (parsed.num_faces, 24)

    # 验证至少存在 1 张环形沉头台阶底面 (is_annular_shoulder == 1.0, 位于第 22 维)
    annular_flags = parsed.loop_spectrum_features[:, 22]
    assert np.max(annular_flags) > 0.8, "未能通过内外边界环拓扑谱识别沉头孔环形台阶底面"


def test_step_parser_rejects_malformed_second_root(tmp_path):
    writer = STEPControl_Writer()
    for dimensions in ((10, 11, 12), (20, 21, 22)):
        shape = BRepPrimAPI_MakeBox(*dimensions).Shape()
        assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    step_file = tmp_path / 'two_roots.step'
    assert writer.Write(str(step_file)) == IFSelect_RetDone

    parser = STEPParser(heal_topology=False)
    assert parser.parse(step_file).num_faces == 12

    step_data = step_file.read_bytes()
    _, second_solid = re.finditer(rb"MANIFOLD_SOLID_BREP\([^,]*,\s*(#\d+)\s*\);", step_data)
    start, stop = second_solid.span(1)
    broken = tmp_path / 'invalid_second_root.step'
    broken.write_bytes(step_data[:start] + b'#1' + step_data[stop:])

    with pytest.raises(RuntimeError, match='STEP'):
        parser.parse(broken)
