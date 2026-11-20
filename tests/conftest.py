"""pytest 全局初始化配置：确保在导入 numpy/torch/faiss 前注册 Conda Library/bin DLL 目录."""

import os
import sys
from pathlib import Path

_env_dir = Path(sys.executable).resolve().parent
_lib_bin = _env_dir / "Library" / "bin"
if _lib_bin.exists():
    os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(_lib_bin))
        except OSError:
            pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
