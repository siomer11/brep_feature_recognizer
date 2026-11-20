"""基于语义表征的相似工艺特征识别系统 (B-Rep Feature Recognizer)."""

import os
import sys
from pathlib import Path

# 自动注册 Conda 环境的 Library/bin 目录，确保 Windows 下无需 conda activate 即可加载 MKL/BLAS/OCC/FAISS DLL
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

__version__ = "1.0.0"
