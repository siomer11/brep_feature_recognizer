"""Build the native renderer or a self-contained BRepStudio distribution on Windows x64."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/desktop"
WORK = OUT / "build"
sys.path.insert(0, str(ROOT))


def build_renderer():
    env = os.environ.copy()
    if not shutil.which("cl"):
        base = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        vswhere = base / "Installer/vswhere.exe"
        installation = subprocess.check_output(
            [vswhere, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath", "-utf8"], encoding="utf-8").strip()
        if not installation:
            raise RuntimeError("安装 Visual Studio Build Tools 中的 MSVC x64 和 Windows SDK 后再构建。")
        vcvars = Path(installation) / "VC/Auxiliary/Build/vcvars64.bat"
        data = subprocess.check_output(f'cmd.exe /u /d /c call "{vcvars}" >nul && set', encoding="utf-16le")
        for line in data.splitlines():
            if line and not line.startswith("=") and "=" in line:
                key, value = line.split("=", 1)
                env[key.upper()] = value
    compiler = shutil.which("cl.exe", path=env["PATH"])
    dll = OUT / "brep_raster.dll"
    subprocess.run([compiler, "/nologo", "/utf-8", "/O2", "/MT", "/EHsc", "/LD",
                    str(ROOT / "src/desktop/raster.cpp"), "/Fe:" + str(dll)], cwd=WORK, env=env, check=True)
    return dll


def package(dll, dest):
    from src.desktop.engine import MODES, SAMPLES, checkpoint
    from PySide6.QtGui import QGuiApplication, QIcon
    if (dest / "BRepStudio").exists():
        raise FileExistsError("目标已存在，请用 --dest 指定另一输出目录。")
    app = QGuiApplication(["build", "-platform", "offscreen"])
    mark = ROOT / "src/desktop/mark.svg"
    icon = WORK / "mark.png"
    if not QIcon(str(mark)).pixmap(256, 256).save(str(icon)):
        raise RuntimeError("Cannot create icon")
    app.quit()
    args = [sys.executable, "-m", "PyInstaller", "--windowed", "--onedir", "--noupx",
            "--name", "BRepStudio", "--icon", str(icon), "--distpath", str(dest),
            "--specpath", str(WORK), "--workpath", str(WORK), "--paths", str(ROOT),
            "--add-binary", f"{dll}:outputs/desktop", "--add-data", f"{mark}:src/desktop"]
    for mode, (_, file, _) in MODES.items():
        if file is not None and (ROOT / file).exists():
            args.extend(["--add-data", f"{checkpoint(mode)}:{file.parent}"])
    for name in ("part_033.step", "part_000.step", "part_005.step"):
        args.extend(["--add-data", f"{SAMPLES / name}:data/synthetic_steps"])
    plate = ROOT / "data/VP-01/VP-01.step"
    if plate.is_file() and (ROOT / MODES["plate"][1]).is_file():
        args.extend(["--add-data", f"{plate}:data/VP-01"])
    for mod in ("tkinter", "IPython", "matplotlib", "pandas", "pytest", "torchvision", "scikit_learn",
                "sklearn", "tensorflow", "notebook", "jupyter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"):
        args.extend(["--exclude-module", mod])
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.prefix) / "Library/bin") + os.pathsep + env["PATH"]
    subprocess.run([*args, str(ROOT / "desktop.py")], env=env, cwd=ROOT, check=True)
    # Conda MKL and the Windows torch wheel can ship different OpenMP runtimes.
    # Load a single implementation from the application DLL directory.
    libs = dest / "BRepStudio/_internal"
    omp = libs / "torch/lib/libiomp5md.dll"
    if omp.exists() and (libs / omp.name).exists():
        omp.replace(libs / omp.name)
    subprocess.run([str(dest / "BRepStudio/BRepStudio.exe"), "--verify"], check=True, timeout=150)
    shutil.copyfile(ROOT / "docs/桌面工作台.md", dest / "BRepStudio/使用说明.txt")
    print(dest / "BRepStudio/BRepStudio.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer-only", action="store_true")
    parser.add_argument("--dest", type=Path, default=OUT)
    options = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    renderer = build_renderer()
    if not options.renderer_only:
        package(renderer, options.dest.resolve())
