"""Windows desktop entry point for B-Rep Studio."""
import sys
from pathlib import Path


def main():
    if sys.argv[1:2] == ["--worker"]:
        from src.desktop.engine import worker
        return worker(*sys.argv[2:])
    from PySide6.QtWidgets import QApplication, QPlainTextEdit
    from PySide6.QtGui import QIcon, QFont
    verify = sys.argv[1:] == ["--verify"]
    app = QApplication([sys.argv[0], "-platform", "offscreen"] if verify else sys.argv[:1])
    app.setApplicationName("BRepStudio")
    app.setOrganizationName("BRepStudio")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "src/desktop/mark.svg")))
    try:
        from src.desktop.window import Studio
        window = Studio()
        window.show()
        window.start(sys.argv[1:])
    except Exception:
        import traceback
        if verify:
            return 2
        error = QPlainTextEdit()
        error.setReadOnly(True)
        error.setPlainText("无法初始化工作台。请检查运行库。\n\n" + traceback.format_exc())
        if "window" in locals():
            window.setCentralWidget(error)
        else:
            error.setWindowTitle("B-Rep Studio  ·  启动诊断")
            error.resize(700, 420)
            error.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
