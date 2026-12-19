# PyInstaller の設定：計算サーバーと画面を1つのフォルダにまとめる（Python の導入が不要になる）
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent

analysis = Analysis(
    [str(ROOT / "packaging" / "server_entry.py")],
    pathex=[str(ROOT / "src")],
    datas=[(str(ROOT / "web"), "web")],
    hiddenimports=[*collect_submodules("uvicorn"), "pyodbc", "openpyxl"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "tensorboard"],
)
executable = EXE(PYZ(analysis.pure), analysis.scripts, exclude_binaries=True, name="ovl-ssl-server", console=False)
COLLECT(executable, analysis.binaries, analysis.datas, name="ovl-ssl-server")
