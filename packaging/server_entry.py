"""配布版（PyInstaller）の入口。窓のない実行ファイルなので、記録はファイルに残す。"""

from __future__ import annotations

import multiprocessing
import sys

from ovl_ssl.config import RESULTS_DIR
from ovl_ssl.server import main

LOG_NAME = "server.log"


def redirect_output() -> None:
    """コンソールがないと標準出力が無く、ライブラリの記録が書けずに止まるため、ログファイルへ向ける。"""
    folder = RESULTS_DIR.parent
    folder.mkdir(parents=True, exist_ok=True)
    log = open(folder / LOG_NAME, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.stdout is None or sys.stderr is None:
        redirect_output()
    main()
