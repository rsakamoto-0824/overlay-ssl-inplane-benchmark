@echo off
rem Tauri 版を使わない場合の起動方法：計算サーバーを起動し、既定のブラウザで画面を開く
chcp 65001 > nul
cd /d %~dp0
if not exist ".venv\Scripts\python.exe" (
  echo .venv が見つかりません。README の「Windows での準備」を先に行ってください。
  pause
  exit /b 1
)
set PYTHONPATH=%~dp0src
".venv\Scripts\python.exe" -m ovl_ssl.server --open
pause
