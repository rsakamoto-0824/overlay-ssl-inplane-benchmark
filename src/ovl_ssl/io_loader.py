"""入力データの読み込み（Excel と ODBC 経由の SQL 取得結果）。"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd

from .config import ODBC_ENV_VAR, OPTIONAL_COLUMNS, REQUIRED_COLUMNS

INTEGER_COLUMNS = ["shotNo", "Direction", "markNo", "StsX", "StsY"]
FLOAT_COLUMNS = ["Xmm", "Ymm", "markXmm", "markYmm", "measX", "measY", "Radius"]
ODBC_TIMEOUT_SEC = 60


def load_excel(source: str | Path | bytes, sheet: str | int = 0) -> pd.DataFrame:
    """Excel（.xlsx）を読み、標準項目に整える。"""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    elif not Path(source).exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {source}")
    raw = pd.read_excel(source, sheet_name=sheet)
    return normalize_table(raw)


def load_odbc(sql: str, connection_string: str | None = None) -> pd.DataFrame:
    """ODBC（SQL Server など）で SQL を実行し、結果を標準項目に整える。

    接続文字列はソースに書かず、環境変数 OVL_ODBC_CONN から読む。
    """
    if not sql or not sql.strip():
        raise ValueError("SQL が空です。")
    conn_str = connection_string or os.environ.get(ODBC_ENV_VAR, "")
    if not conn_str:
        raise ValueError(f"環境変数 {ODBC_ENV_VAR} に ODBC 接続文字列を設定してください。")
    import pyodbc  # Windows では ODBC Driver for SQL Server が必要

    with pyodbc.connect(conn_str, timeout=ODBC_TIMEOUT_SEC) as conn:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [c[0] for c in cursor.description]
        rows = cursor.fetchall()
    raw = pd.DataFrame.from_records([tuple(r) for r in rows], columns=columns)
    return normalize_table(raw)


def normalize_table(raw: pd.DataFrame) -> pd.DataFrame:
    """必須項目の確認と型変換。項目名は大文字・小文字を区別する。"""
    if raw.empty:
        raise ValueError("データが0行です。")
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"必須の項目がありません: {missing}（項目名は大文字・小文字を区別します）")
    keep = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in raw.columns]
    table = raw[keep].copy()
    table["Wafer"] = table["Wafer"].astype(str).str.strip()
    table["DateTime"] = pd.to_datetime(table["DateTime"], errors="coerce")
    if "Lot" in table.columns:
        table["Lot"] = table["Lot"].astype(str).str.strip()
    for col in FLOAT_COLUMNS:
        if col in table.columns:
            table[col] = pd.to_numeric(table[col], errors="coerce")
    for col in INTEGER_COLUMNS:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    bad_coord = table[["Xmm", "Ymm", "markXmm", "markYmm"]].isna().any(axis=1)
    if bad_coord.all():
        raise ValueError("座標（Xmm, Ymm, markXmm, markYmm）が数値として読めません。")
    table = table.loc[~bad_coord].reset_index(drop=True)
    table.attrs["dropped_bad_coordinate_rows"] = int(bad_coord.sum())
    return table
