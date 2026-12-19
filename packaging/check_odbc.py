"""ODBC の確認：SQL Server に模擬データの表を作り、アプリと同じ関数で SQL を実行して読み込む（Windows の自動確認用）。

環境変数 OVL_ODBC_CONN に、確認用の SQL Server の接続文字列を設定して実行する。確認用の表 ovl_check を作り直すので、
実際のデータがあるデータベースでは実行しないこと。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pyodbc

from ovl_ssl import demo_data, io_loader
from ovl_ssl.config import ODBC_ENV_VAR, REQUIRED_COLUMNS, PreprocessSettings
from ovl_ssl.preprocess import preprocess

TYPES = {"Wafer": "nvarchar(50)", "DateTime": "datetime2", "shotNo": "int", "Direction": "int", "markNo": "int",
         "StsX": "int", "StsY": "int"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    table = demo_data.generate_production(3, seed=0)[REQUIRED_COLUMNS]
    with pyodbc.connect(os.environ[ODBC_ENV_VAR], autocommit=True) as connection:
        cursor = connection.cursor()
        cursor.execute("DROP TABLE IF EXISTS ovl_check")
        cursor.execute("CREATE TABLE ovl_check (" + ", ".join(f"[{c}] {TYPES.get(c, 'float')}" for c in REQUIRED_COLUMNS) + ")")
        cursor.fast_executemany = True
        rows = [[v.item() if isinstance(v, np.generic) else v for v in row] for row in table.itertuples(index=False)]
        cursor.executemany(f"INSERT INTO ovl_check VALUES ({', '.join('?' * len(REQUIRED_COLUMNS))})", rows)
    loaded = io_loader.load_odbc("SELECT * FROM ovl_check")
    assert len(loaded) == len(table)
    expected, actual = (preprocess(t, PreprocessSettings()) for t in (io_loader.normalize_table(table), loaded))
    np.testing.assert_allclose(actual.values, expected.values)
    print(f"ODBC で {len(loaded)} 行を読み、Excel 等と同じ前処理の結果になりました。")


if __name__ == "__main__":
    main()
