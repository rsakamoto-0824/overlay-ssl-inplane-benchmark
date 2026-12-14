"""アプリ全体で使う定数と、画面から受け取る実行設定。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---- 入力テーブル（Overlay計測ルールの標準項目） ----
REQUIRED_COLUMNS = [
    "Wafer", "DateTime", "shotNo", "Direction", "Xmm", "Ymm",
    "markNo", "markXmm", "markYmm", "measX", "measY", "StsX", "StsY",
]
OPTIONAL_COLUMNS = ["Radius", "Lot"]
STATUS_VALID = 0

# ---- 座標と単位 ----
WAFER_RADIUS_LIMIT_MM = 150.0       # r < 150 mm のみ有効
COORD_SCALE_MM = 150.0              # 座標を -1..1 程度にそろえる
RADIUS_CHECK_TOLERANCE_MM = 1e-3    # 入力Radiusと計算値の許容差
COORD_ROUND_DECIMALS = 3            # Shot・Mark位置を同一とみなす丸め桁（mm）

# ---- 前処理の既定値 ----
DEFAULT_OUTLIER_METHOD = "neighbor_median"   # none / raw_mad / neighbor_median
DEFAULT_OUTLIER_Z = 4.0
DEFAULT_ABS_LIMIT_NM = 0.0          # 0 は無効
DEFAULT_MIN_VALID_RATIO = 0.5       # 有効点がこれ未満のWaferは除外
MAD_TO_SIGMA = 1.4826
OUTLIER_METHODS = ("none", "raw_mad", "neighbor_median")
OUTLIER_NEIGHBOR_SHOTS = 8          # 近傍Shot中央値に使うShot数
OUTLIER_EDGE_ZONE_MM = 125.0        # これより外側は外周として別にばらつきを見積もる（外周の巻き上がりを外れ値と誤判定しないため）

# ---- 学習・評価の既定値 ----
REPRESENTATIONS = {
    "mark": "① Mark座標＋計測値",
    "shot6": "② Shot中心＋線形補正6パラ",
    "shotch": "③ Shot中心＋Mark別チャネル",
}
MODELS = {"point_transformer": "Point Transformer", "unet": "U-Net"}
MASK_MODES = {"shot": "Shotを隠す", "mark": "Markを隠す"}
SHOT_PARAM_NAMES = ["Tx", "Ty", "Mx", "My", "Rx", "Ry"]

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8765
ODBC_ENV_VAR = "OVL_ODBC_CONN"      # 接続文字列は環境変数から読む


@dataclass
class PreprocessSettings:
    outlier_method: str = DEFAULT_OUTLIER_METHOD
    outlier_z: float = DEFAULT_OUTLIER_Z
    abs_limit_nm: float = DEFAULT_ABS_LIMIT_NM
    min_valid_ratio: float = DEFAULT_MIN_VALID_RATIO


@dataclass
class SplitSettings:
    unit: str = "wafer"             # wafer / lot / time
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    seed: int = 0


@dataclass
class TrainSettings:
    epochs: int = 200
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 30              # 検証RMSEが改善しないエポック数で打ち切り
    hidden_dim: int = 64
    pt_neighbors: int = 16          # Point Transformer の近傍点数
    pt_blocks: int = 4
    unet_depth: int = 2
    unet_base_channels: int = 32    # U-Net 1段目のチャネル数（段ごとに2倍）
    mask_ratio: float = 0.3         # 隠す割合（Shot または Mark）
    eval_repeats: int = 5           # テストWaferごとの隠し方の数
    seed: int = 0


@dataclass
class ExperimentSettings:
    representations: list[str] = field(default_factory=lambda: list(REPRESENTATIONS))
    models: list[str] = field(default_factory=lambda: list(MODELS))
    mask_modes: list[str] = field(default_factory=lambda: ["shot"])
    scan_options: list[bool] = field(default_factory=lambda: [False])
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    train: TrainSettings = field(default_factory=TrainSettings)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentSettings":
        raw = dict(raw or {})
        return cls(
            representations=list(raw.get("representations", list(REPRESENTATIONS))),
            models=list(raw.get("models", list(MODELS))),
            mask_modes=list(raw.get("mask_modes", ["shot"])),
            scan_options=[bool(v) for v in raw.get("scan_options", [False])],
            preprocess=PreprocessSettings(**raw.get("preprocess", {})),
            split=SplitSettings(**raw.get("split", {})),
            train=TrainSettings(**raw.get("train", {})),
        )

    def validate(self) -> None:
        _check_subset("representations", self.representations, REPRESENTATIONS)
        _check_subset("models", self.models, MODELS)
        _check_subset("mask_modes", self.mask_modes, MASK_MODES)
        if not self.scan_options:
            raise ValueError("スキャン方向の有無を1つ以上選んでください。")
        if self.preprocess.outlier_method not in OUTLIER_METHODS:
            raise ValueError(f"異常値の方法が不正です: {self.preprocess.outlier_method}")
        if self.preprocess.outlier_z <= 0:
            raise ValueError("異常値のしきい値は正の値にしてください。")
        if self.split.unit not in ("wafer", "lot", "time"):
            raise ValueError(f"分割単位が不正です: {self.split.unit}")
        s = self.split
        if not (0 < s.train_ratio < 1 and 0 <= s.val_ratio < 1 and s.train_ratio + s.val_ratio < 1):
            raise ValueError("学習・検証の割合は合計1未満の正の値にしてください（残りがテスト）。")
        t = self.train
        if not (0 < t.mask_ratio < 1):
            raise ValueError("隠す割合は0より大きく1未満にしてください。")
        if t.epochs < 1 or t.batch_size < 1 or t.hidden_dim < 8 or t.unet_base_channels < 8 or t.eval_repeats < 1:
            raise ValueError("エポック数・バッチサイズ・評価回数は1以上、隠れ次元とU-Netチャネル数は8以上にしてください。")
        if t.learning_rate <= 0:
            raise ValueError("学習率は正の値にしてください。")


def _check_subset(name: str, values: list, allowed: dict) -> None:
    if not values:
        raise ValueError(f"{name} を1つ以上選んでください。")
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(f"{name} に不明な値があります: {unknown}")
