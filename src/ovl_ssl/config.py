"""アプリ全体で使う定数と、画面から受け取る実行設定。"""

from __future__ import annotations

import os
import sys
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
    "auto": "モデルごとの標準（U-Net・MAE は③、PointMAE・Point Transformer は①）",
    "mark": "① Mark座標＋計測値",
    "shot6": "② Shot中心＋線形補正6パラ",
    "shotch": "③ Shot中心＋Mark別チャネル",
}
MODELS = {
    "unet": "U-Net",
    "mae": "MAE（Masked Autoencoder）",
    "pointmae": "PointMAE",
    "point_transformer": "Point Transformer",
}
MODEL_SHORT_NAMES = {**MODELS, "mae": "MAE"}      # グラフの中の名前
# 画像（格子）を前提にするモデルは Shot＝1画素（パッチ）、点群を前提にするモデルは Mark＝1点が元の論文に近い
STANDARD_REPRESENTATION = {"unet": "shotch", "mae": "shotch", "pointmae": "mark", "point_transformer": "mark"}
MASK_MODES = {
    "shot": "Shotをランダムに隠す",
    "plan": "計測Shotを固定（全Wafer同じ計測計画）",
    "mark": "Markをランダムに隠す",
}
REGIMES = {"pretrain": "自己教師あり事前学習＋回帰", "scratch": "事前学習なし（回帰だけ、合計のエポックは同じ）"}
NORMALIZATIONS = {
    "global": "全体の平均・標準偏差（X・Y 別）",
    "position_mean": "位置ごとの平均を引き、全体の標準偏差で割る",
    "position": "位置ごとの平均・標準偏差",
    "wafer": "Wafer ごとの平均・標準偏差（計測した点だけから計算）",
}
NORMALIZATION_SHORT_NAMES = {"global": "全体", "position_mean": "位置平均", "position": "位置平均・σ", "wafer": "Wafer別"}
DEVICES = {"auto": "自動（GPU があれば使う）", "cpu": "CPU だけ"}
MIN_CURVE_WAFERS = 4                # データ量の評価で試せる最少の学習Wafer数
SHOT_PARAM_NAMES = ["Tx", "Ty", "Mx", "My", "Rx", "Ry"]

# ---- 基準（ベンチマーク）と参考のガウス過程回帰 ----
GPR_BENCHMARK = "gpr_interaction"
GPR_VARIANTS = {
    "gpr_interaction": "加法GPR＋交互作用（Scan×Mark）",
    "gpr_additive": "加法GPR（交互作用なし）",
    "gpr_interaction_mean": "加法GPR＋交互作用（平均を差し引き）",
}
# 「平均を差し引き」：学習 Wafer の平均の面内傾向を引いてから当てはめ、最後に足し戻す（ほかの Wafer の情報を少し使う GPR）
ENSEMBLES = {
    "ens_nn": "アンサンブル（学習手法）",
    "ens_weighted": "アンサンブル（GPR＋学習）",
}
# ens_weighted の重みは検証 Wafer で決める。学習に使う Wafer から平均を引く GPR も候補に入れる
ENSEMBLE_GPR_MEMBERS = ("gpr_interaction", "gpr_interaction_mean")
GPR_KERNELS = {"matern52": "Matérn 5/2", "matern32": "Matérn 3/2", "rbf": "ガウス（RBF）"}

# ---- 保存先 ----
# 実行ファイル版（PyInstaller）はインストール先に書き込めないことがあるので、ドキュメントフォルダに保存する
IS_FROZEN = bool(getattr(sys, "frozen", False))
PROJECT_DIR = Path(getattr(sys, "_MEIPASS", "")) if IS_FROZEN else Path(__file__).resolve().parents[2]
RESULTS_ENV_VAR = "OVL_RESULTS_DIR"
APP_FOLDER_NAME = "OverlaySSLBenchmark"


def _default_results_dir() -> Path:
    if os.environ.get(RESULTS_ENV_VAR):
        return Path(os.environ[RESULTS_ENV_VAR])
    return Path.home() / "Documents" / APP_FOLDER_NAME / "results" if IS_FROZEN else PROJECT_DIR / "results"


RESULTS_DIR = _default_results_dir()
WEB_DIR = PROJECT_DIR / "web"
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
class GprSettings:
    variants: list[str] = field(default_factory=lambda: list(GPR_VARIANTS))
    kernel: str = "matern52"
    use_radius: bool = True         # 説明変数に半径を加える（LUCAS の「X,Y,半径」）
    restarts: int = 0               # 初期値を変えた最適化のやり直し回数（0 = LUCAS と同じ1回だけ）
    noise_floor_ratio: float = 1e-2  # ノイズσの下限（見えている点の標準偏差に対する倍率）


@dataclass
class TrainSettings:
    # 1段目：自己教師あり事前学習（隠した計測値の復元）
    pretrain_epochs: int = 400
    pretrain_learning_rate: float = 1e-3
    pretrain_mask_ratio: float = 0.6
    # 2段目：回帰（計測した Shot から、計測していない Shot の値を推定）
    epochs: int = 300
    learning_rate: float = 3e-4     # 事前学習の重みを壊さないよう小さくする
    # 回帰の最大エポックと同じ＝打ち切らない。学習率は最後に向けて下げるので、途中で打ち切ると
    # 事前学習のあとの改善（学習率が下がってから出る）を取りこぼす
    patience: int = 300
    finetune_fraction: float = 1.0  # 回帰の学習に使う学習Waferの割合
    vary_ratio: bool = True         # 学習のたびに隠す割合を変え、1回の学習で複数の計測点数に対応させる
    # 共通
    device: str = "auto"            # 学習に使う計算装置（DEVICES）
    epoch_wafers: int = 200         # 1エポックで使うWaferの上限。Waferが多くても計算時間が延び続けないようにする
    batch_size: int = 8
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    mix_strength: float = 1.0       # 水増しの強さ（別の2枚の差を最大で何倍足すか。0 = 使わない）
    mask_ratio: float = 0.7         # 隠す（計測しない）割合。主な比較に使う
    sweep_ratios: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7, 0.85])  # 計測点数を変えた比較
    plan_shots: list[int] = field(default_factory=list)   # 計測計画を shotNo で指定（空なら均等に配置）
    eval_repeats: int = 3           # テストWaferごとの隠し方の数
    n_seeds: int = 1                # 乱数の種を変えた学習の繰り返し
    seed: int = 0
    curve_counts: list[int] = field(default_factory=list)   # データ量の評価で試す学習Waferの枚数（空なら評価しない）
    # U-Net
    unet_depth: int = 2
    unet_base_channels: int = 64    # 1段目のチャネル数（段ごとに2倍）
    # MAE
    mae_dim: int = 192
    mae_depth: int = 4
    mae_heads: int = 6
    mae_decoder_dim: int = 96
    mae_decoder_depth: int = 2
    # PointMAE
    pmae_groups: int = 96           # 点のグループ（パッチ）の数
    pmae_group_size: int = 8        # 1グループの点数（大きいと隠した Shot の隣が必ず入り、隠す意味が薄れる）
    pmae_dim: int = 192
    pmae_depth: int = 4
    pmae_heads: int = 6
    pmae_decoder_depth: int = 2
    # Point Transformer
    hidden_dim: int = 64
    pt_neighbors: int = 16
    pt_blocks: int = 4


@dataclass
class ExperimentSettings:
    representations: list[str] = field(default_factory=lambda: ["auto"])
    models: list[str] = field(default_factory=lambda: ["unet", "mae", "pointmae"])
    mask_modes: list[str] = field(default_factory=lambda: ["shot"])
    scan_options: list[bool] = field(default_factory=lambda: [True])
    regimes: list[str] = field(default_factory=lambda: ["pretrain"])
    normalizations: list[str] = field(default_factory=lambda: ["global"])     # 学習手法の入力の標準化
    ensembles: list[str] = field(default_factory=lambda: list(ENSEMBLES))     # 空ならアンサンブルを計算しない
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    gpr: GprSettings = field(default_factory=GprSettings)
    train: TrainSettings = field(default_factory=TrainSettings)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentSettings":
        raw = dict(raw or {})
        default = cls()
        return cls(
            representations=list(raw.get("representations", default.representations)),
            models=list(raw.get("models", default.models)),
            mask_modes=list(raw.get("mask_modes", default.mask_modes)),
            scan_options=[bool(v) for v in raw.get("scan_options", default.scan_options)],
            regimes=list(raw.get("regimes", default.regimes)),
            normalizations=list(raw.get("normalizations", default.normalizations)),
            ensembles=list(raw.get("ensembles", default.ensembles)),
            preprocess=PreprocessSettings(**raw.get("preprocess", {})),
            split=SplitSettings(**raw.get("split", {})),
            gpr=GprSettings(**raw.get("gpr", {})),
            train=TrainSettings(**raw.get("train", {})),
        )

    def all_ratios(self) -> list[float]:
        """評価する「隠す割合」。主な比較の割合を必ず含める。"""
        return sorted({round(float(r), 4) for r in [*self.train.sweep_ratios, self.train.mask_ratio]})

    def validate(self) -> None:
        _check_subset("入力パターン", self.representations, REPRESENTATIONS)
        _check_subset("モデル", self.models, MODELS)
        _check_subset("隠し方", self.mask_modes, MASK_MODES)
        _check_subset("学習の進め方", self.regimes, REGIMES)
        _check_subset("ガウス過程回帰", self.gpr.variants, GPR_VARIANTS)
        _check_subset("標準化の方法", self.normalizations, NORMALIZATIONS)
        if self.ensembles:
            _check_subset("アンサンブル", self.ensembles, ENSEMBLES)
        if GPR_BENCHMARK not in self.gpr.variants:
            raise ValueError("基準の「加法GPR＋交互作用」は外せません。")
        if not self.scan_options:
            raise ValueError("スキャン方向の有無を1つ以上選んでください。")
        if self.preprocess.outlier_method not in OUTLIER_METHODS:
            raise ValueError(f"異常値の方法が不正です: {self.preprocess.outlier_method}")
        if self.preprocess.outlier_z <= 0:
            raise ValueError("異常値のしきい値は正の値にしてください。")
        self._validate_split()
        self._validate_gpr()
        self._validate_train()

    def _validate_split(self) -> None:
        s = self.split
        if s.unit not in ("wafer", "lot", "time"):
            raise ValueError(f"分割単位が不正です: {s.unit}")
        if not (0 < s.train_ratio < 1 and 0 <= s.val_ratio < 1 and s.train_ratio + s.val_ratio < 1):
            raise ValueError("学習・検証の割合は合計1未満の正の値にしてください（残りがテスト）。")

    def _validate_gpr(self) -> None:
        g = self.gpr
        if g.kernel not in GPR_KERNELS:
            raise ValueError(f"ガウス過程回帰のカーネルが不正です: {g.kernel}")
        if not 0 <= g.restarts <= 20:
            raise ValueError("ガウス過程回帰のやり直し回数は0〜20にしてください。")
        if not 0 < g.noise_floor_ratio < 1:
            raise ValueError("ノイズの下限は0より大きく1未満にしてください。")

    def _validate_train(self) -> None:
        t = self.train
        for name, value in [("隠す割合", t.mask_ratio), ("事前学習で隠す割合", t.pretrain_mask_ratio),
                            *[("比較する隠す割合", r) for r in t.sweep_ratios]]:
            if not 0 < value < 1:
                raise ValueError(f"{name}は0より大きく1未満にしてください。")
        if any(n != int(n) or n < MIN_CURVE_WAFERS for n in t.curve_counts):
            raise ValueError(f"データ量の評価で試す枚数は{MIN_CURVE_WAFERS}以上の整数にしてください。")
        if not 0 < t.finetune_fraction <= 1:
            raise ValueError("回帰の学習に使うWaferの割合は0より大きく1以下にしてください。")
        if t.learning_rate <= 0 or t.pretrain_learning_rate <= 0:
            raise ValueError("学習率は正の値にしてください。")
        if t.weight_decay < 0 or t.mix_strength < 0:
            raise ValueError("重み減衰と水増しの強さは0以上にしてください。")
        if t.device not in DEVICES:
            raise ValueError(f"計算装置の指定が不正です: {t.device}")
        minimums = {
            "回帰の最大エポック": (t.epochs, 1), "事前学習のエポック": (t.pretrain_epochs, 0), "早期終了": (t.patience, 1),
            "1エポックの Wafer の上限": (t.epoch_wafers, 1), "バッチサイズ": (t.batch_size, 1), "ウォームアップ": (t.warmup_epochs, 0),
            "テストの隠し方の数": (t.eval_repeats, 1), "学習の繰り返し": (t.n_seeds, 1),
            "U-Net の段数": (t.unet_depth, 1), "U-Net のチャネル": (t.unet_base_channels, 8),
            "MAE の次元": (t.mae_dim, 8), "MAE の層数": (t.mae_depth, 1), "MAE デコーダの次元": (t.mae_decoder_dim, 8),
            "MAE デコーダの層数": (t.mae_decoder_depth, 1),
            "PointMAE のグループ数": (t.pmae_groups, 4), "PointMAE のグループの点数": (t.pmae_group_size, 2),
            "PointMAE の次元": (t.pmae_dim, 8), "PointMAE の層数": (t.pmae_depth, 1),
            "PointMAE デコーダの層数": (t.pmae_decoder_depth, 1),
            "Point Transformer の次元": (t.hidden_dim, 8), "Point Transformer の近傍点数": (t.pt_neighbors, 2),
            "Point Transformer のブロック数": (t.pt_blocks, 1),
        }
        for name, (value, minimum) in minimums.items():
            if value < minimum:
                raise ValueError(f"{name}は{minimum}以上にしてください。")
        for name, dim, heads in [("MAE", t.mae_dim, t.mae_heads), ("MAE デコーダ", t.mae_decoder_dim, t.mae_heads),
                                 ("PointMAE", t.pmae_dim, t.pmae_heads)]:
            if heads < 1 or dim % heads:
                raise ValueError(f"{name}の次元（{dim}）はヘッド数（{heads}）で割り切れる値にしてください。")
            if dim % 4:
                raise ValueError(f"{name}の次元（{dim}）は4の倍数にしてください（位置の埋め込みのため）。")
        if "pretrain" in self.regimes and t.pretrain_epochs < 1:
            raise ValueError("事前学習ありを選ぶときは、事前学習のエポックを1以上にしてください。")


def _check_subset(name: str, values: list, allowed: dict) -> None:
    if not values:
        raise ValueError(f"{name}を1つ以上選んでください。")
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(f"{name}に不明な値があります: {unknown}")
