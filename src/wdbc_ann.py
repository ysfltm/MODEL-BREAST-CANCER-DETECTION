"""Reusable building blocks for the WDBC breast-cancer ANN + Taguchi study.

The file is organised in ``# %% [section] <name>`` blocks. ``tools/build_notebook.py`` copies
each block into the Colab notebook, so this module is the single source of truth for the code.
"""

# %% [section] setup
from __future__ import annotations

import hashlib
import json
import urllib.request
import warnings
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC
from torch import nn

SEED = 42

# %% [section] data
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
)
DATA_SHA256 = "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"

BASE_FEATURES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]
FEATURES = [f"{name}_{stat}" for stat in ("mean", "se", "worst") for name in BASE_FEATURES]


def locate_dataset(candidates: tuple[str, ...] = ("wdbc.data", "data/wdbc.data")) -> Path:
    """Return the first local copy of ``wdbc.data``, downloading it from UCI if there is none."""
    for candidate in candidates:
        if Path(candidate).is_file():
            return Path(candidate)
    target = Path(candidates[0])
    print(f"No local wdbc.data found, downloading it from {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, target)
    return target


def load_wdbc(path: str | Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load WDBC and return ``(X, y, patient_id)`` with malignant encoded as 1.

    The ID is returned separately so that it can never be used as an input feature.
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        warnings.warn("wdbc.data differs from the UCI original; results may change.", stacklevel=2)
    frame = pd.read_csv(path, header=None, names=["id", "diagnosis", *FEATURES])
    if not set(frame["diagnosis"]) <= {"B", "M"}:
        raise ValueError("The diagnosis column must only contain 'B' and 'M'.")
    y = (frame["diagnosis"] == "M").astype(int).rename("malignant")
    return frame[FEATURES].astype(float), y, frame["id"]


def audit_dataset(X: pd.DataFrame, y: pd.Series, patient_id: pd.Series) -> pd.Series:
    """Summarise the properties that drive the preprocessing decisions."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    fence = 1.5 * (q3 - q1)
    has_outlier = (X.lt(q1 - fence) | X.gt(q3 + fence)).any(axis=1)
    has_zero = (X == 0).any(axis=1)
    corr = X.corr().abs().to_numpy()[np.triu_indices(X.shape[1], k=1)]
    return pd.Series(
        {
            "observations": len(X),
            "features": X.shape[1],
            "missing values": int(X.isna().sum().sum()),
            "duplicated feature rows": int(X.duplicated().sum()),
            "duplicated patient ids": int(patient_id.duplicated().sum()),
            "benign / malignant": f"{(y == 0).sum()} / {(y == 1).sum()}",
            "malignant share": f"{y.mean():.1%}",
            "ratio of largest to smallest feature maximum": f"{X.max().max() / X.max().min():,.0f}",
            "features with skewness > 1": int((X.skew() > 1).sum()),
            "benign rows with an IQR outlier": f"{has_outlier[y == 0].mean():.1%}",
            "malignant rows with an IQR outlier": f"{has_outlier[y == 1].mean():.1%}",
            "rows with zero concavity (malignant)": f"{has_zero.sum()} ({y[has_zero].sum()})",
            "feature pairs with |r| > 0.9": f"{(corr > 0.9).sum()} of {len(corr)}",
        },
        name="value",
    )


# %% [section] model
SCALERS = {
    "none": FunctionTransformer,
    "minmax": lambda: MinMaxScaler(feature_range=(-1, 1)),
    "standard": StandardScaler,
    "robust": RobustScaler,
    # Standardising first matters: some features are ~0.01, and Yeo-Johnson then fits
    # degenerate exponents (lambda below -200).
    "power": lambda: make_pipeline(StandardScaler(), PowerTransformer(method="yeo-johnson")),
}
ACTIVATIONS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}
STOP_FRACTION = 0.15  # share of the training rows reserved for early stopping


@dataclass(frozen=True)
class AnnConfig:
    """Everything that defines one ANN and its training procedure."""

    hidden: tuple[int, ...] = (15,)
    activation: str = "sigmoid"
    scaler: str = "minmax"
    optimizer: str = "sgd"
    lr: float = 0.1
    batch_size: int = 32
    dropout: float = 0.0
    weight_decay: float = 0.0
    max_epochs: int = 200
    patience: int = 20


# The article's IANN: one hidden layer, 15 sigmoid neurons, gradient descent, no regulariser
# other than early stopping. Inputs are mapped to [-1, 1], as MATLAB's patternnet does by default.
ARTICLE_CONFIG = AnnConfig()


class StackedMLP(nn.Module):
    """K independent networks with the same architecture, evaluated in a single pass.

    Every weight tensor has shape ``(K, inputs, outputs)``. Slice ``k`` is an ordinary MLP that
    never interacts with the others; stacking only avoids K separate (slow) training loops.
    """

    def __init__(self, n_inputs: int, cfg: AnnConfig, generators: list[torch.Generator]):
        super().__init__()
        self.activation = ACTIVATIONS[cfg.activation]
        self.dropout = cfg.dropout
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        widths = [n_inputs, *cfg.hidden, 1]
        for depth, (fan_in, fan_out) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            is_relu_layer = cfg.activation == "relu" and depth < len(cfg.hidden)
            # He initialisation for ReLU layers, Glorot for all the others.
            std = (2 / fan_in) ** 0.5 if is_relu_layer else (2 / (fan_in + fan_out)) ** 0.5
            initial = [
                std * torch.randn(fan_in, fan_out, generator=g, dtype=torch.float64)
                for g in generators
            ]
            self.weights.append(nn.Parameter(torch.stack(initial)))
            self.biases.append(
                nn.Parameter(torch.zeros(len(generators), 1, fan_out, dtype=torch.float64))
            )

    def forward(self, x: torch.Tensor, masks: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Map inputs ``(K, rows, features)`` to logits ``(K, rows)``."""
        for depth, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = torch.baddbmm(bias, x, weight)
            if depth < len(self.weights) - 1:
                x = self.activation(x)
                if masks is not None:
                    x = x * masks[depth] / (1 - self.dropout)
        return x.squeeze(2)


@dataclass
class FittedAnns:
    """K trained networks, each bundled with the scaler fitted on its own training rows."""

    cfg: AnnConfig
    scalers: list
    network: StackedMLP
    histories: list[pd.DataFrame]
    best_epochs: list[int]

    def member_proba(self, X: np.ndarray) -> np.ndarray:
        """Malignancy probabilities of every member, shape ``(K, rows)``."""
        X = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X).all():
            # A NaN probability would fail every "p >= threshold" test and so read as benign.
            raise ValueError("X contains missing or infinite values.")
        inputs = torch.as_tensor(np.stack([scaler.transform(X) for scaler in self.scalers]))
        with torch.no_grad():
            return torch.sigmoid(self.network(inputs)).numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average malignancy probability of the members (the ensemble prediction)."""
        return self.member_proba(X).mean(axis=0)


@lru_cache(maxsize=64)
def _fit_scaler(name: str, shape: tuple[int, int], raw: bytes):
    """Fit a scaler; memoised because Taguchi runs share training rows and Yeo-Johnson is slow."""
    return SCALERS[name]().fit(np.frombuffer(raw).reshape(shape))


def fit_anns(
    X: np.ndarray, y: np.ndarray, cfg: AnnConfig, jobs: list[tuple[np.ndarray, int]]
) -> FittedAnns:
    """Train one network per ``(training rows, seed)`` job.

    Each job splits its rows 85/15 (stratified): the 85% fits the scaler and the weights, the
    15% decides when to stop. The seed controls that split, the initial weights, the batch
    order and dropout, so a job's result does not depend on the other jobs.
    """
    torch.set_num_threads(1)
    X = np.asarray(X, dtype=np.float64)  # _fit_scaler reads the raw bytes as float64
    generators = [torch.Generator().manual_seed(seed) for _, seed in jobs]
    # Stacking needs equal sizes. Fold sizes differ by at most one row, which is left out.
    n_rows = min(len(rows) for rows, _ in jobs)
    n_stop = round(STOP_FRACTION * n_rows)
    scalers, parts = [], {"x_fit": [], "t_fit": [], "x_stop": [], "t_stop": []}
    for rows, seed in jobs:
        fit, stop = train_test_split(
            rows,
            train_size=n_rows - n_stop,
            test_size=n_stop,
            stratify=y[rows],
            random_state=seed,
        )
        scaler = _fit_scaler(cfg.scaler, X[fit].shape, X[fit].tobytes())
        scalers.append(scaler)
        parts["x_fit"].append(scaler.transform(X[fit]))
        parts["x_stop"].append(scaler.transform(X[stop]))
        parts["t_fit"].append(y[fit])
        parts["t_stop"].append(y[stop])
    data = {
        name: torch.as_tensor(np.stack(arrays), dtype=torch.float64)
        for name, arrays in parts.items()
    }

    network = StackedMLP(X.shape[1], cfg, generators)
    histories, best_epochs = _train(network, cfg, generators, data)
    return FittedAnns(cfg, scalers, network, histories, best_epochs)


def _make_optimizer(network: nn.Module, cfg: AnnConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            network.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True
        )
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            network.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay, fused=True
        )
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def _dropout_masks(
    cfg: AnnConfig, n_rows: int, generators: list[torch.Generator]
) -> list[torch.Tensor] | None:
    """Draw one epoch of keep/drop masks per hidden layer, shape ``(K, rows, units)``."""
    if cfg.dropout == 0:
        return None
    return [
        torch.stack([torch.rand(n_rows, units, generator=g) >= cfg.dropout for g in generators])
        for units in cfg.hidden
    ]


def _train(
    network: StackedMLP,
    cfg: AnnConfig,
    generators: list[torch.Generator],
    data: dict[str, torch.Tensor],
) -> tuple[list[pd.DataFrame], list[int]]:
    """Mini-batch training with per-network early stopping; restores the best weights."""
    optimizer = _make_optimizer(network, cfg)
    n_nets, n_fit = data["t_fit"].shape
    net_index = torch.arange(n_nets).unsqueeze(1)

    def losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Mean binary cross-entropy of each network."""
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return bce.mean(dim=1)

    best_loss = torch.full((n_nets,), torch.inf, dtype=torch.float64)
    best_epoch = torch.zeros(n_nets, dtype=torch.long)
    best_state = [p.detach().clone() for p in network.parameters()]
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        order = torch.stack([torch.randperm(n_fit, generator=g) for g in generators])
        inputs, targets = data["x_fit"][net_index, order], data["t_fit"][net_index, order]
        epoch_masks = _dropout_masks(cfg, n_fit, generators)
        running = torch.zeros(n_nets, dtype=torch.float64)
        for start in range(0, n_fit, cfg.batch_size):
            window = slice(start, start + cfg.batch_size)
            masks = [mask[:, window] for mask in epoch_masks] if epoch_masks else None
            optimizer.zero_grad()
            loss = losses(network(inputs[:, window], masks), targets[:, window])
            # Summing keeps the gradients independent: network k only appears in term k.
            loss.sum().backward()
            optimizer.step()
            running += loss.detach() * targets[:, window].shape[1]
        with torch.no_grad():
            stop_loss = losses(network(data["x_stop"]), data["t_stop"])
        history.append(torch.stack([running / n_fit, stop_loss]))

        still_training = epoch - best_epoch <= cfg.patience
        improved = still_training & (stop_loss < best_loss)
        best_loss = torch.where(improved, stop_loss, best_loss)
        best_epoch[improved] = epoch
        for best, current in zip(best_state, network.parameters(), strict=True):
            best[improved] = current.detach()[improved]
        if (epoch - best_epoch >= cfg.patience).all():
            break
    if (best_epoch == 0).any():
        raise RuntimeError(f"Training diverged for {cfg}")
    with torch.no_grad():
        for parameter, best in zip(network.parameters(), best_state, strict=True):
            parameter.copy_(best)

    curves = torch.stack(history).numpy()  # (epochs, 2, K)
    histories = [
        pd.DataFrame(curves[: stop + cfg.patience, :, k], columns=["train_loss", "stop_loss"])
        for k, stop in enumerate(best_epoch.tolist())
    ]
    return histories, best_epoch.tolist()


def fit_ensemble(X: np.ndarray, y: np.ndarray, cfg: AnnConfig, seeds: range) -> FittedAnns:
    """Train copies of ``cfg`` on all rows that differ only in their random seed."""
    return fit_anns(X, y, cfg, [(np.arange(len(y)), seed) for seed in seeds])


# %% [section] evaluation
def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute every metric required by the guideline. Malignant is the positive class."""
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion such as accuracy or recall."""
    if total == 0:  # e.g. the precision of a model that never predicts "malignant"
        return float("nan"), float("nan")
    result = stats.binomtest(int(successes), int(total)).proportion_ci(confidence, method="wilson")
    return float(result.low), float(result.high)


def bootstrap_auc_interval(
    y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> tuple[float, float]:
    """Stratified percentile bootstrap interval for the ROC-AUC."""
    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(n_boot):
        sample = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        values.append(roc_auc_score(y[sample], p[sample]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def make_splits(y: np.ndarray, n_folds: int, repeat_seeds: list[int]) -> list[dict]:
    """Create repeated stratified folds, one full partition per repeat seed."""
    placeholder = np.zeros(len(y))
    return [
        {"repeat": repeat, "fold": fold, "train": train, "test": test}
        for repeat, split_seed in enumerate(repeat_seeds)
        for fold, (train, test) in enumerate(
            StratifiedKFold(n_folds, shuffle=True, random_state=split_seed).split(placeholder, y)
        )
    ]


def cross_validate_ann(
    X: np.ndarray, y: np.ndarray, configs: dict[object, AnnConfig], splits: list[dict], seeds: range
) -> pd.DataFrame:
    """Train every config on every split with every seed; return one row per training."""
    jobs = [(split, seed) for split in splits for seed in seeds]
    rows = []
    for name, cfg in configs.items():
        models = fit_anns(X, y, cfg, [(split["train"], seed) for split, seed in jobs])
        all_proba = models.member_proba(X)
        for (split, seed), proba, best_epoch in zip(
            jobs, all_proba, models.best_epochs, strict=True
        ):
            test = split["test"]
            rows.append(
                {
                    "config": name,
                    "repeat": split["repeat"],
                    "fold": split["fold"],
                    "seed": seed,
                    "best_epoch": best_epoch,
                    **_fold_scores(y, test, proba[test]),
                }
            )
    return pd.DataFrame(rows)


def _fold_scores(y: np.ndarray, test: np.ndarray, p: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y[test], p >= 0.5),
        "recall": recall_score(y[test], p >= 0.5),
        "log_loss": log_loss(y[test], p, labels=[0, 1]),
        "roc_auc": roc_auc_score(y[test], p),
        "test_index": test,
        "proba": p,
    }


def ensemble_scores(runs: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Score, per fold, the ensemble that averages the seeds trained on that fold."""
    rows = []
    for (config, repeat, fold), group in runs.groupby(["config", "repeat", "fold"], sort=False):
        test, p = group["test_index"].iloc[0], np.mean(group["proba"].tolist(), axis=0)
        rows.append({"config": config, "repeat": repeat, "fold": fold, **_fold_scores(y, test, p)})
    return pd.DataFrame(rows)


def loss_concentration(runs: pd.DataFrame, y: np.ndarray, top: int = 5) -> pd.DataFrame:
    """Show how much of each config's total log-loss comes from its ``top`` hardest patients."""
    rows = {}
    for config, group in runs.groupby("config", sort=False):
        patient_loss = np.zeros(len(y))
        for test, p in zip(group["test_index"], group["proba"], strict=True):
            p_true_class = np.where(y[test] == 1, p, 1 - p)
            patient_loss[test] -= np.log(np.clip(p_true_class, 1e-15, 1))
        hardest = np.argsort(patient_loss)[::-1][:top]
        rows[config] = {
            "median_fold_log_loss": group["log_loss"].median(),
            "worst_fold_log_loss": group["log_loss"].max(),
            f"loss_share_of_{top}_patients": patient_loss[hardest].sum() / patient_loss.sum(),
            "malignant_among_them": int(y[hardest].sum()),
        }
    return pd.DataFrame(rows).T


def pool_folds(scores: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate the out-of-fold labels and probabilities of one config over all folds."""
    index = np.concatenate(scores["test_index"].tolist())
    return y[index], np.concatenate(scores["proba"].tolist())


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test; returns (only A correct, only B correct, p-value)."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return 0, 0, 1.0
    return only_a, only_b, float(stats.binomtest(only_a, only_a + only_b).pvalue)


def corrected_t_test(a: pd.Series, b: pd.Series, n_folds: int) -> tuple[float, float]:
    """Nadeau-Bengio corrected t-test on paired per-fold scores; returns (mean diff, p-value).

    Folds share training data, so the usual t-test is over-confident. The correction replaces
    1/n with 1/n + n_test/n_train.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    variance = diff.var(ddof=1)
    if variance == 0:
        return float(diff.mean()), 1.0 if diff.mean() == 0 else 0.0
    t = diff.mean() / np.sqrt((1 / len(diff) + 1 / (n_folds - 1)) * variance)
    return float(diff.mean()), float(2 * stats.t.sf(abs(t), df=len(diff) - 1))


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, fn_cost: float) -> float:
    """Average cost per patient when a missed cancer costs ``fn_cost`` false alarms."""
    predicted = p >= threshold
    false_negatives = np.sum((y == 1) & ~predicted)
    false_positives = np.sum((y == 0) & predicted)
    return float((fn_cost * false_negatives + false_positives) / len(y))


def choose_threshold(y: np.ndarray, p: np.ndarray, fn_cost: float) -> float:
    """Return the cost-minimising threshold (midpoint of the widest minimising run)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = np.array([expected_cost(y, p, t, fn_cost) for t in grid])
    minimisers = np.flatnonzero(np.isclose(costs, costs.min()))
    runs = np.split(minimisers, np.flatnonzero(np.diff(minimisers) > 1) + 1)
    widest = max(runs, key=len)
    return float(grid[widest[len(widest) // 2]])


# %% [section] taguchi
# Standard L18 (2^1 x 3^7) orthogonal array, levels numbered from 0.
L18 = (
    np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 2, 2, 2, 2, 2, 2],
            [1, 1, 3, 3, 3, 3, 3, 3],
            [1, 2, 1, 1, 2, 2, 3, 3],
            [1, 2, 2, 2, 3, 3, 1, 1],
            [1, 2, 3, 3, 1, 1, 2, 2],
            [1, 3, 1, 2, 1, 3, 2, 3],
            [1, 3, 2, 3, 2, 1, 3, 1],
            [1, 3, 3, 1, 3, 2, 1, 2],
            [2, 1, 1, 3, 3, 2, 2, 1],
            [2, 1, 2, 1, 1, 3, 3, 2],
            [2, 1, 3, 2, 2, 1, 1, 3],
            [2, 2, 1, 2, 3, 1, 3, 2],
            [2, 2, 2, 3, 1, 2, 1, 3],
            [2, 2, 3, 1, 2, 3, 2, 1],
            [2, 3, 1, 3, 2, 3, 1, 2],
            [2, 3, 2, 1, 3, 1, 2, 3],
            [2, 3, 3, 2, 1, 2, 3, 1],
        ]
    )
    - 1
)

# Control factors, in L18 column order.
FACTORS: dict[str, list] = {
    "layers": [1, 2],
    "neurons": [8, 15, 30],
    "activation": ["sigmoid", "tanh", "relu"],
    "lr": [0.003, 0.01, 0.03],
    "batch_size": [16, 32, 64],
    "dropout": [0.0, 0.2, 0.4],
    "weight_decay": [0.01, 0.1, 1.0],
    "scaler": ["standard", "robust", "power"],
}


def is_orthogonal(array: np.ndarray) -> bool:
    """Check strength-2 orthogonality: every pair of columns shows all level pairs equally often."""
    n_runs, n_columns = array.shape
    for i in range(n_columns):
        for j in range(i + 1, n_columns):
            n_pairs = len(np.unique(array[:, i])) * len(np.unique(array[:, j]))
            _, counts = np.unique(array[:, [i, j]], axis=0, return_counts=True)
            if len(counts) != n_pairs or not np.all(counts == n_runs / n_pairs):
                return False
    return True


# Standard L9 (3^4) orthogonal array, used for the local refinement.
L9 = np.array(
    [
        [0, 0, 0, 0],
        [0, 1, 1, 1],
        [0, 2, 2, 2],
        [1, 0, 1, 2],
        [1, 1, 2, 0],
        [1, 2, 0, 1],
        [2, 0, 2, 1],
        [2, 1, 0, 2],
        [2, 2, 1, 0],
    ]
)


def refined_factors(settings: dict) -> dict[str, list]:
    """Narrow levels around the L18 optimum for the four numeric regularity factors."""
    dropout = min(max(settings["dropout"], 0.1), 0.5)
    return {
        "neurons": [int(settings["neurons"] * k) for k in (1, 1.5, 2)],
        "lr": [round(settings["lr"] * k, 6) for k in (0.5, 1, 2)],
        "dropout": [round(dropout + d, 2) for d in (-0.1, 0.0, 0.1)],
        "weight_decay": [round(settings["weight_decay"] * k, 6) for k in (0.3, 1, 3)],
    }


def design_table(array: np.ndarray, factors: dict[str, list]) -> pd.DataFrame:
    """Translate the level numbers of an orthogonal array into actual factor settings."""
    columns = {
        name: [levels[k] for k in array[:, j]] for j, (name, levels) in enumerate(factors.items())
    }
    return pd.DataFrame(columns, index=pd.RangeIndex(1, len(array) + 1, name="run"))


def settings_to_config(settings: dict) -> AnnConfig:
    """Convert one row of factor settings to a network config (layer 2 is half of layer 1)."""
    neurons = int(settings["neurons"])
    hidden = (neurons,) if settings["layers"] == 1 else (neurons, neurons // 2)
    return AnnConfig(
        hidden=hidden,
        activation=settings["activation"],
        scaler=settings["scaler"],
        optimizer="adamw",
        lr=float(settings["lr"]),
        batch_size=int(settings["batch_size"]),
        dropout=float(settings["dropout"]),
        weight_decay=float(settings["weight_decay"]),
    )


def sn_smaller_is_better(values: np.ndarray) -> float:
    """S/N = -10 log10(mean(y^2)), in dB. Used for the log-loss."""
    return float(-10 * np.log10(np.mean(np.square(values))))


def sn_larger_is_better(values: np.ndarray) -> float:
    """S/N = -10 log10(mean(1/y^2)), in dB. Used for the accuracy."""
    return float(-10 * np.log10(np.mean(1.0 / np.square(values))))


def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the noise replicates of each config into means, spreads and S/N ratios."""
    grouped = runs.groupby("config", sort=False)
    return pd.DataFrame(
        {
            "accuracy_mean": grouped["accuracy"].mean(),
            "accuracy_std": grouped["accuracy"].std(),
            "log_loss_mean": grouped["log_loss"].mean(),
            "sn_log_loss": grouped["log_loss"].apply(lambda v: sn_smaller_is_better(v.to_numpy())),
            "sn_accuracy": grouped["accuracy"].apply(lambda v: sn_larger_is_better(v.to_numpy())),
        }
    )


def main_effects(design: pd.DataFrame, response: pd.Series) -> pd.DataFrame:
    """Mean response at every level of every factor (long format)."""
    rows = [
        {"factor": factor, "level": level, "mean": response[design[factor] == level].mean()}
        for factor in design.columns
        for level in design[factor].drop_duplicates()
    ]
    # dtype=object keeps integer levels such as neurons=30 from turning into 30.0
    return pd.DataFrame(rows).assign(level=pd.Series([r["level"] for r in rows], dtype=object))


def best_levels(effects: pd.DataFrame) -> dict:
    """Pick, for every factor, the level with the highest mean S/N ratio."""
    winners = effects.loc[effects.groupby("factor", sort=False)["mean"].idxmax()]
    return dict(zip(winners["factor"], winners["level"], strict=True))


def taguchi_anova(
    design: pd.DataFrame, response: pd.Series, pool_below: float = 0.05
) -> pd.DataFrame:
    """ANOVA of the S/N ratios. Factors explaining less than ``pool_below`` join the error term.

    A saturated array leaves no error term, so its weakest factor is then pooled as well.
    """
    grand_mean = response.mean()
    total_ss = float(((response - grand_mean) ** 2).sum())
    rows = {}
    for factor in design.columns:
        groups = response.groupby(design[factor])
        ss = float((groups.size() * (groups.mean() - grand_mean) ** 2).sum())
        rows[factor] = {"df": groups.ngroups - 1, "ss": ss, "contribution": ss / total_ss}
    table = pd.DataFrame(rows).T
    table["pooled"] = table["contribution"] < pool_below
    if not table["pooled"].any() and table["df"].sum() == len(response) - 1:
        table.loc[table["ss"].astype(float).idxmin(), "pooled"] = True
    kept = table[~table["pooled"]]
    error_ss = max(total_ss - kept["ss"].sum(), 0.0)
    error_df = len(response) - 1 - kept["df"].sum()
    table["F"] = (table["ss"] / table["df"]) / (error_ss / error_df)
    table["p"] = stats.f.sf(table["F"].astype(float), table["df"], error_df)
    table.loc[table["pooled"], ["F", "p"]] = np.nan
    table.loc["error (pooled)"] = {
        "df": error_df,
        "ss": error_ss,
        "contribution": error_ss / total_ss,
        "pooled": False,
        "F": np.nan,
        "p": np.nan,
    }
    return table


def predict_sn(
    design: pd.DataFrame, response: pd.Series, settings: dict, anova: pd.DataFrame
) -> float:
    """Additive-model prediction of the S/N ratio at ``settings`` from the unpooled factors."""
    grand_mean = response.mean()
    kept = [f for f in design.columns if not anova.loc[f, "pooled"]]
    gains = [response[design[f] == settings[f]].mean() - grand_mean for f in kept]
    return float(grand_mean + sum(gains))


def run_taguchi(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[dict],
    seeds: range,
    array: np.ndarray = L18,
    factors: dict[str, list] | None = None,
    fixed: dict | None = None,
) -> dict:
    """Run a Taguchi study and return its tables together with the selected settings.

    ``array`` is the inner array (control factors); ``splits`` x ``seeds`` form the outer array
    (noise). ``fixed`` holds the settings of factors that the array does not vary.
    """
    design = design_table(array, factors or FACTORS)
    fixed = fixed or {}
    configs = {run: settings_to_config(fixed | row) for run, row in design.to_dict("index").items()}
    runs = cross_validate_ann(X, y, configs, splits, seeds)
    summary = summarise_runs(runs)
    response = summary["sn_log_loss"]
    effects = main_effects(design, response)
    settings = best_levels(effects)
    anova = taguchi_anova(design, response)
    return {
        "design": design,
        "runs": runs,
        "summary": summary,
        "effects": effects,
        "anova": anova,
        "settings": settings,
        "config": settings_to_config(fixed | settings),
        "predicted_sn": predict_sn(design, response, settings, anova),
    }


# %% [section] baselines
# scikit-learn 1.10 deprecates LogisticRegression's C in favour of alpha (= 1/C); 1.14 removes it.
# C is kept because versions before 1.10 need it, and requirements.txt excludes 1.14.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def classical_models(seed: int = SEED) -> dict[str, GridSearchCV]:
    """Classical comparators, each with a small grid tuned by inner cross-validation."""
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    svm = make_pipeline(StandardScaler(), SVC())
    forest = RandomForestClassifier(n_estimators=300, random_state=seed)
    grids = {
        "Logistic regression": (logistic, {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "SVM (RBF)": (svm, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}),
        "Random forest": (forest, {"max_features": ["sqrt", 0.3]}),
    }
    return {
        name: GridSearchCV(model, grid, cv=inner, scoring="accuracy")
        for name, (model, grid) in grids.items()
    }


def classical_scores(model: GridSearchCV, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(scores, threshold)``: probabilities cut at 0.5, or SVM margins cut at 0."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], 0.5
    return model.decision_function(X), 0.0


def predict_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    ann_configs: dict[str, AnnConfig],
    seeds: range,
) -> dict[str, tuple[np.ndarray, float]]:
    """Fit the ANN ensembles and the classical models; return ``{name: (scores, threshold)}``."""
    predictions = {
        name: (fit_ensemble(X_train, y_train, cfg, seeds).predict_proba(X_test), 0.5)
        for name, cfg in ann_configs.items()
    }
    for name, model in classical_models().items():
        predictions[name] = classical_scores(model.fit(X_train, y_train), X_test)
    return predictions


def nested_cross_validation(
    X: np.ndarray, y: np.ndarray, noise_seeds: range, ensemble_seeds: range, n_folds: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the procedure: each outer fold repeats the Taguchi L18 study from scratch.

    The small L9 refinement is left out to limit the run time.

    Returns one row per patient and model, and the factor levels selected in every outer fold.
    """
    predictions, selections = [], []
    for split in make_splits(y, n_folds, [SEED]):
        train, test = split["train"], split["test"]
        inner = make_splits(y[train], n_folds, [SEED])
        study = run_taguchi(X[train], y[train], inner, noise_seeds)
        selections.append({"fold": split["fold"], **study["settings"]})
        configs = {"Taguchi ANN": study["config"], "Article-style ANN": ARTICLE_CONFIG}
        models = predict_all_models(X[train], y[train], X[test], configs, ensemble_seeds)
        for name, (scores, threshold) in models.items():
            columns = {"model": name, "fold": split["fold"], "row": test, "y": y[test]}
            predictions.append(pd.DataFrame(columns | {"score": scores, "threshold": threshold}))
        print(f"outer fold {split['fold'] + 1}/{n_folds} done: {study['settings']}")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(selections).set_index("fold")


def summarise_nested(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-model mean and standard deviation of the outer-fold metrics, plus total errors."""
    rows = [
        {
            "model": model,
            **classification_metrics(
                g["y"].to_numpy(), g["score"].to_numpy(), g["threshold"].iloc[0]
            ),
        }
        for (model, _), g in predictions.groupby(["model", "fold"], sort=False)
    ]
    grouped = pd.DataFrame(rows).groupby("model", sort=False)
    table = pd.DataFrame(
        {
            f"{metric}_{stat}": grouped[metric].agg(stat)
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
            for stat in ("mean", "std")
        }
    )
    return table.join(grouped[["fp", "fn"]].sum())


# %% [section] plots
BENIGN, MALIGNANT, ACCENT = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
    }
)


def save_figure(fig: plt.Figure, name: str, folder: Path) -> None:
    """Save a figure as PNG and display it."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.show()
    plt.close(fig)


def plot_data_overview(X: pd.DataFrame, y: pd.Series) -> plt.Figure:
    """Show why scaling is needed and how the classes differ on three strong features."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
    medians = X.median().sort_values()
    axes[0].scatter(medians, range(len(medians)), color=BENIGN, s=22)
    axes[0].set(
        xscale="log", yticks=[], ylabel="30 features, sorted", xlabel="median value (log scale)"
    )
    axes[0].set_title("Features span five orders of magnitude")
    for ax, feature in zip(
        axes[1:], ["area_worst", "concave_points_worst", "texture_mean"], strict=True
    ):
        bins = np.linspace(X[feature].min(), X[feature].max(), 30)
        for label, name, color in [(0, "benign", BENIGN), (1, "malignant", MALIGNANT)]:
            values = X.loc[y == label, feature]
            ax.hist(values, bins=bins, color=color, alpha=0.65, label=name)
        ax.set(xlabel=feature, ylabel="patients")
    axes[1].legend()
    axes[1].set_title("Class separation on three features")
    return fig


def plot_neuron_sweep(summary: pd.DataFrame) -> plt.Figure:
    """Accuracy against hidden-layer size, with the replicate standard deviation."""
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.errorbar(
        summary.index,
        100 * summary["accuracy_mean"],
        yerr=100 * summary["accuracy_std"],
        color=BENIGN,
        marker="o",
        markersize=7,
        linewidth=2,
        elinewidth=1.2,
        capsize=3,
    )
    ax.set(xticks=list(summary.index), xlabel="neurons in the hidden layer")
    ax.set(ylabel="validation accuracy (%)")
    ax.set_title("Mean and standard deviation over the noise replicates")
    return fig


def plot_main_effects(effects: pd.DataFrame, anova: pd.DataFrame) -> plt.Figure:
    """Taguchi main-effects plot: mean S/N at each level of each factor."""
    factors = list(effects["factor"].drop_duplicates())
    n_rows = int(np.ceil(len(factors) / 4))
    fig, axes = plt.subplots(
        n_rows, 4, figsize=(12, 2.6 * n_rows), sharey=True, layout="constrained", squeeze=False
    )
    for ax, factor in zip(axes.flat, factors, strict=True):
        part = effects[effects["factor"] == factor]
        labels = part["level"].astype(str).tolist()
        best = int(part["mean"].to_numpy().argmax())
        ax.plot(labels, part["mean"], color=BENIGN, marker="o", markersize=7, linewidth=2)
        ax.plot(labels[best], part["mean"].iloc[best], "o", color=MALIGNANT, markersize=10)
        ax.axhline(effects["mean"].mean(), color=MUTED, linestyle=(0, (6, 4)), linewidth=1)
        ax.set_title(f"{factor} ({anova.loc[factor, 'contribution']:.0%})")
        ax.margins(x=0.15)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean S/N (dB)")
    fig.suptitle("Main effects on S/N (share of variance); orange = selected level", fontsize=11)
    return fig


def plot_confusion(y: np.ndarray, p: np.ndarray, thresholds: dict[str, float]) -> plt.Figure:
    """One confusion matrix per decision threshold."""
    fig, axes = plt.subplots(
        1, len(thresholds), figsize=(4 * len(thresholds), 3.6), layout="constrained", squeeze=False
    )
    for ax, (title, threshold) in zip(axes.flat, thresholds.items(), strict=True):
        matrix = confusion_matrix(y, p >= threshold, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.3)
        for (i, j), count in np.ndenumerate(matrix):
            color = "white" if count > 0.75 * matrix.max() else INK
            ax.text(j, i, count, ha="center", va="center", fontsize=16, color=color)
        ax.set(xticks=[0, 1], xticklabels=["benign", "malignant"], xlabel="predicted")
        ax.set(yticks=[0, 1], yticklabels=["benign", "malignant"], ylabel="true")
        ax.grid(False)
        ax.set_title(f"{title} (threshold {threshold:.2f})")
    return fig


def plot_roc(y: np.ndarray, scores: dict[str, np.ndarray]) -> plt.Figure:
    """Top-left corner of the ROC curves of up to three models."""
    fig, ax = plt.subplots(figsize=(5.6, 4.2), layout="constrained")
    styles = [(BENIGN, 6), (MALIGNANT, 3.5), (ACCENT, 1.5)]  # nested widths keep overlaps visible
    for (name, p), (color, width) in zip(scores.items(), styles, strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        label = f"{name} (AUC {roc_auc_score(y, p):.3f})"
        ax.plot(fpr, tpr, color=color, linewidth=width, label=label)
    ax.set(xlim=(-0.01, 0.3), ylim=(0.7, 1.015))
    ax.set(xlabel="false positive rate", ylabel="true positive rate (malignant recall)")
    ax.set_title("ROC on the held-out test set (top-left corner)")
    ax.legend(loc="lower right")
    return fig


def plot_learning_curves(models: FittedAnns, member: int = 0) -> plt.Figure:
    """Training and early-stopping loss of one ensemble member."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    history, best_epoch = models.histories[member], models.best_epochs[member]
    epochs = history.index + 1
    ax.plot(epochs, history["train_loss"], color=BENIGN, linewidth=2, label="training")
    ax.plot(
        epochs,
        history["stop_loss"],
        color=MALIGNANT,
        linewidth=2,
        label="early-stopping split",
    )
    ax.axvline(best_epoch, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.2)
    ax.annotate(
        f"weights kept from epoch {best_epoch}",
        (best_epoch, 0.95),
        xycoords=("data", "axes fraction"),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        color=MUTED,
    )
    ax.set(xlabel="epoch", ylabel="binary cross-entropy", yscale="log")
    ax.set_title("Learning curves of one ensemble member")
    ax.legend(loc="lower left")
    return fig


def plot_cost_curve(y: np.ndarray, p: np.ndarray, fn_cost: float, chosen: float) -> plt.Figure:
    """Expected misclassification cost against the decision threshold."""
    grid = np.arange(0.01, 1.0, 0.01)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.plot(grid, [expected_cost(y, p, t, fn_cost) for t in grid], color=BENIGN, linewidth=2)
    ax.axvline(chosen, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.2)
    ax.annotate(
        f"chosen threshold {chosen:.2f}",
        (chosen, 0.95),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        va="top",
        color=MUTED,
    )
    ax.set(xlabel="decision threshold", ylabel="cost per patient (false alarms)")
    ax.set_title(f"Out-of-fold cost when a missed cancer costs {fn_cost:g} false alarms")
    return fig


# %% [section] persistence
def save_model(models: FittedAnns, threshold: float, path: Path) -> None:
    """Save scalers, weights and metadata so the model can be reused without retraining."""
    payload = {
        "config": asdict(models.cfg),
        "threshold": threshold,
        "features": FEATURES,
        "scalers": models.scalers,
        "best_epochs": models.best_epochs,
        "state": models.network.state_dict(),
    }
    torch.save(payload, path)


def load_model(path: Path) -> tuple[FittedAnns, float]:
    """Load a saved ensemble. Only open files you created: the format uses pickle."""
    payload = torch.load(path, weights_only=False)
    cfg = AnnConfig(**payload["config"])
    generators = [torch.Generator() for _ in payload["scalers"]]
    network = StackedMLP(len(payload["features"]), cfg, generators)
    network.load_state_dict(payload["state"])
    models = FittedAnns(cfg, payload["scalers"], network, [], payload["best_epochs"])
    return models, payload["threshold"]


def save_json(content: dict, path: Path) -> None:
    """Write a results dictionary as readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, default=str), encoding="utf-8")
