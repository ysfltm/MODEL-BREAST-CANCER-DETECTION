"""Leakage check: with shuffled development labels, the test ROC-AUC must fall to about 0.5.

Usage: python tools/check_shuffled_labels.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wdbc_ann as wa  # noqa: E402

N_SHUFFLES = 50
# The final configuration selected by src/experiment.py.
FINAL_CONFIG = wa.AnnConfig(
    hidden=(30,),
    activation="relu",
    scaler="standard",
    optimizer="adamw",
    lr=0.005,
    batch_size=16,
    dropout=0.5,
    weight_decay=0.3,
)


def main() -> None:
    """Train on the true labels once and on shuffled labels ``N_SHUFFLES`` times."""
    X_frame, y_series, _ = wa.load_wdbc(ROOT / "data" / "wdbc.data")
    X, y = X_frame.to_numpy(), y_series.to_numpy()
    dev, test = train_test_split(
        np.arange(len(y)), test_size=0.20, stratify=y, random_state=wa.SEED
    )

    def test_auc(labels: np.ndarray) -> float:
        model = wa.fit_ensemble(X[dev], labels, FINAL_CONFIG, range(100, 110))
        return roc_auc_score(y[test], model.predict_proba(X[test]))

    rng = np.random.default_rng(wa.SEED)
    shuffled = [test_auc(rng.permutation(y[dev])) for _ in range(N_SHUFFLES)]
    print(f"true labels:     test AUC {test_auc(y[dev]):.3f}")
    print(
        f"shuffled labels: mean test AUC {np.mean(shuffled):.3f}, standard deviation "
        f"{np.std(shuffled, ddof=1):.3f} over {N_SHUFFLES} shuffles"
    )


if __name__ == "__main__":
    main()
