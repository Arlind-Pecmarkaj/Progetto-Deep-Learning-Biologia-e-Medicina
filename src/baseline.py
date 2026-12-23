"""Riferimento non neurale: gradient boosting sulla finestra appiattita."""
from sklearn.ensemble import HistGradientBoostingClassifier

import numpy as np

from src.data import load_splits
from src.utils import best_threshold, evaluate


def flatten(split):
    return np.hstack([split.x.reshape(len(split.y), -1), split.static])


def main(window: int = 12, seed: int = 0) -> dict:
    splits = load_splits(window)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, l2_regularization=1.0,
        early_stopping=True, random_state=seed,
    )
    model.fit(flatten(splits["train"]), splits["train"].y)
    p = model.predict_proba(flatten(splits["val"]))[:, 1]
    result = evaluate(splits["val"].y, p, best_threshold(splits["val"].y, p))
    print(f"boosting: val AUROC {result['auroc']:.3f} | AUPRC {result['auprc']:.3f} | F1 {result['f1']:.3f}")
    return result


if __name__ == "__main__":
    main()
