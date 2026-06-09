"""
Estimate model 2 accuracy with K-fold cross-validation.

Why this exists: model 2 has NO test file with gold answers, so we cannot measure
its accuracy directly. Cross-validation gives an honest estimate: we repeatedly
hold out part of train2.wtag, train on the rest with the *exact same* feature
configuration used for the submitted model, and evaluate on the held-out part.
Averaging over the folds estimates how the model generalizes to unseen data.

Run from the project root (the folder containing data/ and code/):
    uv run python halpers/cross_validate.py
"""
import os
import sys
import random
import tempfile

import numpy as np

# Make the modules in code/ importable regardless of where this is launched from.
_CODE_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "code")
sys.path.insert(0, os.path.abspath(_CODE_DIR))

from preprocessing import (FeatureStatistics, Feature2id, read_test,
                           normalize_thresholds, represent_input_with_features, DROP)
from optimization import calc_objective_per_iter
from inference import memm_viterbi
from main import MODEL2_THRESHOLDS, MODEL_CONFIG
from scipy.optimize import fmin_l_bfgs_b

K = 5                                  # number of folds
LAM = MODEL_CONFIG[2]["lam"]           # same regularization as the submitted model
MAXITER = MODEL_CONFIG[2]["maxiter"]
MAX_FEATURES = MODEL_CONFIG[2]["max_features"]
SEED = 0                               # fixed seed so the estimate is reproducible


def train_on(lines, thresholds, lam):
    """Train a model on the given tagged lines; return (weights, feature2id)."""
    with tempfile.NamedTemporaryFile("w", suffix=".wtag", delete=False) as tmp:
        tmp.writelines(lines)
        tmp_path = tmp.name
    try:
        enabled = {fc for fc, t in normalize_thresholds(thresholds).items() if t < DROP}
        stats = FeatureStatistics()
        stats.get_word_tag_pair_count(tmp_path, enabled_classes=enabled)

        f2 = Feature2id(stats, thresholds, max_features=MAX_FEATURES)
        f2.get_features_idx()
        f2.calc_represent_input_with_features()

        args = (stats.histories, represent_input_with_features, f2, lam)
        w0 = np.random.default_rng(SEED).normal(0, 0.01, f2.n_total_features)
        res = fmin_l_bfgs_b(calc_objective_per_iter, w0, args=args, maxiter=MAXITER)
        return res[0], f2
    finally:
        os.remove(tmp_path)


def accuracy(weights, f2, sentences):
    correct = total = 0
    for words, gold in sentences:
        pred = memm_viterbi(words, weights, f2)[1:]
        gold_real = gold[2:-1]
        for p, g in zip(pred, gold_real):
            total += 1
            correct += int(p == g)
    return correct / total if total else 0.0


def main():
    lines = [l for l in open("data/train2.wtag") if l.strip()]
    idx = list(range(len(lines)))
    random.seed(SEED)
    random.shuffle(idx)
    folds = [idx[i::K] for i in range(K)]

    accs = []
    for k in range(K):
        val_ids = set(folds[k])
        train_lines = [lines[i] for i in range(len(lines)) if i not in val_ids]
        val_lines = [lines[i] for i in folds[k]]

        weights, f2 = train_on(train_lines, MODEL2_THRESHOLDS, LAM)

        with tempfile.NamedTemporaryFile("w", suffix=".wtag", delete=False) as vf:
            vf.writelines(val_lines)
            val_path = vf.name
        try:
            val = read_test(val_path, tagged=True)
        finally:
            os.remove(val_path)

        a = accuracy(weights, f2, val)
        accs.append(a)
        print(f"Fold {k + 1}/{K}: features={f2.n_total_features}, accuracy = {a:.4f} ({100 * a:.2f}%)")

    mean, std = float(np.mean(accs)), float(np.std(accs))
    print(f"\nModel 2 estimated accuracy: {100 * mean:.2f}% (+/- {100 * std:.2f}%)")


if __name__ == "__main__":
    main()
