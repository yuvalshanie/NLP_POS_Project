"""
Estimate model 2 accuracy with K-fold cross-validation.

Why this exists: model 2 has NO test file with correct answers, so we cannot
measure its real accuracy directly. Cross-validation gives an honest estimate:
we repeatedly hold out part of train2.wtag, train on the rest, and check accuracy
on the held-out part (which the model did NOT see during that round). Averaging
over all rounds gives a reliable estimate of how the model performs on unseen data.

Usage (run from the NLP_HW1 folder):
    uv run python code/cross_validate.py
"""
import sys
import os
import random
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import FeatureStatistics, Feature2id, read_test, MODEL_THRESHOLDS
from optimization import calc_objective_per_iter, represent_input_with_features
from inference import memm_viterbi
from scipy.optimize import fmin_l_bfgs_b

K = 5          # number of folds
LAM = 0.5      # same regularization as the submitted model
SEED = 0       # fixed seed so the estimate is reproducible


def train_on(lines, threshold, lam):
    """Train a model on the given list of tagged lines; return (weights, feature2id)."""
    tmp = "data/_cv_train.wtag"
    with open(tmp, "w") as f:
        f.writelines(lines)
    stats = FeatureStatistics()
    stats.get_word_tag_pair_count(tmp)
    f2 = Feature2id(stats, threshold)
    f2.get_features_idx()
    f2.calc_represent_input_with_features()
    args = (stats.histories, represent_input_with_features, f2, lam)
    w0 = np.zeros(f2.n_total_features)
    res = fmin_l_bfgs_b(calc_objective_per_iter, w0, args=args, maxiter=400, iprint=-1)
    return res[0], f2


def accuracy(weights, f2, sentences):
    correct = total = 0
    for words, gold in sentences:
        pred = memm_viterbi(words, weights, f2)[1:]
        rw, gt = words[2:], gold[2:]
        for i in range(len(pred)):
            if rw[i] == "~":
                break
            total += 1
            if pred[i] == gt[i]:
                correct += 1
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
        with open("data/_cv_val.wtag", "w") as f:
            f.writelines(val_lines)
        weights, f2 = train_on(train_lines, MODEL_THRESHOLDS[2], LAM)
        val = read_test("data/_cv_val.wtag", tagged=True)
        a = accuracy(weights, f2, val)
        accs.append(a)
        print(f"Fold {k + 1}/{K}: accuracy = {a:.4f} ({100 * a:.2f}%)")

    mean, std = float(np.mean(accs)), float(np.std(accs))
    print(f"\nModel 2 estimated accuracy: {100 * mean:.2f}% (+/- {100 * std:.2f}%)")
    print("Report this mean as your model-2 performance estimate.")


if __name__ == "__main__":
    main()