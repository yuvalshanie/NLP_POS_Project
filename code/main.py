import argparse
import os
import pickle

from preprocessing import preprocess_train, MODEL1_MAX_FEATURES, DROP
from optimization import get_optimal_vector
from inference import tag_all_test, accuracy_on_tagged_file


# Per-class feature-count thresholds. A class set to DROP is disabled. These are
# tuned so model 1 stays well under 10,000 features and model 2 under 500, while
# spending the budget on generalizing features (suffixes, tag context, shape,
# orthography) rather than only rare word-identity features.
MODEL1_THRESHOLDS = {
    "f100": 3,      # current word + tag
    "f101": 40,     # suffixes
    "f102": 250,    # prefixes (prefixes generalize less, so kept few)
    "f103": 20,     # tag trigram
    "f104": 3,      # tag bigram
    "f105": 1,      # tag unigram
    "f106": 20,     # prev word
    "f107": 20,     # next word
    "f108": DROP,   # prev-prev word (off: weak, eats budget)
    "f110": DROP,   # lowercased word (off: redundant with f100)
    "f_pw": DROP,   # prev tag + word (off: overfits)
    "f_num": 1,
    "f_capfirst": 1,
    "f_midcap": 1,
    "f_capany": 1,
    "f_allcap": 1,
    "f_hyphen": 1,
    "f_shape": 5,
    "f_len": DROP,
}

# Model 2 trains on the small train2.wtag with a hard 500-feature budget, so
# word-identity features are kept only when very frequent and prefixes are off.
MODEL2_THRESHOLDS = {
    "f100": 25,
    "f101": 30,
    "f102": DROP,
    "f103": 20,
    "f104": 10,
    "f105": 1,
    "f106": 20,
    "f107": 20,
    "f108": DROP,
    "f110": DROP,
    "f_pw": DROP,
    "f_num": 1,
    "f_capfirst": 1,
    "f_midcap": 1,
    "f_capany": 1,
    "f_allcap": 1,
    "f_hyphen": 1,
    "f_shape": 12,
    "f_len": DROP,
}

MODEL_CONFIG = {
    1: {"thresholds": MODEL1_THRESHOLDS, "lam": 0.5, "maxiter": 400, "max_features": MODEL1_MAX_FEATURES},
    2: {"thresholds": MODEL2_THRESHOLDS, "lam": 0.7, "maxiter": 400, "max_features": 500},
}


def main():
    parser = argparse.ArgumentParser(description="Train an MEMM POS tagger and generate competition tagged files.")
    parser.add_argument("--sid", help="student ID", required=True)
    parser.add_argument("--model", "--model_number", dest="model_number", type=int, choices=[1, 2], default=1,
                        help="Which model to train (1 or 2)")
    parser.add_argument("--threshold", type=int, default=None,
                        help="Override the per-class thresholds with a single uniform threshold for every class.")
    parser.add_argument("--lam", type=float, default=None, help="Override the L2 regularization parameter.")
    parser.add_argument("--maxiter", type=int, default=None, help="Override the L-BFGS-B max iterations.")
    parser.add_argument("--max_features", type=int, default=None, help="Override the hard feature/parameter cap.")
    parser.add_argument("--no_eval", action="store_true",
                        help="Skip the model-1 accuracy evaluation on data/test1.wtag.")
    args = parser.parse_args()

    sid = f"{args.sid}"
    model_number = args.model_number
    cfg = MODEL_CONFIG[model_number]

    thresholds = cfg["thresholds"] if args.threshold is None else args.threshold
    lam = cfg["lam"] if args.lam is None else args.lam
    maxiter = cfg["maxiter"] if args.maxiter is None else args.maxiter
    max_features = cfg["max_features"] if args.max_features is None else args.max_features

    trained_models_dir = "trained_models"
    os.makedirs(trained_models_dir, exist_ok=True)

    train_path = f"data/train{model_number}.wtag"
    comp_path = f"data/comp{model_number}.words"
    weights_path = f"{trained_models_dir}/weights_{model_number}.pkl"
    predictions_path = f"comp_m{model_number}_{sid}.wtag"

    print(f"=== Model {model_number} | lambda={lam} | maxiter={maxiter} | cap={max_features} ===")
    statistics, feature2id = preprocess_train(train_path, thresholds, max_features=max_features)
    get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=weights_path,
                       lam=lam, maxiter=maxiter)

    with open(weights_path, "rb") as f:
        optimal_params, feature2id = pickle.load(f)
    pre_trained_weights = optimal_params[0]

    if model_number == 1 and not args.no_eval:
        acc = accuracy_on_tagged_file("data/test1.wtag", pre_trained_weights, feature2id)
        print(f"Model 1 word-level accuracy on test1.wtag: {acc:.4f}")

    print(f"Tagging {comp_path} -> {predictions_path}")
    tag_all_test(comp_path, pre_trained_weights, feature2id, predictions_path, tagged=False)
    print("Done.")


if __name__ == "__main__":
    main()
