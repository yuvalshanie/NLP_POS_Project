import argparse
import os
import pickle
from preprocessing import preprocess_train, MODEL1_MAX_FEATURES
from optimization import get_optimal_vector
from inference import tag_all_test, accuracy_on_tagged_file


def main():
    parser = argparse.ArgumentParser(description="Train MEMM model and generate competition tagged files.")
    parser.add_argument("--sid", help="student ID", required=True)
    parser.add_argument("--model", "--model_number", dest="model_number", help="Which model to use (1 or 2)", type=int, choices=[1, 2], default=1)
    parser.add_argument("--threshold", help="Threshold for feature selection", type=int, default=10)
    parser.add_argument("--lam", help="L2 regularization parameter", type=float, default=1.0)
    parser.add_argument("--max_features", help="Hard feature/parameter cap", type=int, default=None)
    parser.add_argument("--eval", action="store_true", help="Evaluate model 1 on data/test1.wtag after training")

    args = parser.parse_args()

    sid = f"{args.sid}"
    model_number = args.model_number
    threshold = args.threshold
    lam = args.lam

    # Model 1 must stay under 10,000 parameters. Model 2 has a stricter 500 limit.
    if args.max_features is not None:
        max_features = args.max_features
    else:
        max_features = MODEL1_MAX_FEATURES if model_number == 1 else 500

    trained_models_dir = "trained_models"
    os.makedirs(trained_models_dir, exist_ok=True)

    train_path = f"data/train{model_number}.wtag"
    comp_path = f"data/comp{model_number}.words"
    weights_path = f"{trained_models_dir}/weights_{model_number}.pkl"
    predictions_path = f"comp_m{model_number}_{sid}.wtag"

    statistics, feature2id = preprocess_train(train_path, threshold, max_features=max_features)
    get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=weights_path, lam=lam)

    with open(weights_path, "rb") as f:
        optimal_params, feature2id = pickle.load(f)
    pre_trained_weights = optimal_params[0]

    if args.eval and model_number == 1:
        acc = accuracy_on_tagged_file("data/test1.wtag", pre_trained_weights, feature2id)
        print(f"Model 1 word-level accuracy on test1.wtag: {acc:.4f}")

    tag_all_test(comp_path, pre_trained_weights, feature2id, predictions_path, tagged=False)


if __name__ == "__main__":
    main()
