import numpy as np
from typing import Dict, List, Tuple
from preprocessing import read_test, represent_input_with_features, Feature2id
from tqdm import tqdm


def _score_history(history: Tuple[str, str, str, str, str, str, str], weights: np.ndarray, feature2id: Feature2id) -> float:
    cols = represent_input_with_features(history, feature2id.feature_to_idx)
    if not cols:
        return 0.0
    return float(weights[cols].sum())


def _log_probs_for_context(
    c_word: str,
    p_word: str,
    p_tag: str,
    pp_word: str,
    pp_tag: str,
    n_word: str,
    weights: np.ndarray,
    feature2id: Feature2id,
    all_tags: List[str],
    cache: Dict,
) -> Dict[str, float]:
    """Compute log q(y | c_word, p_tag, pp_tag, context words) for all possible y."""
    key = (c_word, p_word, p_tag, pp_word, pp_tag, n_word)
    if key in cache:
        return cache[key]

    scores = np.array([
        _score_history((c_word, tag, p_word, p_tag, pp_word, pp_tag, n_word), weights, feature2id)
        for tag in all_tags
    ])
    m = float(scores.max())
    log_z = m + float(np.log(np.exp(scores - m).sum()))
    ans = {tag: float(score - log_z) for tag, score in zip(all_tags, scores)}
    cache[key] = ans
    return ans


def _candidate_tags_for_word(word: str, feature2id: Feature2id, all_tags: List[str]) -> List[str]:
    """
    For known words, try only tags that appeared with this word in training.
    For unknown words, try all tags.
    This speeds up Viterbi without hurting most known-word cases.
    """
    seen = feature2id.feature_statistics.word_possible_tags.get(word)
    if seen:
        return sorted(seen)
    return all_tags


def memm_viterbi(
    sentence: List[str],
    pre_trained_weights: np.ndarray,
    feature2id: Feature2id,
    beam_size: int = 300,
) -> List[str]:
    """
    Runs MEMM Viterbi over a single padded sentence and returns predicted tags.

    sentence format: ["*", "*", w1, w2, ..., wN, "~"]
    return format: ["*", y1, y2, ..., yN]
    The caller uses [1:] and writes tags for the real words only.
    """
    all_tags = sorted(tag for tag in feature2id.feature_statistics.tags if tag not in {"*", "~"})
    n = len(sentence) - 3  # number of real words
    if n <= 0:
        return ["*"]

    # state = (tag_{i-1}, tag_i) after processing i words; value = (log_prob, path)
    states: Dict[Tuple[str, str], Tuple[float, List[str]]] = {("*", "*"): (0.0, [])}
    cache = {}

    for i in range(1, n + 1):
        c_word = sentence[i + 1]
        p_word = sentence[i]
        pp_word = sentence[i - 1]
        n_word = sentence[i + 2]
        allowed_current_tags = _candidate_tags_for_word(c_word, feature2id, all_tags)

        new_states: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}
        for (pp_tag, p_tag), (state_score, path) in states.items():
            log_probs = _log_probs_for_context(
                c_word, p_word, p_tag, pp_word, pp_tag, n_word,
                pre_trained_weights, feature2id, all_tags, cache
            )
            for c_tag in allowed_current_tags:
                new_score = state_score + log_probs[c_tag]
                new_state = (p_tag, c_tag)
                if new_state not in new_states or new_score > new_states[new_state][0]:
                    new_states[new_state] = (new_score, path + [c_tag])

        # Beam pruning: keep the best states only, to make inference fast enough.
        if beam_size is not None and len(new_states) > beam_size:
            best_items = sorted(new_states.items(), key=lambda item: item[1][0], reverse=True)[:beam_size]
            new_states = dict(best_items)

        states = new_states

    best_path = max(states.values(), key=lambda item: item[0])[1]
    return ["*"] + best_path


def tag_all_test(test_path: str, pre_trained_weights: np.ndarray, feature2id: Feature2id, predictions_path: str, tagged: bool = False) -> None:
    """
    Tags all sentences in test_path using memm_viterbi and writes results to predictions_path.
    @param tagged: set to True if test_path is a .wtag file (word_TAG format), False for plain .words files
    """
    test = read_test(test_path, tagged=tagged)

    with open(predictions_path, "w", encoding="utf8") as output_file:
        for sen in tqdm(test, total=len(test)):
            sentence = sen[0]
            pred = memm_viterbi(sentence, pre_trained_weights, feature2id)[1:]
            words = sentence[2:-1]
            output_file.write(" ".join(f"{word}_{tag}" for word, tag in zip(words, pred)))
            output_file.write("\n")


def accuracy_on_tagged_file(test_path: str, pre_trained_weights: np.ndarray, feature2id: Feature2id) -> float:
    """Optional helper: evaluate word-level accuracy on a tagged .wtag file such as test1.wtag."""
    test = read_test(test_path, tagged=True)
    correct = 0
    total = 0
    for words, gold_tags in tqdm(test, total=len(test)):
        pred_tags = memm_viterbi(words, pre_trained_weights, feature2id)[1:]
        gold_real_tags = gold_tags[2:-1]
        for pred, gold in zip(pred_tags, gold_real_tags):
            correct += int(pred == gold)
            total += 1
    return correct / total if total else 0.0
