from scipy import sparse
from collections import OrderedDict, defaultdict
import numpy as np
from typing import List, Dict, Tuple

WORD = 0
TAG = 1

# History tuple: (c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word)
History = Tuple[str, str, str, str, str, str, str]

PREFIX_SUFFIX_MAX_LEN = 4
MODEL1_MAX_FEATURES = 10000


def split_word_tag(token: str) -> Tuple[str, str]:
    """Split word_TAG safely even if the word itself contains underscores."""
    return tuple(token.rsplit("_", 1))


def word_suffixes(word: str) -> List[str]:
    max_len = min(PREFIX_SUFFIX_MAX_LEN, len(word))
    return [word[-i:] for i in range(1, max_len + 1)]


def word_prefixes(word: str) -> List[str]:
    max_len = min(PREFIX_SUFFIX_MAX_LEN, len(word))
    return [word[:i] for i in range(1, max_len + 1)]


def contains_number(word: str) -> bool:
    return any(ch.isdigit() for ch in word)


def contains_capital(word: str) -> bool:
    return any(ch.isupper() for ch in word)


def contains_hyphen(word: str) -> bool:
    return "-" in word


def feature_keys_for_history(history: History) -> Dict[str, List[Tuple]]:
    """
    Return all active symbolic features for one MEMM history.
    These are based on Ratnaparkhi-style POS features:
    current word, prefixes/suffixes, previous tags, previous/next word,
    plus extra number/capital/hyphen features.
    """
    c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word = history

    features = {
        "f100": [(c_word, c_tag)],                    # current word + current tag
        "f101": [(suf, c_tag) for suf in word_suffixes(c_word)],
        "f102": [(pre, c_tag) for pre in word_prefixes(c_word)],
        "f103": [(p_tag, c_tag)],                    # previous tag + current tag
        "f104": [(pp_tag, p_tag, c_tag)],            # previous previous tag + previous tag + current tag
        "f105": [(p_word, c_tag)],                   # previous word + current tag
        "f106": [(n_word, c_tag)],                   # next word + current tag
        "f107": [(c_tag,)],                          # tag bias
        "f108": [(c_tag,)] if contains_number(c_word) else [],
        "f109": [(c_tag,)] if contains_capital(c_word) else [],
        "f110": [(c_tag,)] if contains_hyphen(c_word) else [],
    }
    return features


class FeatureStatistics:
    def __init__(self):
        self.n_total_features = 0
        self.feature_rep_dict = {
            "f100": defaultdict(int),
            "f101": defaultdict(int),
            "f102": defaultdict(int),
            "f103": defaultdict(int),
            "f104": defaultdict(int),
            "f105": defaultdict(int),
            "f106": defaultdict(int),
            "f107": defaultdict(int),
            "f108": defaultdict(int),
            "f109": defaultdict(int),
            "f110": defaultdict(int),
        }
        self.tags = set()
        self.tags_counts = defaultdict(int)
        self.words_count = defaultdict(int)
        self.word_possible_tags = defaultdict(set)
        self.histories = []

    def get_word_tag_pair_count(self, file_path: str) -> None:
        """
        Reads a tagged file, updates feature counts, tag/word counts, and histories list.
        Each history is: (c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word)
        """
        with open(file_path, encoding="utf8") as f:
            for line in f:
                pairs = line.rstrip("\n").split()
                sentence = [("*", "*"), ("*", "*")] + [split_word_tag(p) for p in pairs] + [("~", "~")]

                for word, tag in sentence[2:-1]:
                    self.tags.add(tag)
                    self.tags_counts[tag] += 1
                    self.words_count[word] += 1
                    self.word_possible_tags[word].add(tag)

                for i in range(2, len(sentence) - 1):
                    c, p, pp, n = sentence[i], sentence[i - 1], sentence[i - 2], sentence[i + 1]
                    hist = (c[0], c[1], p[0], p[1], pp[0], pp[1], n[0])
                    self.histories.append(hist)

                    for feat_class, feat_list in feature_keys_for_history(hist).items():
                        for feat in feat_list:
                            self.feature_rep_dict[feat_class][feat] += 1


class Feature2id:
    def __init__(self, feature_statistics: FeatureStatistics, threshold: int, max_features: int = None):
        """
        @param feature_statistics: the feature statistics object
        @param threshold: minimum number of appearances for a feature to be included
        @param max_features: optional hard cap on number of selected features/parameters
        """
        self.feature_statistics = feature_statistics
        self.threshold = threshold
        self.max_features = max_features
        self.n_total_features = 0
        self.feature_to_idx = {
            "f100": OrderedDict(),
            "f101": OrderedDict(),
            "f102": OrderedDict(),
            "f103": OrderedDict(),
            "f104": OrderedDict(),
            "f105": OrderedDict(),
            "f106": OrderedDict(),
            "f107": OrderedDict(),
            "f108": OrderedDict(),
            "f109": OrderedDict(),
            "f110": OrderedDict(),
        }
        self.histories_features = OrderedDict()
        self.small_matrix = sparse.csr_matrix
        self.big_matrix = sparse.csr_matrix

    def get_features_idx(self) -> None:
        """Assigns an index to frequent features, optionally keeping only the top max_features."""
        candidates = []
        for feat_class, counts in self.feature_statistics.feature_rep_dict.items():
            for feat, count in counts.items():
                if count >= self.threshold:
                    candidates.append((count, feat_class, feat))

        # Highest-count features are usually the most reliable. This also protects the 10,000 limit.
        candidates.sort(key=lambda x: (-x[0], x[1], str(x[2])))
        if self.max_features is not None:
            candidates = candidates[:self.max_features]

        for _, feat_class, feat in candidates:
            self.feature_to_idx[feat_class][feat] = self.n_total_features
            self.n_total_features += 1

        print(f"you have {self.n_total_features} features!")

    def calc_represent_input_with_features(self) -> None:
        """Builds small_matrix (gold-tag histories) and big_matrix (all-tag histories) as sparse bool matrices."""
        tags = sorted(self.feature_statistics.tags)
        histories = self.feature_statistics.histories
        n_hist = len(histories)
        n_tags = len(tags)

        small_rows, small_cols = [], []
        big_rows, big_cols = [], []

        # Local aliases make this hot loop much faster.
        append_small_row, append_small_col = small_rows.append, small_cols.append
        append_big_row, append_big_col = big_rows.append, big_cols.append
        rep = represent_input_with_features
        fdict = self.feature_to_idx

        for small_r, hist in enumerate(histories):
            cols = rep(hist, fdict)
            for col in cols:
                append_small_row(small_r)
                append_small_col(col)

            c_word, _, p_word, p_tag, pp_word, pp_tag, n_word = hist
            base_big_r = small_r * n_tags
            for big_r_offset, y_tag in enumerate(tags):
                cols = rep((c_word, y_tag, p_word, p_tag, pp_word, pp_tag, n_word), fdict)
                big_r = base_big_r + big_r_offset
                for col in cols:
                    append_big_row(big_r)
                    append_big_col(col)

        self.small_matrix = sparse.csr_matrix(
            (np.ones(len(small_rows), dtype=bool), (small_rows, small_cols)),
            shape=(n_hist, self.n_total_features),
            dtype=bool,
        )
        self.big_matrix = sparse.csr_matrix(
            (np.ones(len(big_rows), dtype=bool), (big_rows, big_cols)),
            shape=(n_hist * n_tags, self.n_total_features),
            dtype=bool,
        )


def represent_input_with_features(history: History, dict_of_dicts: Dict[str, Dict[Tuple, int]]) -> List[int]:
    """
    Returns the list of active feature indices for a given history.
    This version is intentionally direct/fast because it is called many times.
    """
    c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word = history
    features = []

    idx = dict_of_dicts["f100"].get((c_word, c_tag))
    if idx is not None:
        features.append(idx)

    f101 = dict_of_dicts["f101"]
    for suf in word_suffixes(c_word):
        idx = f101.get((suf, c_tag))
        if idx is not None:
            features.append(idx)

    f102 = dict_of_dicts["f102"]
    for pre in word_prefixes(c_word):
        idx = f102.get((pre, c_tag))
        if idx is not None:
            features.append(idx)

    idx = dict_of_dicts["f103"].get((p_tag, c_tag))
    if idx is not None:
        features.append(idx)

    idx = dict_of_dicts["f104"].get((pp_tag, p_tag, c_tag))
    if idx is not None:
        features.append(idx)

    idx = dict_of_dicts["f105"].get((p_word, c_tag))
    if idx is not None:
        features.append(idx)

    idx = dict_of_dicts["f106"].get((n_word, c_tag))
    if idx is not None:
        features.append(idx)

    idx = dict_of_dicts["f107"].get((c_tag,))
    if idx is not None:
        features.append(idx)

    if contains_number(c_word):
        idx = dict_of_dicts["f108"].get((c_tag,))
        if idx is not None:
            features.append(idx)

    if contains_capital(c_word):
        idx = dict_of_dicts["f109"].get((c_tag,))
        if idx is not None:
            features.append(idx)

    if contains_hyphen(c_word):
        idx = dict_of_dicts["f110"].get((c_tag,))
        if idx is not None:
            features.append(idx)

    return features


def preprocess_train(train_path: str, threshold: int, max_features: int = None) -> Tuple[FeatureStatistics, Feature2id]:
    statistics = FeatureStatistics()
    statistics.get_word_tag_pair_count(train_path)

    feature2id = Feature2id(statistics, threshold, max_features=max_features)
    feature2id.get_features_idx()
    feature2id.calc_represent_input_with_features()
    print(feature2id.n_total_features)

    for feat_class, idx in feature2id.feature_to_idx.items():
        print(feat_class, len(idx))
    return statistics, feature2id


def read_test(file_path: str, tagged: bool = True) -> List[Tuple[List[str], List[str]]]:
    """
    Reads a test/validation file.
    @param tagged: if True, expects `word_TAG` tokens; if False, expects plain words
    @return: list of (words, tags) tuples, each padded with ["*","*"] start and ["~"] end tokens
    """
    sentences = []
    with open(file_path, encoding="utf8") as f:
        for line in f:
            words, tags = ["*", "*"], ["*", "*"]
            for token in line.rstrip("\n").split():
                w, t = split_word_tag(token) if tagged else (token, "")
                words.append(w)
                tags.append(t)
            words.append("~")
            tags.append("~")
            sentences.append((words, tags))
    return sentences
