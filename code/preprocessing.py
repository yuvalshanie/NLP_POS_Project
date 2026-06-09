from scipy import sparse
from collections import OrderedDict, defaultdict
import numpy as np
from typing import Dict, Iterable, List, Optional, Tuple, Union

WORD = 0
TAG = 1

# History tuple: (c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word)
History = Tuple[str, str, str, str, str, str, str]

PREFIX_SUFFIX_MAX_LEN = 4
MODEL1_MAX_FEATURES = 10000

# A threshold of DROP effectively disables a feature class (no real feature
# count can ever reach it), so we can switch classes on/off purely through the
# threshold spec without touching the extraction code.
DROP = 10 ** 9

# Canonical order of feature classes. Used everywhere we need a stable iteration
# order (counting, index assignment, the per-class report).
FEATURE_CLASSES: Tuple[str, ...] = (
    "f100",       # current word + current tag
    "f101",       # suffix (len 1..4) + current tag
    "f102",       # prefix (len 1..4) + current tag
    "f103",       # prev-prev tag + prev tag + current tag  (tag trigram)
    "f104",       # prev tag + current tag                  (tag bigram)
    "f105",       # current tag                             (tag unigram)
    "f106",       # prev word + current tag
    "f107",       # next word + current tag
    "f108",       # prev-prev word + current tag            (optional)
    "f110",       # lowercased current word + current tag   (optional)
    "f_pw",       # prev tag + current word + current tag   (optional)
    "f_num",      # current word contains a digit
    "f_capfirst", # starts uppercase AND sentence-initial
    "f_midcap",   # starts uppercase AND not sentence-initial
    "f_capany",   # current word contains any uppercase
    "f_allcap",   # current word is all uppercase (has letters)
    "f_hyphen",   # current word contains a hyphen
    "f_shape",    # coarse word shape + current tag
    "f_len",      # capped word length + current tag        (optional)
)

# Feature classes whose key depends on the previous/prev-prev TAG. These are the
# only ones that change with the Viterbi DP state; everything else depends only
# on the current word and its surrounding words, so it can be scored once per
# position during inference.
TAG_CONTEXT_CLASSES = frozenset({"f103", "f104", "f_pw"})

ThresholdSpec = Union[int, Dict[str, int]]


def split_word_tag(token: str) -> Tuple[str, str]:
    """Split word_TAG safely even if the word itself contains underscores."""
    return tuple(token.rsplit("_", 1))


def word_suffixes(word: str) -> List[str]:
    max_len = min(PREFIX_SUFFIX_MAX_LEN, len(word))
    return [word[-i:] for i in range(1, max_len + 1)]


def word_prefixes(word: str) -> List[str]:
    max_len = min(PREFIX_SUFFIX_MAX_LEN, len(word))
    return [word[:i] for i in range(1, max_len + 1)]


def has_digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word)


def has_upper(word: str) -> bool:
    return any(ch.isupper() for ch in word)


def starts_upper(word: str) -> bool:
    return len(word) > 0 and word[0].isupper()


def is_all_caps(word: str) -> bool:
    return word.isupper() and any(ch.isalpha() for ch in word)


def has_hyphen(word: str) -> bool:
    return "-" in word


def word_shape(word: str) -> str:
    """
    Coarse orthographic shape: uppercase->X, lowercase->x, digit->d, anything
    else kept as-is. Consecutive identical symbols are collapsed so that
    'Anthropic' and 'Microsoft' share the shape 'Xx', and '1,234' -> 'd,d'.
    """
    shape: List[str] = []
    for ch in word:
        if ch.isupper():
            s = "X"
        elif ch.islower():
            s = "x"
        elif ch.isdigit():
            s = "d"
        else:
            s = ch
        if not shape or shape[-1] != s:
            shape.append(s)
    return "".join(shape)


def normalize_thresholds(threshold: ThresholdSpec) -> Dict[str, int]:
    """
    Accept either a single integer (applied uniformly to every feature class)
    or a partial/complete per-class dict. Classes missing from a dict default to
    DROP so that the provided dict fully controls the feature budget.
    """
    if isinstance(threshold, dict):
        return {fc: int(threshold.get(fc, DROP)) for fc in FEATURE_CLASSES}
    return {fc: int(threshold) for fc in FEATURE_CLASSES}


def feature_keys_for_history(history: History) -> Dict[str, List[Tuple]]:
    """
    Return, per feature class, the symbolic feature key(s) active for one history.
    This is the single source of truth for which features exist; both the counting
    pass and (implicitly, via the same helpers) the index lookup rely on it.
    """
    c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word = history
    sentence_initial = p_word == "*"
    cap_start = starts_upper(c_word)

    return {
        "f100": [(c_word, c_tag)],
        "f101": [(suf, c_tag) for suf in word_suffixes(c_word)],
        "f102": [(pre, c_tag) for pre in word_prefixes(c_word)],
        "f103": [(pp_tag, p_tag, c_tag)],
        "f104": [(p_tag, c_tag)],
        "f105": [(c_tag,)],
        "f106": [(p_word, c_tag)],
        "f107": [(n_word, c_tag)],
        "f108": [(pp_word, c_tag)],
        "f110": [(c_word.lower(), c_tag)],
        "f_pw": [(p_tag, c_word, c_tag)],
        "f_num": [(c_tag,)] if has_digit(c_word) else [],
        "f_capfirst": [(c_tag,)] if (cap_start and sentence_initial) else [],
        "f_midcap": [(c_tag,)] if (cap_start and not sentence_initial) else [],
        "f_capany": [(c_tag,)] if has_upper(c_word) else [],
        "f_allcap": [(c_tag,)] if is_all_caps(c_word) else [],
        "f_hyphen": [(c_tag,)] if has_hyphen(c_word) else [],
        "f_shape": [(word_shape(c_word), c_tag)],
        "f_len": [(min(len(c_word), 15), c_tag)],
    }


class FeatureStatistics:
    def __init__(self):
        self.n_total_features = 0
        self.feature_rep_dict: Dict[str, Dict[Tuple, int]] = {
            fc: defaultdict(int) for fc in FEATURE_CLASSES
        }
        self.tags = set()
        self.tags_counts = defaultdict(int)
        self.words_count = defaultdict(int)
        self.word_possible_tags = defaultdict(set)
        self.histories: List[History] = []

    def get_word_tag_pair_count(self, file_path: str,
                                enabled_classes: Optional[Iterable[str]] = None) -> None:
        """
        Read a tagged file and collect: tag set/counts, word counts, the per-word
        set of observed tags (tag dictionary), the list of MEMM histories, and the
        per-class feature counts.

        Each history is: (c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word).
        Counting is skipped for classes not in `enabled_classes`, which avoids
        building huge count tables for feature classes that are disabled anyway.
        """
        enabled = set(FEATURE_CLASSES) if enabled_classes is None else set(enabled_classes)

        with open(file_path, encoding="utf8") as f:
            for line in f:
                pairs = line.rstrip("\n").split()
                if not pairs:
                    continue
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

                    keys = feature_keys_for_history(hist)
                    for feat_class in enabled:
                        bucket = self.feature_rep_dict[feat_class]
                        for feat in keys[feat_class]:
                            bucket[feat] += 1


class Feature2id:
    def __init__(self, feature_statistics: FeatureStatistics, threshold: ThresholdSpec,
                 max_features: Optional[int] = None):
        """
        @param feature_statistics: the populated FeatureStatistics object
        @param threshold: a uniform int OR a per-class dict of minimum counts
        @param max_features: optional hard cap on the number of selected features
        """
        self.feature_statistics = feature_statistics
        self.thresholds = normalize_thresholds(threshold)
        self.max_features = max_features
        self.n_total_features = 0
        self.feature_to_idx: Dict[str, "OrderedDict[Tuple, int]"] = {
            fc: OrderedDict() for fc in FEATURE_CLASSES
        }
        self.histories_features = OrderedDict()
        self.small_matrix = sparse.csr_matrix
        self.big_matrix = sparse.csr_matrix

    def get_features_idx(self) -> None:
        """
        Assign indices to every feature whose count meets its class threshold.
        If the result still exceeds max_features (e.g. badly tuned thresholds),
        fall back to keeping the globally most frequent features so the hard cap
        is always respected.
        """
        candidates = []  # (count, class_order, feat_class, feat)
        for order, feat_class in enumerate(FEATURE_CLASSES):
            t = self.thresholds[feat_class]
            if t >= DROP:
                continue
            for feat, count in self.feature_statistics.feature_rep_dict[feat_class].items():
                if count >= t:
                    candidates.append((count, order, feat_class, feat))

        if self.max_features is not None and len(candidates) > self.max_features:
            print(f"WARNING: {len(candidates)} features exceed the cap of "
                  f"{self.max_features}; keeping the most frequent ones.")
            candidates.sort(key=lambda x: (-x[0], x[1], str(x[3])))
            candidates = candidates[:self.max_features]

        # Deterministic, class-grouped ordering of indices.
        candidates.sort(key=lambda x: (x[1], -x[0], str(x[3])))
        for count, _order, feat_class, feat in candidates:
            self.feature_to_idx[feat_class][feat] = self.n_total_features
            self.n_total_features += 1

        print(f"you have {self.n_total_features} features!")

    def calc_represent_input_with_features(self) -> None:
        """Build small_matrix (gold-tag histories) and big_matrix (all-tag histories) as sparse bool matrices."""
        tags = sorted(self.feature_statistics.tags)
        histories = self.feature_statistics.histories
        n_hist = len(histories)
        n_tags = len(tags)

        small_rows, small_cols = [], []
        big_rows, big_cols = [], []

        append_small_row, append_small_col = small_rows.append, small_cols.append
        append_big_row, append_big_col = big_rows.append, big_cols.append
        rep = represent_input_with_features
        fdict = self.feature_to_idx

        for small_r, hist in enumerate(histories):
            for col in rep(hist, fdict):
                append_small_row(small_r)
                append_small_col(col)

            c_word, _, p_word, p_tag, pp_word, pp_tag, n_word = hist
            base_big_r = small_r * n_tags
            for big_r_offset, y_tag in enumerate(tags):
                big_r = base_big_r + big_r_offset
                for col in rep((c_word, y_tag, p_word, p_tag, pp_word, pp_tag, n_word), fdict):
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


def word_feature_indices(c_word: str, c_tag: str, p_word: str, pp_word: str,
                         n_word: str, sentence_initial: bool,
                         d: Dict[str, Dict[Tuple, int]]) -> List[int]:
    """
    Active indices for every feature class that does NOT depend on the previous
    tags (everything except f103/f104/f_pw). Shared by training-time extraction
    and inference-time base scoring so the two can never drift apart.
    """
    feats: List[int] = []
    ap = feats.append

    idx = d["f100"].get((c_word, c_tag))
    if idx is not None:
        ap(idx)

    f101 = d["f101"]
    for suf in word_suffixes(c_word):
        idx = f101.get((suf, c_tag))
        if idx is not None:
            ap(idx)

    f102 = d["f102"]
    for pre in word_prefixes(c_word):
        idx = f102.get((pre, c_tag))
        if idx is not None:
            ap(idx)

    idx = d["f105"].get((c_tag,))
    if idx is not None:
        ap(idx)

    idx = d["f106"].get((p_word, c_tag))
    if idx is not None:
        ap(idx)

    idx = d["f107"].get((n_word, c_tag))
    if idx is not None:
        ap(idx)

    idx = d["f108"].get((pp_word, c_tag))
    if idx is not None:
        ap(idx)

    idx = d["f110"].get((c_word.lower(), c_tag))
    if idx is not None:
        ap(idx)

    if has_digit(c_word):
        idx = d["f_num"].get((c_tag,))
        if idx is not None:
            ap(idx)

    if starts_upper(c_word):
        cap_class = "f_capfirst" if sentence_initial else "f_midcap"
        idx = d[cap_class].get((c_tag,))
        if idx is not None:
            ap(idx)

    if has_upper(c_word):
        idx = d["f_capany"].get((c_tag,))
        if idx is not None:
            ap(idx)

    if is_all_caps(c_word):
        idx = d["f_allcap"].get((c_tag,))
        if idx is not None:
            ap(idx)

    if has_hyphen(c_word):
        idx = d["f_hyphen"].get((c_tag,))
        if idx is not None:
            ap(idx)

    idx = d["f_shape"].get((word_shape(c_word), c_tag))
    if idx is not None:
        ap(idx)

    idx = d["f_len"].get((min(len(c_word), 15), c_tag))
    if idx is not None:
        ap(idx)

    return feats


def represent_input_with_features(history: History,
                                  dict_of_dicts: Dict[str, Dict[Tuple, int]]) -> List[int]:
    """
    All active feature indices for a full history: the current-word features plus
    the tag-context features (f104 bigram, f103 trigram, optional f_pw).
    """
    c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word = history
    feats = word_feature_indices(
        c_word, c_tag, p_word, pp_word, n_word, p_word == "*", dict_of_dicts
    )
    ap = feats.append

    idx = dict_of_dicts["f104"].get((p_tag, c_tag))
    if idx is not None:
        ap(idx)

    idx = dict_of_dicts["f103"].get((pp_tag, p_tag, c_tag))
    if idx is not None:
        ap(idx)

    idx = dict_of_dicts["f_pw"].get((p_tag, c_word, c_tag))
    if idx is not None:
        ap(idx)

    return feats


def preprocess_train(train_path: str, threshold: ThresholdSpec,
                     max_features: Optional[int] = None) -> Tuple[FeatureStatistics, Feature2id]:
    thresholds = normalize_thresholds(threshold)
    enabled = {fc for fc, t in thresholds.items() if t < DROP}

    statistics = FeatureStatistics()
    statistics.get_word_tag_pair_count(train_path, enabled_classes=enabled)

    feature2id = Feature2id(statistics, thresholds, max_features=max_features)
    feature2id.get_features_idx()
    feature2id.calc_represent_input_with_features()

    print(f"Total selected features: {feature2id.n_total_features}")
    for feat_class in FEATURE_CLASSES:
        n = len(feature2id.feature_to_idx[feat_class])
        if n:
            print(f"  {feat_class}: {n}")
    return statistics, feature2id


def read_test(file_path: str, tagged: bool = True) -> List[Tuple[List[str], List[str]]]:
    """
    Read a test/validation file.
    @param tagged: if True, expects `word_TAG` tokens; if False, expects plain words
    @return: list of (words, tags) tuples, each padded with ["*","*"] start and ["~"] end tokens
    """
    sentences = []
    with open(file_path, encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            words, tags = ["*", "*"], ["*", "*"]
            for token in line.rstrip("\n").split():
                w, t = split_word_tag(token) if tagged else (token, "")
                words.append(w)
                tags.append(t)
            words.append("~")
            tags.append("~")
            sentences.append((words, tags))
    return sentences
