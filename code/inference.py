import numpy as np
from typing import Dict, List
from scipy.special import logsumexp
from preprocessing import read_test, word_feature_indices, Feature2id
from tqdm import tqdm

NEG_INF = -np.inf


class MEMMDecoder:
    """
    Exact MEMM Viterbi decoder.

    The expensive, repeated work is precomputed once per model:
      * the tag-context score tables f104 (prev tag, cur tag) and f103
        (prev-prev tag, prev tag, cur tag), which do not depend on the word;
      * a per-word tag dictionary restricting known words to tags seen in training.

    For every sentence position we only score the current-word features (which do
    depend on the word) and then add the cached tag-context tables, so decoding is
    a sequence of small numpy operations rather than millions of dict lookups.
    """

    def __init__(self, weights: np.ndarray, feature2id: Feature2id):
        self.weights = weights
        self.feature2id = feature2id
        self.d = feature2id.feature_to_idx
        stats = feature2id.feature_statistics

        # Current (predictable) tags: real tags only, never the padding symbols.
        self.cur_tags: List[str] = sorted(t for t in stats.tags if t not in {"*", "~"})
        self.n_cur = len(self.cur_tags)

        # Context tags additionally allow "*" as a previous / prev-prev tag.
        self.ctx_tags: List[str] = ["*"] + self.cur_tags
        self.n_ctx = len(self.ctx_tags)
        self.ctx_index = {t: i for i, t in enumerate(self.ctx_tags)}
        self.start_ctx = self.ctx_index["*"]
        self.cur_index = {t: i for i, t in enumerate(self.cur_tags)}

        self.word_possible_tags = stats.word_possible_tags

        # f104: prev tag (ctx) x cur tag.
        self.bi = np.zeros((self.n_ctx, self.n_cur))
        for (p_tag, c_tag), idx in self.d["f104"].items():
            pi = self.ctx_index.get(p_tag)
            ci = self.cur_index.get(c_tag)
            if pi is not None and ci is not None:
                self.bi[pi, ci] = weights[idx]

        # f103: prev-prev tag (ctx) x prev tag (ctx) x cur tag.
        self.tri = np.zeros((self.n_ctx, self.n_ctx, self.n_cur))
        for (pp_tag, p_tag, c_tag), idx in self.d["f103"].items():
            ppi = self.ctx_index.get(pp_tag)
            pi = self.ctx_index.get(p_tag)
            ci = self.cur_index.get(c_tag)
            if ppi is not None and pi is not None and ci is not None:
                self.tri[ppi, pi, ci] = weights[idx]

        # Optional f_pw (prev tag + current word + cur tag) is word-dependent, so
        # it is only handled per position, and only if the class is in use.
        self.use_pw = len(self.d["f_pw"]) > 0

        self._allowed_cache: Dict[str, np.ndarray] = {}

    def _allowed_mask(self, word: str) -> np.ndarray:
        """Boolean mask over cur_tags: which tags this word may take."""
        cached = self._allowed_cache.get(word)
        if cached is not None:
            return cached

        seen = self.word_possible_tags.get(word)
        mask = np.zeros(self.n_cur, dtype=bool)
        if seen:
            for t in seen:
                ci = self.cur_index.get(t)
                if ci is not None:
                    mask[ci] = True
        if not mask.any():
            # Unknown word (or only padding tags observed): allow every tag.
            mask[:] = True
        self._allowed_cache[word] = mask
        return mask

    def _base_scores(self, c_word: str, p_word: str, pp_word: str, n_word: str,
                     sentence_initial: bool) -> np.ndarray:
        """Score of current-word (non tag-context) features for every cur tag."""
        base = np.zeros(self.n_cur)
        w = self.weights
        d = self.d
        for ci, c_tag in enumerate(self.cur_tags):
            cols = word_feature_indices(c_word, c_tag, p_word, pp_word, n_word,
                                        sentence_initial, d)
            if cols:
                base[ci] = w[cols].sum()
        return base

    def _pw_table(self, c_word: str) -> np.ndarray:
        """f_pw scores: prev tag (ctx) x cur tag, for the given current word."""
        table = np.zeros((self.n_ctx, self.n_cur))
        f_pw = self.d["f_pw"]
        if not f_pw:
            return table
        for pi, p_tag in enumerate(self.ctx_tags):
            for ci, c_tag in enumerate(self.cur_tags):
                idx = f_pw.get((p_tag, c_word, c_tag))
                if idx is not None:
                    table[pi, ci] = self.weights[idx]
        return table

    def decode(self, sentence: List[str]) -> List[str]:
        """
        sentence format: ["*", "*", w1, ..., wN, "~"].
        Returns the predicted tags [y1, ..., yN].
        """
        n = len(sentence) - 3  # number of real words
        if n <= 0:
            return []

        n_ctx, n_cur = self.n_ctx, self.n_cur

        # dp_prev[w, u] = best log-prob of a tag sequence whose last two tags are
        # (tag_{i-2}=w, tag_{i-1}=u). Before position 1 both are "*".
        dp_prev = np.full((n_ctx, n_ctx), NEG_INF)
        dp_prev[self.start_ctx, self.start_ctx] = 0.0

        backpointers: List[np.ndarray] = []

        for i in range(1, n + 1):
            c_word = sentence[i + 1]
            p_word = sentence[i]
            pp_word = sentence[i - 1]
            n_word = sentence[i + 2]
            sentence_initial = p_word == "*"

            base = self._base_scores(c_word, p_word, pp_word, n_word, sentence_initial)

            # S[w, u, v] = base[v] + bi[u, v] + tri[w, u, v] (+ pw[u, v]).
            uv = self.bi + base[None, :]
            if self.use_pw:
                uv = uv + self._pw_table(c_word)
            scores = self.tri + uv[None, :, :]

            # Normalize over ALL real tags (matches the training objective)...
            log_z = logsumexp(scores, axis=2)
            log_q = scores - log_z[:, :, None]

            # ...then restrict emissions to the word's allowed tags (tag dictionary).
            allowed = self._allowed_mask(c_word)
            if not allowed.all():
                log_q[:, :, ~allowed] = NEG_INF

            total = dp_prev[:, :, None] + log_q  # (w, u, v)
            best = total.max(axis=0)              # (u, v)
            arg = total.argmax(axis=0)            # (u, v) -> best w

            dp_cur = np.full((n_ctx, n_ctx), NEG_INF)
            bp = np.zeros((n_ctx, n_ctx), dtype=np.int32)
            # cur tag v maps to ctx column v + 1 (ctx_tags = ["*"] + cur_tags).
            dp_cur[:, 1:] = best
            bp[:, 1:] = arg
            backpointers.append(bp)
            dp_prev = dp_cur

        # Best final state (tag_{n-1}, tag_n).
        flat = int(np.argmax(dp_prev))
        u = flat // n_ctx
        v = flat % n_ctx

        tags_ctx = [0] * (n + 1)
        tags_ctx[n] = v
        if n >= 2:
            tags_ctx[n - 1] = u
        for i in range(n, 1, -1):
            w = int(backpointers[i - 1][u, v])
            if i - 2 >= 1:
                tags_ctx[i - 2] = w
            v = u
            u = w

        return [self.ctx_tags[tags_ctx[i]] for i in range(1, n + 1)]


# A tiny 1-slot cache so repeated memm_viterbi() calls over the same model reuse
# the precomputed tables instead of rebuilding them per sentence.
_decoder_cache: Dict[str, object] = {"key": None, "decoder": None}


def _get_decoder(weights: np.ndarray, feature2id: Feature2id) -> MEMMDecoder:
    key = (id(weights), id(feature2id))
    if _decoder_cache["key"] != key:
        _decoder_cache["key"] = key
        _decoder_cache["decoder"] = MEMMDecoder(weights, feature2id)
        _decoder_cache["_w"] = weights        # keep references alive
        _decoder_cache["_f"] = feature2id
    return _decoder_cache["decoder"]


def memm_viterbi(sentence: List[str], pre_trained_weights: np.ndarray,
                 feature2id: Feature2id, **_ignored) -> List[str]:
    """
    Exact MEMM Viterbi over one padded sentence.

    sentence format: ["*", "*", w1, ..., wN, "~"]
    return format:   ["*", y1, ..., yN]   (caller uses [1:] for the real tags)
    """
    decoder = _get_decoder(pre_trained_weights, feature2id)
    return ["*"] + decoder.decode(sentence)


def tag_all_test(test_path: str, pre_trained_weights: np.ndarray, feature2id: Feature2id,
                 predictions_path: str, tagged: bool = False) -> None:
    """
    Tag every sentence in test_path and write `word_TAG` lines to predictions_path.
    @param tagged: True for `.wtag` inputs, False for plain `.words` files.
    """
    test = read_test(test_path, tagged=tagged)
    decoder = _get_decoder(pre_trained_weights, feature2id)

    with open(predictions_path, "w", encoding="utf8") as output_file:
        for sentence, _tags in tqdm(test, total=len(test)):
            pred = decoder.decode(sentence)
            words = sentence[2:-1]
            output_file.write(" ".join(f"{word}_{tag}" for word, tag in zip(words, pred)))
            output_file.write("\n")


def accuracy_on_tagged_file(test_path: str, pre_trained_weights: np.ndarray,
                            feature2id: Feature2id) -> float:
    """Word-level accuracy on a tagged `.wtag` file (e.g. test1.wtag)."""
    test = read_test(test_path, tagged=True)
    decoder = _get_decoder(pre_trained_weights, feature2id)

    correct = 0
    total = 0
    for words, gold_tags in tqdm(test, total=len(test)):
        pred_tags = decoder.decode(words)
        gold_real_tags = gold_tags[2:-1]
        for pred, gold in zip(pred_tags, gold_real_tags):
            correct += int(pred == gold)
            total += 1
    return correct / total if total else 0.0
