# -*- coding: utf-8 -*-
"""
Benchmark & Data Generators for Project 1 (C3):
  1. Interleaved Noisy S_5 Permutation + Natural-Language Chatter Suite:
       - Embeds 2-token ordered swap commands (`SWAP_CMD`, `PERM_ID`) and query probes (`QUERY_SLOT`)
         inside 90% natural-language text tokens (WikiText-103 / FineWeb-Edu BPE stream or fallback corpus),
         including adversarial 'false-alarm' prefixes (`SWAP_CMD` followed by filler noise instead of `PERM_ID`)!
       - Variable span randomization (`32..L_train`) prevents Mamba bulk shortcut memorization.
       - Evaluates BOTH natural-language cross-entropy perplexity AND 1x, 2x, 4x, 8x, 16x OOD state tracking!
"""
from __future__ import annotations
import itertools
import numpy as np

# All 120 permutations of 5 items (S_5) and the 60 even permutations (A_5, non-solvable NC^1 complete!)
ALL_S5_PERMS = list(itertools.permutations(range(5)))
PERM_TO_IDX = {p: i for i, p in enumerate(ALL_S5_PERMS)}

# 10 adjacent/pair transpositions (i < j) generating S_5 via 2-token commands: [CMD_SWAP_i, ARG_WITH_j]
PAIR_SWAPS = [(i, j) for i in range(5) for j in range(i + 1, 5)]  # 10 distinct transpositions


def compose_perm(p_new: tuple[int, ...], p_curr: tuple[int, ...]) -> tuple[int, ...]:
    """Apply permutation p_new after p_curr: out[k] = p_curr[p_new[k]]."""
    return tuple(p_curr[i] for i in p_new)


def apply_transposition(state: list[int], i: int, j: int) -> None:
    state[i], state[j] = state[j], state[i]


class InterleavedS5LanguageDataset:
    """
    Generates mixed batches testing the exact real-world failure mode of Mamba-2 & DeltaProduct:
      - 88%-92% of tokens come from real continuous English text streams (predicting next BPE token).
      - Sparse 2-token ordered commands `[TOK_SWAP_PREFIX + i, TOK_SWAP_ARG + j]` swap variables `i` and `j`
        in a 5-variable register `[0, 1, 2, 3, 4]`.
      - Adversarial false-alarm chatter: single `[TOK_SWAP_PREFIX + i]` followed by normal text MUST NOT swap!
      - Periodic `[TOK_QUERY_POS + pos]` asks which item currently sits at slot `pos` (target in `TOK_ANS_0..4`).
    """

    def __init__(self, text_tokens: np.ndarray, base_vocab_size: int = 8192):
        self.text_tokens = np.asarray(text_tokens, dtype=np.int64) % base_vocab_size
        self.base_vocab_size = base_vocab_size
        # Reserve 20 special control tokens at top of vocabulary
        self.tok_swap_prefix = base_vocab_size          # + 0..4 (first token of 2-token swap phrase)
        self.tok_swap_arg = base_vocab_size + 5         # + 0..4 (second token completing swap(i, j))
        self.tok_query = base_vocab_size + 10           # + 0..4 (query which item is in slot k)
        self.tok_ans = base_vocab_size + 15             # + 0..4 (ground-truth item 0..4)
        self.total_vocab_size = base_vocab_size + 20

    @classmethod
    def from_wikitext_or_synthetic(
        cls, base_vocab_size: int = 8192, min_tokens: int = 2_400_000, split: str = "train"
    ):
        """Loads real WikiText-2 (`train` or held-out `validation`/`test`) via HuggingFace `datasets`."""
        try:
            from datasets import load_dataset
            from transformers import AutoTokenizer

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            tok = AutoTokenizer.from_pretrained("gpt2")
            ids = []
            for row in ds:
                txt = row["text"].strip()
                if txt:
                    ids.extend(tok.encode(txt))
                if len(ids) >= min_tokens:
                    break
            arr = np.asarray(ids[:min_tokens], dtype=np.int64) % base_vocab_size
            return cls(arr, base_vocab_size=base_vocab_size), True
        except Exception:
            seed = 42 if split == "train" else 999
            rng = np.random.default_rng(seed)
            probs = 1.0 / (np.arange(1, base_vocab_size + 1) ** 1.05)
            probs /= probs.sum()
            n_tok = min(min_tokens, 500_000) if split == "train" else 120_000
            arr = rng.choice(base_vocab_size, size=n_tok, p=probs).astype(np.int64)
            return cls(arr, base_vocab_size=base_vocab_size), False

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        swap_prob: float = 0.04,
        false_alarm_prob: float = 0.02,
        min_query_gap: int = 32,
        max_query_gap: int | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Returns:
          input_ids:    [B, seq_len]
          lm_targets:   [B, seq_len] (-100 on control tokens, next-word ID on natural language tokens)
          state_targets:[B, seq_len] (-100 everywhere except immediately at query positions!)
        """
        if max_query_gap is None:
            max_query_gap = max(min_query_gap + 1, seq_len - 8)

        inp = np.zeros((batch_size, seq_len), dtype=np.int64)
        lm_tgt = np.full((batch_size, seq_len), -100, dtype=np.int64)
        st_tgt = np.full((batch_size, seq_len), -100, dtype=np.int64)
        N_txt = len(self.text_tokens) - seq_len - 10

        rands = rng.random((batch_size, seq_len))
        for b in range(batch_size):
            offset = int(rng.integers(0, max(1, N_txt)))
            txt_slice = self.text_tokens[offset : offset + seq_len + 4]
            reg = [0, 1, 2, 3, 4]
            next_query_t = int(rng.integers(min_query_gap, min(seq_len - 2, max_query_gap) + 1))
            t = 0
            txt_ptr = 0
            while t < seq_len:
                if t == next_query_t and t < seq_len:
                    q_slot = int(rng.integers(0, 5))
                    inp[b, t] = self.tok_query + q_slot
                    st_tgt[b, t] = self.tok_ans + reg[q_slot]
                    # Zero ground-truth answer leak into input_ids: state must be tracked purely from swaps!
                    gap = int(rng.integers(min_query_gap, max(min_query_gap + 1, min(max_query_gap, seq_len - t))))
                    next_query_t = t + 1 + gap
                    t += 1
                elif t + 1 < seq_len and t + 2 < next_query_t and rands[b, t] < swap_prob:
                    i, j = PAIR_SWAPS[int(rng.integers(0, len(PAIR_SWAPS)))]
                    if rands[b, t + 1] < 0.5:
                        i, j = j, i
                    inp[b, t] = self.tok_swap_prefix + i
                    inp[b, t + 1] = self.tok_swap_arg + j
                    apply_transposition(reg, i, j)
                    t += 2
                elif t + 1 < seq_len and t + 2 < next_query_t and rands[b, t] < (swap_prob + false_alarm_prob):
                    # Adversarial 1-token false-alarm prefix followed immediately by normal English text!
                    i = int(rng.integers(0, 5))
                    inp[b, t] = self.tok_swap_prefix + i
                    inp[b, t + 1] = txt_slice[txt_ptr]
                    txt_ptr += 1
                    t += 2
                else:
                    inp[b, t] = txt_slice[txt_ptr]
                    lm_tgt[b, t] = txt_slice[txt_ptr + 1]
                    txt_ptr += 1
                    t += 1

        return {"input_ids": inp, "lm_targets": lm_tgt, "state_targets": st_tgt}
