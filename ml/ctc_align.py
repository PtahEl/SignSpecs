"""CTC forced alignment (Viterbi) in NumPy.

FSboard labels whole phrases, not frames. To train the per-frame static-letter model we align each
phrase to its frames with the trained FingerspellCTC model, then keep the frames that land on a
letter with high posterior (see train_static.py --labels-from-ctc).
"""
from __future__ import annotations

import numpy as np


def forced_align(log_probs: np.ndarray, target: list[int], blank: int = 0) -> np.ndarray | None:
    """log_probs (T, C), target label ids → per-frame label (T,) with 0 = blank, or None if T too short."""
    T = log_probs.shape[0]
    ext = [blank]
    for t in target:
        ext += [t, blank]
    S = len(ext)
    if T < len(target):
        return None
    neg = -1e30
    dp = np.full((T, S), neg)
    bp = np.zeros((T, S), dtype=np.int64)
    dp[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + log_probs[t, ext[s]]
            bp[t, s] = arg
    end = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= neg / 2:
        return None
    path = np.zeros(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = ext[s]
        s = bp[t, s]
    return path


def greedy_decode(log_probs: np.ndarray, blank: int = 0) -> tuple[list[int], list[float]]:
    """Best-path decode → (label ids, per-label confidence = mean max-prob over its frames)."""
    best = log_probs.argmax(-1)
    probs = np.exp(log_probs.max(-1))
    ids, confs, run = [], [], []
    prev = blank
    for t, k in enumerate(best):
        if k != prev and k != blank:
            if run:
                confs.append(float(np.mean(run)))
            ids.append(int(k))
            run = [probs[t]]
        elif k == prev and k != blank:
            run.append(probs[t])
        prev = k
    if run:
        confs.append(float(np.mean(run)))
    return ids, confs
