"""Deterministic common per-window cap for a fixed graph-token budget."""


def capped_counts(counts, budget):
    if budget < 0 or any(c < 0 for c in counts):
        raise ValueError('Negative token budget or window count')
    if sum(counts) <= budget:
        return list(counts), None
    if budget < sum(c > 0 for c in counts):
        raise ValueError('Budget cannot retain one triplet per nonempty window')
    lo, hi = 1, max(counts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(c, mid) for c in counts) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return [min(c, lo) for c in counts], lo
