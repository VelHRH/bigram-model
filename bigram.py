import torch
from config import BEGINNING_CHAR


def count_bigrams(names: list[str], char_to_index: dict[str, int]) -> torch.Tensor:
    alphabet_size = len(char_to_index)
    bigram_counts = torch.zeros((alphabet_size, alphabet_size), dtype=torch.int32)
    for name in names:
        chars = [BEGINNING_CHAR] + list(name) + [BEGINNING_CHAR]
        for ch1, ch2 in zip(chars, chars[1:]):
            ix1 = char_to_index[ch1]
            ix2 = char_to_index[ch2]
            bigram_counts[ix1, ix2] += 1
    return bigram_counts


def bigram_probabilities(bigram_counts: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    counts = bigram_counts.to(torch.float32)
    if smoothing != 0.0:
        counts = counts + float(smoothing)

    row_sums = counts.sum(dim=1, keepdim=True)

    row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
    return counts / row_sums
