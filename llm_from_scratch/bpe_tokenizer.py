import heapq
import json
import math
import multiprocessing
import os
import resource
from typing import BinaryIO

import regex as re

EOT = "<|endoftext|>"
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

CHUNKING_MIN_BYTES = 1 << 20  # files under 1 MB are read in one piece
MAX_CHUNK_BYTES = 64 << 20  # no chunk bigger than 64 MB, so memory stays flat on big files


# ---------------------------------------------------------------------------
# Splitting and pre-tokenization
# ---------------------------------------------------------------------------


def split_on_sp_tokens(text: str, sp_tokens: list) -> list[str]:
    if not sp_tokens:
        return [text]

    tokens = sorted(sp_tokens, key=len, reverse=True)

    pattern = "|".join(re.escape(t) for t in tokens)

    return re.split(pattern, text)


def to_byte_tuple(pretoken: str) -> tuple[bytes, ...]:
    return tuple(bytes([b]) for b in pretoken.encode("utf-8"))


def count_pretoken_strings(segments: list[str]) -> dict[str, int]:
    counts = {}
    for segment in segments:
        for match in re.finditer(PAT, segment):
            pretoken = match.group()
            if pretoken in counts:
                counts[pretoken] += 1
            else:
                counts[pretoken] = 1
    return counts


def to_freq_table(string_counts: dict[str, int]) -> dict[tuple[bytes, ...], int]:
    freq_table = {}
    for pretoken, count in string_counts.items():
        key = to_byte_tuple(pretoken)
        if key in freq_table:
            freq_table[key] += count
        else:
            freq_table[key] = count
    return freq_table


# ---------------------------------------------------------------------------
# Chunking and multiprocessing
# ---------------------------------------------------------------------------


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """Staff helper from cs336_basics/pretokenization_example.py, copied verbatim."""
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)

            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def count_chunk(job: tuple) -> tuple[dict[str, int], int, float]:
    input_path, start, end, special_tokens = job
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    segments = split_on_sp_tokens(text, special_tokens)
    counts = count_pretoken_strings(segments)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return counts, os.getpid(), peak_mb


def add_counts(totals: dict[str, int], counts: dict[str, int]) -> None:
    for pretoken, count in counts.items():
        if pretoken in totals:
            totals[pretoken] += count
        else:
            totals[pretoken] = count


def count_file_pretokens(
    input_path: str,
    special_tokens: list[str],
    num_processes: int,
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
    stats: list | None = None,
) -> dict[str, int]:
    file_size = os.path.getsize(input_path)

    if not special_tokens or file_size < CHUNKING_MIN_BYTES:
        boundaries = [0, file_size]
    else:
        num_chunks = max(num_processes, math.ceil(file_size / max_chunk_bytes))
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_chunks, special_tokens[0].encode("utf-8"))

    jobs = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]

    totals = {}

    def collect(result: tuple) -> None:
        counts, pid, peak_mb = result
        add_counts(totals, counts)
        if stats is not None:
            stats.append({"pid": pid, "peak_mb": peak_mb, "distinct": len(counts)})

    if num_processes < 2 or len(jobs) == 1:
        for job in jobs:
            collect(count_chunk(job))
    else:
        with multiprocessing.Pool(min(num_processes, len(jobs))) as pool:
            for result in pool.imap(count_chunk, jobs):
                collect(result)
    return totals


# ---------------------------------------------------------------------------
# Merges
# ---------------------------------------------------------------------------


def count_byte_pairs(freq_table: dict[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    pair_counts = {}
    for word, count in freq_table.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            if pair in pair_counts:
                pair_counts[pair] += count
            else:
                pair_counts[pair] = count

    return pair_counts


def find_best_pair(pair_counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    return max(pair_counts, key=lambda pair: (pair_counts[pair], pair))


class Descending:
    """Wraps a pair so that heapq (a min-heap) pops the lexicographically GREATER pair first."""

    __slots__ = ("pair",)

    def __init__(self, pair: tuple[bytes, bytes]):
        self.pair = pair

    def __lt__(self, other: "Descending") -> bool:
        return self.pair > other.pair


def build_heap(pair_counts: dict[tuple[bytes, bytes], int]) -> list:
    heap = [(-count, Descending(pair)) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    return heap


def pop_best_pair(heap: list, pair_counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    """Every live pair has at least one heap entry whose count is >= its current count.
    Entries for dead pairs are dropped; entries that are too high are re-pushed with the current count."""
    while True:
        neg_count, wrapped = heapq.heappop(heap)
        current = pair_counts.get(wrapped.pair)
        if current is None:
            continue
        if current == -neg_count:
            return wrapped.pair
        heapq.heappush(heap, (-current, wrapped))


def merge_word(word: tuple[bytes, ...], pair: tuple[bytes, bytes], merged: bytes) -> tuple[bytes, ...]:
    new_word = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
            new_word.append(merged)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)


def build_pair_index(
    freq_table: dict[tuple[bytes, ...], int],
) -> dict[tuple[bytes, bytes], list[tuple[bytes, ...]]]:
    """pair -> list of words containing it. Lists are cheaper than sets; entries for words that
    no longer exist are left behind and skipped when the list is read."""
    pair_index = {}
    for word in freq_table:
        for pair in dict.fromkeys(zip(word, word[1:])):
            if pair in pair_index:
                pair_index[pair].append(word)
            else:
                pair_index[pair] = [word]
    return pair_index


def apply_merge(
    freq_table: dict[tuple[bytes, ...], int],
    pair: tuple[bytes, bytes],
    pair_counts: dict[tuple[bytes, bytes], int],
    pair_index: dict[tuple[bytes, bytes], list[tuple[bytes, ...]]],
) -> set[tuple[bytes, bytes]]:
    """Merges `pair` in every word that contains it. Returns the pairs whose counts went up."""
    merged = pair[0] + pair[1]
    delta = {}
    for word in pair_index.pop(pair, []):
        if word not in freq_table:
            continue
        new_word = merge_word(word, pair, merged)
        if new_word == word:
            continue
        count = freq_table.pop(word)

        for old_pair in zip(word, word[1:]):
            pair_counts[old_pair] -= count
            delta[old_pair] = delta.get(old_pair, 0) - count
            if pair_counts[old_pair] == 0:
                del pair_counts[old_pair]
                pair_index.pop(old_pair, None)

        for new_pair in zip(new_word, new_word[1:]):
            if new_pair in pair_counts:
                pair_counts[new_pair] += count
            else:
                pair_counts[new_pair] = count
            delta[new_pair] = delta.get(new_pair, 0) + count

        for new_pair in dict.fromkeys(zip(new_word, new_word[1:])):
            if new_pair in pair_index:
                pair_index[new_pair].append(new_word)
            else:
                pair_index[new_pair] = [new_word]

        if new_word in freq_table:
            freq_table[new_word] += count
        else:
            freq_table[new_word] = count

    return {p for p, d in delta.items() if d > 0}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_bpe_from_table(
    freq_table: dict[tuple[bytes, ...], int],
    num_merges: int,
    special_tokens: list[str],
    selection: str = "heap",
    progress_every: int = 0,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    freq_table = dict(freq_table)
    pair_counts = count_byte_pairs(freq_table)
    pair_index = build_pair_index(freq_table)

    heap = build_heap(pair_counts) if selection == "heap" else []

    merges = []
    scan_work = 0
    for round_number in range(num_merges):
        if not pair_counts:
            break
        scan_work += len(pair_counts)
        if selection == "heap":
            best = pop_best_pair(heap, pair_counts)
        else:
            best = find_best_pair(pair_counts)
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]
        increased = apply_merge(freq_table, best, pair_counts, pair_index)
        if selection == "heap":
            for pair in increased:
                if pair in pair_counts:
                    heapq.heappush(heap, (-pair_counts[pair], Descending(pair)))
            if len(heap) > 2 * len(pair_counts) + 100_000:
                heap = build_heap(pair_counts)
        # assert pair_counts == count_byte_pairs(freq_table)
        if progress_every and (round_number + 1) % progress_every == 0:
            print(f"  merge {round_number + 1}/{num_merges}: {len(pair_counts)} distinct pairs, heap {len(heap)}", flush=True)

    if progress_every:
        print(f"  scan work (sum of distinct pairs over all rounds): {scan_work}", flush=True)

    return vocab, merges


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    num_merges = vocab_size - 256 - len(special_tokens)
    if num_merges < 0:
        raise ValueError(
            f"vocab_size={vocab_size} is too small: the 256 bytes and "
            f"{len(special_tokens)} special token(s) already need {256 + len(special_tokens)}"
        )

    if num_processes is None:
        num_processes = os.cpu_count() or 1

    string_counts = count_file_pretokens(input_path, special_tokens, num_processes)
    freq_table = to_freq_table(string_counts)
    del string_counts
    return train_bpe_from_table(freq_table, num_merges, special_tokens)


# ---------------------------------------------------------------------------
# Saving and loading (same format as the GPT-2 fixtures in tests/)
# ---------------------------------------------------------------------------


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Copied from tests/common.py: one printable character per byte value."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def save_vocab_and_merges(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: str,
    merges_path: str,
) -> None:
    byte_encoder = gpt2_bytes_to_unicode()

    def to_str(token: bytes) -> str:
        return "".join(byte_encoder[b] for b in token)

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({to_str(token): token_id for token_id, token in vocab.items()}, f, ensure_ascii=False, indent=0)

    with open(merges_path, "w", encoding="utf-8") as f:
        for first, second in merges:
            f.write(f"{to_str(first)} {to_str(second)}\n")


def load_vocab_and_merges(
    vocab_path: str,
    merges_path: str,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    byte_decoder = {char: b for b, char in gpt2_bytes_to_unicode().items()}

    def to_bytes(text: str) -> bytes:
        return bytes(byte_decoder[char] for char in text)

    with open(vocab_path, encoding="utf-8") as f:
        vocab = {token_id: to_bytes(token) for token, token_id in json.load(f).items()}

    merges = []
    with open(merges_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if len(parts) == 2:
                merges.append((to_bytes(parts[0]), to_bytes(parts[1])))

    return vocab, merges
