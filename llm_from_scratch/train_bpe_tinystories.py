import argparse
import os
import threading
import time

import psutil

from llm_from_scratch.bpe_tokenizer import (
    count_byte_pairs,
    count_file_pretokens,
    load_vocab_and_merges,
    save_vocab_and_merges,
    to_freq_table,
    train_bpe_from_table,
)


def watch_total_memory(peak: dict, stop: threading.Event) -> None:
    me = psutil.Process()
    while not stop.is_set():
        total = 0
        for proc in [me] + me.children(recursive=True):
            try:
                total += proc.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak["total_mb"] = max(peak["total_mb"], total / 2**20)
        stop.wait(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--chunk-mb", type=int, default=64)
    parser.add_argument("--selection", choices=["heap", "scan"], default="heap")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--out-dir", default="out")
    args = parser.parse_args()

    special_tokens = ["<|endoftext|>"]
    num_merges = args.vocab_size - 256 - len(special_tokens)

    peak = {"total_mb": 0.0}
    stop = threading.Event()
    watcher = threading.Thread(target=watch_total_memory, args=(peak, stop), daemon=True)
    watcher.start()

    start = time.time()
    worker_stats = []
    string_counts = count_file_pretokens(
        args.input_path, special_tokens, args.processes, args.chunk_mb * 2**20, worker_stats
    )
    freq_table = to_freq_table(string_counts)
    del string_counts
    pretok_done = time.time()
    start_pairs = len(count_byte_pairs(freq_table))
    vocab, merges = train_bpe_from_table(freq_table, num_merges, special_tokens, args.selection, args.progress_every)
    merges_done = time.time()

    stop.set()
    watcher.join()

    name = os.path.splitext(os.path.basename(args.input_path))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    vocab_path = os.path.join(args.out_dir, f"{name}_vocab.json")
    merges_path = os.path.join(args.out_dir, f"{name}_merges.txt")
    save_vocab_and_merges(vocab, merges, vocab_path, merges_path)
    assert load_vocab_and_merges(vocab_path, merges_path) == (vocab, merges), "save/load round trip failed"

    per_worker = {}
    for s in worker_stats:
        per_worker[s["pid"]] = max(per_worker.get(s["pid"], 0), s["peak_mb"])
    biggest_chunk_dict = max(s["distinct"] for s in worker_stats)

    specials = {t.encode("utf-8") for t in special_tokens}
    longest = max((t for t in vocab.values() if t not in specials), key=len)

    print(f"file: {args.input_path} ({os.path.getsize(args.input_path) / 2**20:.0f} MB)")
    print(
        f"processes: {args.processes} | chunks: {len(worker_stats)} | chunk size: {args.chunk_mb} MB | selection: {args.selection}"
    )
    print(f"pre-tokenization: {pretok_done - start:.1f} s")
    print(f"merges: {merges_done - pretok_done:.1f} s ({len(merges)} merges)")
    print(f"total: {merges_done - start:.1f} s")
    print(f"distinct pre-tokens: {len(freq_table)} (largest single-chunk dict: {biggest_chunk_dict})")
    print(f"distinct pairs at start of merging: {start_pairs}")
    print(
        f"per-worker peak memory: max {max(per_worker.values()):.0f} MB, mean {sum(per_worker.values()) / len(per_worker):.0f} MB over {len(per_worker)} process(es)"
    )
    print(f"total peak memory, all processes together: {peak['total_mb']:.0f} MB")
    print(f"longest token: {longest!r} ({len(longest)} bytes)")
    print(f"saved: {vocab_path}, {merges_path}")
