"""Section 2.7 experiments.

  compress    compression ratio (bytes/token) on 10 sampled documents, including the cross-corpus case
  throughput  bytes/second of one process, and the time to tokenize the Pile (825 GB)
  encode      encode a whole dataset into a uint16 NumPy array (.npy), in parallel, with flat memory

A tokenizer is named by the prefix the training driver saved it under, e.g. out/owt_train
means out/owt_train_vocab.json + out/owt_train_merges.txt.
"""

import argparse
import math
import multiprocessing
import os
import random
import time
from array import array

import numpy as np

from llm_from_scratch.bpe_tokenizer import find_chunk_boundaries
from llm_from_scratch.tokenizer import Tokenizer

SPECIAL_TOKENS = ["<|endoftext|>"]
PILE_BYTES = 825 * 10**9


def load_tokenizer(prefix: str) -> Tokenizer:
    return Tokenizer.from_files(f"{prefix}_vocab.json", f"{prefix}_merges.txt", SPECIAL_TOKENS)


def sample_documents(path: str, n: int, seed: int, read_mb: int = 50) -> list[str]:
    with open(path, "rb") as f:
        data = f.read(read_mb * 2**20)
    last = data.rfind(b"<|endoftext|>")
    if last > 0:
        data = data[:last]  # drop the document that was cut off by read_mb
    docs = [d.strip() for d in data.decode("utf-8", errors="ignore").split("<|endoftext|>")]
    docs = [d for d in docs if d]
    return random.Random(seed).sample(docs, min(n, len(docs)))


def compression_ratio(tokenizer: Tokenizer, docs: list[str]) -> tuple[float, int, int]:
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    n_tokens = sum(len(tokenizer.encode(d)) for d in docs)
    return n_bytes / n_tokens, n_bytes, n_tokens


def show_tokens(tokenizer: Tokenizer, text: str, limit: int = 30) -> str:
    ids = tokenizer.encode(text)[:limit]
    return " | ".join(repr(tokenizer.decode([i]))[1:-1] for i in ids)


def cmd_compress(args) -> None:
    ts_tok, owt_tok = load_tokenizer(args.ts), load_tokenizer(args.owt)
    ts_docs = sample_documents(args.ts_data, args.n_docs, args.seed)
    owt_docs = sample_documents(args.owt_data, args.n_docs, args.seed)

    print(f"{len(ts_docs)} TinyStories docs, {len(owt_docs)} OpenWebText docs (seed {args.seed})\n")
    print(f"{'tokenizer':<22}{'documents':<14}{'bytes':>10}{'tokens':>10}{'bytes/token':>13}")
    for tok_name, tok in [(f"TinyStories {len(ts_tok.vocab):,}", ts_tok), (f"OpenWebText {len(owt_tok.vocab):,}", owt_tok)]:
        for doc_name, docs in [("TinyStories", ts_docs), ("OpenWebText", owt_docs)]:
            ratio, n_bytes, n_tokens = compression_ratio(tok, docs)
            print(f"{tok_name:<22}{doc_name:<14}{n_bytes:>10}{n_tokens:>10}{ratio:>13.2f}")

    example = owt_docs[0][:300]
    print("\nfirst tokens of an OpenWebText document:")
    print("  TinyStories tokenizer:", show_tokens(ts_tok, example))
    print("  OpenWebText tokenizer:", show_tokens(owt_tok, example))


def cmd_throughput(args) -> None:
    tok = load_tokenizer(args.tok)
    with open(args.data, "rb") as f:
        data = f.read(args.mb * 2**20)
    last = data.rfind(b"<|endoftext|>")
    if last > 0:
        data = data[:last]
    text = data.decode("utf-8", errors="ignore")
    n_bytes = len(text.encode("utf-8"))

    start = time.perf_counter()
    n_tokens = len(tok.encode(text))
    seconds = time.perf_counter() - start

    rate = n_bytes / seconds
    print(f"encoded {n_bytes / 1e6:.1f} MB into {n_tokens} tokens in {seconds:.1f} s")
    print(f"throughput, one process: {rate / 1e6:.2f} MB/s")
    for procs in (1, args.processes):
        hours = PILE_BYTES / (rate * procs) / 3600
        print(f"the Pile (825 GB) with {procs:>2} process(es): {hours:,.0f} hours ({hours / 24:,.1f} days)")


_WORKER_TOKENIZER = None


def _init_worker(prefix: str) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = load_tokenizer(prefix)


def _encode_chunk(job: tuple) -> tuple[int, int]:
    index, input_path, start, end, part_path = job
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    ids = array("H")  # 2 bytes per token; raises OverflowError if an ID does not fit in uint16
    for piece_ids in _WORKER_TOKENIZER.encode_pieces(text):
        ids.extend(piece_ids)
    with open(part_path, "wb") as f:
        ids.tofile(f)
    return index, len(ids)


def cmd_encode(args) -> None:
    tok = load_tokenizer(args.tok)
    largest_id = max(tok.vocab)
    assert largest_id < 2**16, f"token ID {largest_id} does not fit in uint16"

    file_size = os.path.getsize(args.data)
    num_chunks = max(args.processes, math.ceil(file_size / (args.chunk_mb * 2**20)))
    with open(args.data, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, SPECIAL_TOKENS[0].encode("utf-8"))
    jobs = [
        (i, args.data, start, end, f"{args.out}.part{i:05d}")
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
    ]

    started = time.time()
    counts = {}
    done_bytes = 0

    def record(result: tuple[int, int]) -> None:
        nonlocal done_bytes
        index, n_tokens = result
        counts[index] = n_tokens
        done_bytes += jobs[index][3] - jobs[index][2]
        elapsed = time.time() - started
        print(f"  {len(counts)}/{len(jobs)} chunks, {done_bytes / 2**20:,.0f} MB, {done_bytes / 2**20 / elapsed:.1f} MB/s", flush=True)

    if args.processes < 2 or len(jobs) == 1:
        _init_worker(args.tok)
        for job in jobs:
            record(_encode_chunk(job))
    else:
        with multiprocessing.Pool(min(args.processes, len(jobs)), initializer=_init_worker, initargs=(args.tok,)) as pool:
            for result in pool.imap_unordered(_encode_chunk, jobs):
                record(result)

    total = sum(counts.values())
    out = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.uint16, shape=(total,))
    pos = 0
    for i, job in enumerate(jobs):
        part = np.fromfile(job[4], dtype=np.uint16)
        out[pos : pos + len(part)] = part
        pos += len(part)
        os.remove(job[4])
    out.flush()
    del out

    seconds = time.time() - started
    print(f"saved {args.out}: {total:,} tokens, {total * 2 / 2**20:,.0f} MB")
    print(f"{file_size / 2**20:,.0f} MB of text in {seconds:.0f} s ({file_size / 2**20 / seconds:.1f} MB/s), "
          f"{file_size / total:.2f} bytes/token")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compress")
    p.add_argument("--ts", required=True, help="TinyStories tokenizer prefix")
    p.add_argument("--owt", required=True, help="OpenWebText tokenizer prefix")
    p.add_argument("--ts-data", required=True)
    p.add_argument("--owt-data", required=True)
    p.add_argument("--n-docs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_compress)

    p = sub.add_parser("throughput")
    p.add_argument("--tok", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--mb", type=int, default=20)
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.set_defaults(func=cmd_throughput)

    p = sub.add_parser("encode")
    p.add_argument("--tok", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--chunk-mb", type=int, default=16)
    p.set_defaults(func=cmd_encode)

    args = parser.parse_args()
    args.func(args)
