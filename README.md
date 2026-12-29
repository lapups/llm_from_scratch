# llm_from_scratch

A byte-level BPE tokenizer, a Transformer language model (RMSNorm, SwiGLU, RoPE,
causal multi-head attention), AdamW with a cosine schedule, a training loop with
checkpointing, and temperature / top-p decoding. Everything is implemented from
scratch on top of PyTorch tensor operations.

## Layout

    llm_from_scratch/
      bpe_tokenizer.py          BPE training
      tokenizer.py              encode / decode with special tokens
      tokenizer_experiments.py  compression, throughput, and `encode` (text -> uint16 .npy)
      train_bpe_tinystories.py  tokenizer training driver
      transformer/
        linear.py embedding.py RMSNorm.py swiglu.py RoPE.py
        Causal_MultiHead_SelfAttention.py transformer_block.py transformer_lm.py
        utils.py                softmax, scaled dot-product attention, cross-entropy
        optimizers.py           AdamW, cosine LR schedule, gradient clipping
        data.py                 random batch sampling from a memory-mapped token array
        checkpointing.py        save / load model + optimizer + iteration
        train.py                training loop (CLI flags mirror the TrainConfig dataclass)
        decoding.py             generate / generate_text
    out/                        trained tokenizers (vocab + merges)
    data/                       raw text and token arrays (not committed)

## Setup

    uv sync

## Tokenize a dataset

    uv run python -m llm_from_scratch.tokenizer_experiments encode \
        --tok out/TinyStoriesV2-GPT4-train \
        --data data/TinyStoriesV2-GPT4-valid.txt --out data/ts_valid.npy
    uv run python -m llm_from_scratch.tokenizer_experiments encode \
        --tok out/TinyStoriesV2-GPT4-train \
        --data data/TinyStoriesV2-GPT4-train.txt --out data/ts_train.npy

## Train

    uv run python -m llm_from_scratch.transformer.train \
        --train_data data/ts_train.npy --val_data data/ts_valid.npy \
        --out_dir checkpoints --no-use_wandb

Run with `--help` to see every flag. Resume with `--resume_from checkpoints/ckpt_XXXXXX.pt`.

## Guide

[How a Transformer Language Model Works](docs/transformer_lm_guide.md): a twenty-minute walkthrough of
every part of this model, with shapes, tiny numeric examples, a complete hand-computed six-token model,
the training loop, decoding, and the alternatives to each design choice.
