# Benchmarks

2026-12-30 · lm_eval 0.4.13 · zero-shot · bits per byte on {'tinystories': 500, 'openwebtext': 500} validation documents

| task | metric | chance | tinystories | openwebtext | gpt2-124M (reference) |
|---|---|---|---|---|---|
| hellaswag | acc_norm | 25% | 26.5 ± 0.4 | 26.3 ± 0.4 | 31.1 ± 0.5 |
| piqa | acc_norm | 50% | 52.7 ± 1.2 | 54.2 ± 1.2 | 62.5 ± 1.1 |
| arc_easy | acc_norm | 25% | 26.5 ± 0.9 | 33.2 ± 1.0 | 39.6 ± 1.0 |
| lambada_openai | acc | ~0% | 10.4 ± 0.4 | 6.7 ± 0.3 | 32.5 ± 0.7 |
| lambada_openai | perplexity |  | 33,682 | 2,758 | 40.061 |
| blimp | acc | 50% | 58.7 ± 0.2 | 72.8 ± 0.2 | 82.1 ± 0.1 |
| wikitext | bits_per_byte |  | 2.944 | 1.393 | 0.977 |
| tinystories valid | bits per byte | | 0.498 | 1.378 | — |
| openwebtext valid | bits per byte | | 2.860 | 1.316 | — |
