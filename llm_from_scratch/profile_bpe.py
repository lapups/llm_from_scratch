from llm_from_scratch.bpe_tokenizer import train_bpe

vocab, merges = train_bpe("tests/fixtures/tinystories_sample_5M.txt", 1000, ["<|endoftext|>"], num_processes=1)
print(len(vocab), len(merges))
