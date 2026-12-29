# How a Transformer Language Model Works

*A field guide to the model in this repository. About twenty minutes to read, written to be reread.*

**Who this is for.** You know what a vector, a matrix multiplication, a softmax, a gradient and a classifier are. You have not necessarily seen a language model from the inside. Every section below answers the same five questions about one part of the model: what it does, why it is there, what goes in and comes out (with shapes), what it looks like on a tiny numeric example, and which class in this repository implements it and what its parameters mean. Where there are popular alternatives, they are listed at the end of the section. Section 16 then runs a complete six-token, four-dimensional model by hand, from text to loss to one optimizer step to one generated token.

**Notation.** The same symbols are used everywhere. The last column is the TinyStories configuration used by `transformer/train.py`.

| Symbol | Meaning | TinyStories config |
|---|---|---|
| B | batch size, how many sequences are processed together | 32 |
| T | sequence length, also called context length | 256 |
| V | vocabulary size, how many distinct tokens exist | 10,000 |
| d | model width (`d_model`), the length of the vector that represents one position | 512 |
| L | number of Transformer blocks (`num_layers`) | 4 |
| h | number of attention heads (`num_heads`) | 16 |
| d_k | width of one head, d / h | 32 |
| d_ff | hidden width of the feed-forward network | 1344 |
| Θ | RoPE base (`rope_theta`) | 10,000 |

A shape like (B, T, d) means: B sequences, each with T positions, each position a vector of d numbers.

---

## 1. The whole thing in one paragraph

A language model is a classifier with V classes. You give it a sequence of tokens and, for every position in the sequence, it outputs a score for each of the V possible *next* tokens. Training nudges the scores so that the token that actually came next in real text gets a high score. Generation feeds in a prompt, picks a next token from the output distribution, appends it to the prompt, and repeats. Everything else in this document is the machinery that turns a list of integers into those V scores well.

---

## 2. The pipeline

```
   text  "the cat sat"
     │
     ▼  tokenizer (not a neural network, runs once over the data)
   token ids                                   shape (B, T)        integers in [0, V)
     │
     ▼  token embedding: lookup in a V × d table
   residual stream x                           shape (B, T, d)
     │
     ▼  Transformer block  ×  L  (each one: RMSNorm → attention → add, RMSNorm → feed-forward → add)
   residual stream x                           shape (B, T, d)     same shape, richer content
     │
     ▼  final RMSNorm
     │
     ▼  LM head: linear map d → V
   logits                                      shape (B, T, V)     one raw score per candidate next token
     │
     ▼  softmax (inside the loss during training, inside the sampler during generation)
   probabilities over the next token           shape (B, T, V)     each row sums to 1

   training:    cross-entropy between the probabilities and the true next token  →  one number, the loss
   generation:  sample one token from the last row, append it, run again
```

The sequence of parts, in order:

1. **Tokenizer**: text to integers and back (section 3). Produces the dataset once; also used at generation time.
2. **Batching**: cut random windows of T tokens from the dataset; the targets are the same windows shifted by one (section 4).
3. **Embedding**: each id becomes a vector of length d (section 5). The sequence is now a (T, d) matrix called the residual stream.
4. **L Transformer blocks**: each reads the stream, computes an update and *adds* it back (section 6). Inside each block, attention moves information between positions (sections 8 and 9) and the feed-forward network processes each position on its own (section 10). RMSNorm keeps the numbers well scaled before each of the two (section 7).
5. **Final RMSNorm and LM head**: turn each position's vector into V logits (section 11).
6. **Loss or sampling**: cross-entropy during training (section 12), temperature and top-p sampling during generation (section 15).

Two facts make the rest click into place:

- **Every position is predicted at once.** A window of T tokens gives T training examples: position t predicts token t+1. That is why targets are "inputs shifted by one", and why one forward pass over a (B, T) batch yields B × T predictions.
- **Only attention mixes positions.** Embedding, RMSNorm, the feed-forward network and the LM head apply the same function to each position independently. If you removed attention, the model could not know what word came before the current one.

---

## 3. Tokenizer: text to integers

**What.** A tokenizer converts a string into a list of integer ids from a fixed vocabulary, and converts ids back into a string. The vocabulary here has V = 10,000 entries.

**Why.** Neural networks work on numbers. Characters would give very long sequences; whole words would give an enormous vocabulary and no way to handle a word never seen before. Byte-pair encoding (BPE) is the middle ground: the vocabulary starts with the 256 possible bytes, so any text is representable, and then the training procedure repeatedly merges the most frequent adjacent pair of tokens into a new token. After 9,743 merges, plus one special token, the vocabulary has 10,000 entries, and common words such as " the" are single tokens while rare words split into a few pieces.

**Example.** The text `the cat sat` is first split into pre-tokens by a regular expression (` the`, ` cat`, ` sat`, with the leading space attached to the word), each pre-token is turned into bytes, and the learned merges are applied in order. With the TinyStories tokenizer each common word ends up as one id. In the toy vocabulary used later in this guide: `the` = 1, `cat` = 2, `sat` = 3. On real text the tokenizer compresses to roughly four bytes per token.

**The special token.** Documents are joined into one long stream with `<|endoftext|>` between them. The tokenizer treats that string as a single token (id 256 in this repository's TinyStories tokenizer, the first id after the 256 byte tokens). The model learns that a story begins right after it, and generation stops when it is produced.

**Storage.** Ids below 65,536 fit in two bytes, so the encoded dataset is saved as a `uint16` array: TinyStories train is about 540 million tokens, roughly 1 GB on disk.

**Code.** `tokenizer.py`: `Tokenizer(vocab, merges, special_tokens)` or `Tokenizer.from_files(vocab_path, merges_path, special_tokens)`; `encode(text)` returns a list of ids, `decode(ids)` returns a string. `bpe_tokenizer.py`: `train_bpe(input_path, vocab_size, special_tokens)` returns the vocabulary and the ordered merge list. `tokenizer_experiments.py encode` writes the `uint16` array.

**Alternatives.** Character-level (tiny vocabulary, long sequences), word-level (huge vocabulary, unknown words), WordPiece (BERT), Unigram via SentencePiece (T5), byte-level BPE (GPT-2 and this repository, which is why no text can ever be "unknown").

---

## 4. From a token stream to training batches

**What.** `get_batch` draws B random start positions in the range [0, n − T), where n is the number of tokens in the dataset. For each start s it returns the tokens at s … s+T−1 as the input and the tokens at s+1 … s+T as the target.

**Why shifted by one.** The model at position t only sees tokens up to t and must predict token t+1. Lining up the targets this way gives T predictions per window, each with its own correct answer.

**Example.** Stream `1 2 3 4 1 5 0` ("the cat sat on the mat `<eot>`"), T = 3.

```
   start 0:   input  [1 2 3]  "the cat sat"      target  [2 3 4]  "cat sat on"
   start 2:   input  [3 4 1]  "sat on the"       target  [4 1 5]  "on the mat"
   start 3:   input  [4 1 5]  "on the mat"       target  [1 5 0]  "the mat <eot>"   ← the last legal start
```

The largest start is n − T − 1 = 3, so that the last target index, s + T = 6, is still inside the array.

**Shapes.** Inputs (B, T) and targets (B, T), both 64-bit integers, because the embedding lookup wants integer indices. The file holds `uint16`, so the loader converts.

**Memory.** The dataset is opened with `np.memmap` (or `np.load(..., mmap_mode="r")`). Nothing is read into RAM until it is indexed, and fancy indexing reads only the pages it touches. The same function therefore works on a dataset far larger than memory.

**Code.** `transformer/data.py`: `get_batch(dataset, batch_size, context_length, device)` returns `(inputs, targets)` already moved to the training device.

---

## 5. Embedding: integers to vectors

**What.** A table with V rows and d columns. Looking up token id i means taking row i. The sequence of T ids becomes a (T, d) matrix.

**Why.** An id is an arbitrary label; 2 is not "between" 1 and 3 in any meaningful sense. A learned vector per token gives the model room to represent meaning: during training, tokens that appear in similar contexts drift toward similar vectors. The rows start as random numbers (normal with standard deviation 1, truncated at ±3) and are ordinary parameters updated by the optimizer.

**Example.** In the toy model of section 16, the row for `the` is (−0.54, 0.36, 1.30, 0.95). Four numbers are the whole representation of that token before any context is added.

**Shapes.** (B, T) integers in, (B, T, d) floats out. Parameters: V × d = 5,120,000 in the TinyStories config, about 23 percent of the model.

**Code.** `transformer/embedding.py`: `Embedding(num_embeddings=V, embedding_dim=d)`; the forward pass is a single index operation `weight[token_ids]`. Multiplying a one-hot vector by the table would give the same result; indexing is simply faster.

**Notes and alternatives.** GPT-2 adds a second table of learned *position* embeddings here. This model does not: positions enter inside attention through RoPE (section 9). Many models share this table with the LM head (weight tying) to save V × d parameters; this model keeps them separate.

---

## 6. The Transformer block and the residual stream

**What.** The block takes the stream x of shape (B, T, d) and returns a tensor of the same shape. Inside, two sub-layers each compute an update that is *added* to the stream.

```
        x  (B, T, d)
        │
        ├─────────────────────────────┐
        ▼                             │
     RMSNorm  (ln1)                   │
        ▼                             │
     causal multi-head                │
     self-attention, with RoPE        │
        ▼                             │
       (+) ◀──────────────────────────┘        h = x + Attention(RMSNorm(x))
        │
        ├─────────────────────────────┐
        ▼                             │
     RMSNorm  (ln2)                   │
        ▼                             │
     SwiGLU feed-forward network      │
        ▼                             │
       (+) ◀──────────────────────────┘        out = h + FFN(RMSNorm(h))
        │
        ▼
      out  (B, T, d)   →  next block, or the final norm
```

**Why addition.** Think of the stream as a shared notebook with one page per position. Each sub-layer reads the notebook and writes a short note; the note is added to the page, never used to replace it. Two consequences: the original embedding is still present after all L blocks (an identity path runs straight through), and during the backward pass the gradient flows straight back along that same path. This is what makes a stack of many blocks trainable. Same shape in and out is also what lets you stack any number of blocks.

**Why normalize first ("pre-norm").** The 2017 Transformer normalized *after* each addition. Normalizing before each sub-layer and adding the raw output (Xiong et al., 2020) keeps the identity path completely clean and trains stably without careful warmup tricks. Nearly every modern language model uses pre-norm.

**Code.** `transformer/transformer_block.py`: `TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta)` holds `ln1`, `attn`, `ln2`, `ffn`, and one RoPE table that it shares with the attention module. `max_seq_len` and `theta` exist only to build that table. The forward pass is exactly the two lines in the diagram.

**Parameters per block.** 4d² (attention) + 3 d d_ff (feed-forward) + 2d (two norm gains). For d = 512 and d_ff = 1344: 1,048,576 + 2,064,384 + 1,024 = 3,113,984.

---

## 7. RMSNorm: keeping the numbers well scaled

**What.** For each position separately, rescale its d-vector so that its root-mean-square is 1, then multiply element-wise by a learned gain vector g.

    y = x / sqrt( mean(x²) + ε ) ⊙ g

**Why.** As blocks add their updates, the magnitude of the stream drifts. Without normalization the next sub-layer would see inputs of unpredictable scale, which makes training unstable. The gain g starts at all ones and lets the network pick whatever scale each coordinate should have.

**Example** (d = 4). x = (3, 4, 0, 0). Mean of squares = (9 + 16 + 0 + 0) / 4 = 6.25, square root 2.5. y = (1.2, 1.6, 0, 0). With g = (2, 1, 1, 1) the output becomes (2.4, 1.6, 0, 0).

**Details.** ε = 1e-5 prevents division by zero when a vector is all zeros. The computation is done in 32-bit floats even when the model runs in a lower precision, because squaring small numbers underflows in 16-bit formats; the result is cast back afterwards. Shape unchanged. Parameters: d.

**Code.** `transformer/RMSNorm.py`: `RMSNorm(d_model, eps=1e-5)`.

**Alternatives.** LayerNorm (also subtracts the mean, and adds a bias; 2d parameters; original Transformer, GPT-2, BERT). RMSNorm drops the mean subtraction and the bias with no loss in quality and less computation (Zhang and Sennrich, 2019); LLaMA and this repository use it. BatchNorm, common in vision, is not used in Transformers because it depends on statistics across the batch.

---

## 8. Attention: how positions talk to each other

**The intuition.** Each position produces three vectors. The **query** is the question it asks ("I am a verb, where is my subject?"). The **key** is what it advertises about itself ("I am a noun at the start of the clause"). The **value** is the payload it hands over if chosen. Position i compares its query with the key of every position j it is allowed to see, converts the match scores into weights that sum to one, and takes the weighted average of those positions' values. That average is what position i learns from its past.

**Step by step for one head**, starting from the normalized stream n of shape (T, d):

```
       n  (T × d)
       │              │              │
     × Wq           × Wk           × Wv           three linear maps, no bias
       ▼              ▼              ▼
     Q (T × d_k)    K (T × d_k)    V (T × d_k)    (after splitting the d columns into h heads)
       │              │              │
     RoPE           RoPE             │            rotate queries and keys by their position (section 9)
       └──────┬───────┘              │
              ▼                      │
     scores S = Q Kᵀ / √d_k   (T × T)│            S[i, j] = how much position i wants position j
              ▼                      │
     causal mask: S[i, j] = −∞ for j > i          a position may not look at the future
              ▼                      │
     softmax over each row           │            weights in [0, 1], each row sums to 1, −∞ → exactly 0
              ▼                      │
     weights A (T × T) ──────────── × ┘
              ▼
     output = A V   (T × d_k)                      each row is a weighted mix of the allowed values
```

Then the h head outputs are concatenated back to (T, d) and multiplied by one more matrix W_o (d × d). In this repository W_q, W_k and W_v are each d × d and produce all heads at once; the split into heads is a reshape.

**The causal mask** for three tokens, where ✓ means "may attend":

```
                keys →    the    cat    sat
   queries ↓
   the                     ✓      ✗      ✗
   cat                     ✓      ✓      ✗
   sat                     ✓      ✓      ✓
```

Position 0 can only look at itself, so its weight on itself is always exactly 1.

**Why divide by √d_k.** A dot product of d_k roughly unit-size numbers has standard deviation about √d_k. Without the division the scores would be large, the softmax would saturate (one weight near 1, all others near 0), and the gradients through it would vanish.

**Why −∞ and not 0.** A score of 0 is a legitimate score; softmax would give it a positive weight. Setting the score to −∞ makes exp(−∞) = 0, so the forbidden position gets exactly zero weight and the allowed weights still sum to 1. Masking must happen *before* the softmax for the same reason.

**Why several heads.** Each head has its own W_q, W_k, W_v slice and can learn its own pattern: one head may always look at the previous token, another at the most recent noun, another at matching quotation marks. Because each head has width d_k = d / h, h heads cost the same as one head of width d.

**Mini example** (T = 3, d_k = 2, RoPE skipped to keep the numbers short, vectors hand-picked):

```
   keys:    k_the = (1, 0)     k_cat = (0, 1)     k_sat = (1, 0)
   values:  v_the = (1, 0)     v_cat = (0, 1)     v_sat = (0.5, 0.5)

   position "the":  only itself is visible              → weights (1)              → output (1, 0)
   position "cat":  q_cat = (1, 0)
                    scores (1, 0) / √2 = (0.71, 0)      → softmax (0.67, 0.33)     → 0.67·(1,0) + 0.33·(0,1) = (0.67, 0.33)
   position "sat":  q_sat = (0, 2)
                    scores (0, 2, 0) / √2 = (0, 1.41, 0) → softmax (0.16, 0.67, 0.16) → (0.25, 0.75)
```

The query of "sat" matched the key of "cat", so "sat" collected mostly the payload of "cat". After training, patterns like "verb looks at its subject" emerge this way.

**Shapes in the TinyStories config.**

| Stage | Shape |
|---|---|
| normalized input | (B, T, 512) |
| Q, K, V after projection | (B, T, 512) each |
| split into heads | (B, 16, T, 32) |
| scores and weights | (B, 16, T, T) |
| per-head output | (B, 16, T, 32) |
| merged heads, then W_o | (B, T, 512) |

Parameters: 4 d² = 1,048,576 per block. The (T × T) score matrix per head is why attention cost grows with the square of the sequence length; at T = 256 it is negligible, at T = 100,000 it dominates everything.

**Code.** `transformer/utils.py`: `softmax(x, dim)` subtracts the row maximum before exponentiating so that large logits cannot overflow; `scaled_dot_product_attention(Q, K, V, mask)` takes a boolean mask where `True` means "may attend". `transformer/Causal_MultiHead_SelfAttention.py`: `CausalMultiHeadSelfAttention(d_model, num_heads, rope=None)` owns `q_proj`, `k_proj`, `v_proj`, `output_proj`, builds the triangular mask, and applies RoPE when given one; `forward(x, token_positions=None)` defaults the positions to 0 … T−1.

**Alternatives.** No mask at all (bidirectional attention, used in encoders such as BERT, which see the whole sentence). Cross-attention (queries from one sequence, keys and values from another; encoder-decoder translation models). Multi-query and grouped-query attention (several query heads share one key/value head to shrink inference memory; Shazeer 2019, Ainslie et al. 2023, used in LLaMA 2 and 3). Sliding-window attention (each position sees only the last w tokens). FlashAttention (the same mathematics in a fused GPU kernel that never materializes the T × T matrix). A key-value cache at inference time stores past K and V so each new token costs one position instead of a full recomputation; this repository does not implement one.

---

## 9. Position: where the model learns word order (RoPE)

**The problem.** Nothing described so far knows the order of the tokens. Attention is a weighted average; if you shuffled the positions, the same keys would match the same queries and the same values would be averaged. "Dog bites man" and "man bites dog" would be indistinguishable. Something must inject position.

**The options.**

| Method | Idea | Used by |
|---|---|---|
| Learned absolute embeddings | a second table with one row per position, added to the token embedding | GPT-2, BERT |
| Sinusoidal absolute embeddings | a fixed sine/cosine pattern per position, added to the token embedding | the original Transformer (2017) |
| Relative position bias | add a learned (T5) or fixed (ALiBi) penalty to each score depending on the distance i − j | T5, BLOOM |
| Rotary position embedding (RoPE) | rotate queries and keys by an angle proportional to their position; the dot product then depends only on the distance | GPT-NeoX, PaLM, LLaMA, this repository |

Absolute methods tie a meaning to "position 37", which generalizes poorly and makes it hard to go beyond the trained length. Relative methods express what matters, the distance between two tokens. RoPE does that without adding any parameters and without touching the values.

**How RoPE works.** Take the d_k numbers of a query (or key) vector in consecutive pairs: (x₀, x₁), (x₂, x₃), and so on. Treat each pair as a point in a plane and rotate it by an angle that is the position m times a frequency θ_i that belongs to that pair:

    θ_i = Θ ^ (−2i / d_k)        for i = 0, 1, …, d_k/2 − 1

    rotation of the pair (a, b) by angle φ = m θ_i:      ( a cos φ − b sin φ ,   a sin φ + b cos φ )

Pair 0 has θ₀ = 1 and turns one full radian per position; the last pair turns only about 1/Θ radians per position. Think of clock hands: the fast pair is the second hand that separates neighboring positions, the slow pair is the hour hand that separates positions far apart.

**Why this encodes relative position.** Rotating q by angle mθ and k by angle nθ and then taking their dot product gives a quantity that depends only on (m − n)θ. With a single pair, q = (1, 0) at position m and k = (1, 0) at position n:

```
   q · k = cos( (m − n) θ )          with θ = 1 radian:

   same position     cos 0 =  1.00
   distance 1        cos 1 =  0.54
   distance 2        cos 2 = −0.42

   move both tokens 100 positions later: identical numbers
```

The attention score between "cat" and "sat" is therefore the same whether the pair occurs at the start of a story or in the middle. That is the whole point.

**Details that matter.**

- Applied to Q and K only, never to V. Values carry content; position only needs to affect *who matches whom*.
- Applied per head, after the projections and before the scores.
- The cosine and sine tables for positions 0 … `max_seq_len` − 1 are computed once in the constructor and stored as buffers: they are not parameters, nothing about them is learned, and they are not saved in checkpoints. A model built with a different Θ or context length would load the same weights and behave differently, silently.
- A rotation preserves length, so RoPE does not change the scale of the vectors it touches.
- d_k must be even, because the numbers are rotated in pairs.

**Code.** `transformer/RoPE.py`: `RotaryPositionalEmbedding(theta, d_k, max_seq_len)`; `forward(x, token_positions)` rotates the last dimension of x, which has shape (…, T, d_k), using the integer positions, shape (…, T). The Transformer block creates one instance with `d_k = d_model // num_heads` and hands it to attention.

In the toy model of section 16, d_k = 2, so there is exactly one pair and one frequency, θ₀ = 1 radian per position: cos(0, 1, 2) = (1.00, 0.54, −0.42) and sin(0, 1, 2) = (0, 0.84, 0.91).

---

## 10. The feed-forward network: SwiGLU

**What.** A small two-layer network applied to each position independently, the same weights for every position. It holds about two-thirds of the parameters of each block and is often described as the model's memory: the first layer detects patterns in the position's vector, the second writes the associated information back into the stream.

    FFN(x) = W₂ ( SiLU(W₁ x) ⊙ (W₃ x) )

- W₁ and W₃ map d → d_ff; W₂ maps d_ff → d. No biases.
- SiLU(z) = z · sigmoid(z). A smooth version of ReLU: close to z for large positive z, close to 0 for large negative z, slightly negative around z = −1.
- ⊙ is element-wise multiplication. The W₃ branch acts as a gate that can switch each hidden unit of the W₁ branch on or off, which is what the "G" in SwiGLU (Swish-Gated Linear Unit) stands for.

**Example** (d = 2, d_ff = 2). x = (1, 2). Let W₁ x = (1, 2), so SiLU gives (1 · 0.731, 2 · 0.881) = (0.73, 1.76). Let W₃ x = (2, 1). The gated hidden vector is (1.46, 1.76). With W₂ = [[1, −1], [0.5, 0.5]] the output is (1.46 − 1.76, 0.73 + 0.88) = (−0.30, 1.61).

**Sizes.** d_ff ≈ 8/3 · d, rounded down to a multiple of 64 for GPU efficiency: for d = 512, 8/3 · 512 = 1365, so d_ff = 1344. The factor 8/3 instead of the classic 4 keeps the parameter count equal to the older two-matrix design, since SwiGLU has three matrices. Parameters: 3 · d · d_ff = 2,064,384 per block.

**Shapes.** (B, T, d) in, (B, T, d_ff) in the middle, (B, T, d) out.

**Code.** `transformer/swiglu.py`: `SwiGLU(d_model, d_ff=None)` with `w1`, `w3`, `w2` as `Linear` layers and the default d_ff rule above; `silu(x)`. `transformer/linear.py`: `Linear(in_features, out_features)` stores its weight as (out, in), computes x Wᵀ, has no bias, and is initialized from a truncated normal with standard deviation √(2 / (in + out)) so that activations keep a sensible scale at the start of training.

**Alternatives.** ReLU MLP with d_ff = 4d (the original Transformer), GELU MLP with d_ff = 4d (GPT-2, BERT), GeGLU (same gating with GELU), Mixture of Experts (many feed-forward networks and a router that sends each token to a few of them: Mixtral, DeepSeek).

---

## 11. Final norm, LM head, logits and probabilities

**What.** After the last block, one more RMSNorm, then a linear map from d to V:

    logits = RMSNorm(x) · W_lmᵀ            shape (B, T, V)

A **logit** is an unnormalized score. **Softmax** turns a row of V logits into probabilities:

    p_j = exp(z_j) / Σ_k exp(z_k)

A larger logit means a larger probability. Adding the same constant to every logit changes nothing, which is why subtracting the row maximum before exponentiating is both safe and necessary (exp(1000) overflows; exp(0) does not).

**Why the model returns logits rather than probabilities.** The loss needs log-probabilities and computes them from the logits in a numerically safe way; the sampler needs to divide by a temperature before the softmax. Both would lose precision if the forward pass had already applied softmax.

**Parameters.** d × V = 5,120,000. Together with the input embedding, the two vocabulary matrices hold 10.24 million of the model's 22.7 million parameters.

**Code.** `transformer/transformer_lm.py`: `TransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta)` owns `token_embeddings`, `layers` (a list of L blocks), `ln_final` and `lm_head`; `forward(token_ids)` returns logits. `context_length` is passed through to every block so that the RoPE tables are large enough.

**Alternative.** Weight tying: reuse the embedding matrix, transposed, as the LM head (GPT-2 and many small models). Saves V × d parameters.

---

## 12. The loss: cross-entropy

**What.** For one position whose true next token is y, the loss is

    loss = −log p_y

Full confidence in the right token gives 0. Pure guessing, p_y = 1/V, gives log V. The batch loss is the average over all B × T positions.

**The free bug detector.** A freshly initialized model knows nothing and spreads probability almost evenly, so its loss is about ln V. In this configuration ln 10,000 = 9.21. If the first logged loss is not near 9.2, the loss, the targets or the initialization is wrong.

**Stable computation.** Never exponentiate raw logits. Use

    −log p_y = logsumexp(z) − z_y,        logsumexp(z) = max(z) + log Σ_k exp(z_k − max(z))

**Example** (V = 3). Logits (2, 1, 0), true token 0. Exponentials (7.39, 2.72, 1.00), sum 11.11, probabilities (0.665, 0.245, 0.090). Loss = −ln 0.665 = 0.41. Had the true token been token 2, the loss would be −ln 0.090 = 2.41.

**Perplexity** = exp(loss): "the model is as confused as if it were choosing uniformly among that many tokens". Loss 0.41 is perplexity 1.5; loss 9.21 is perplexity 10,000.

**The gradient at the logits is beautifully simple:**

    ∂loss / ∂z = p − onehot(y)            (divided by the number of positions being averaged)

In the example: (0.665 − 1, 0.245, 0.090) = (−0.335, 0.245, 0.090). The true token's logit is pushed up; every other logit is pushed down in proportion to the probability it wrongly took. Every parameter upstream receives its gradient from this vector through the chain rule.

**Code.** `transformer/utils.py`: `cross_entropy(logits, targets)` takes logits of shape (…, V) and integer targets of shape (…) and returns the mean. The training loop flattens the (B, T) positions before calling it.

---

## 13. The backward pass and the optimizer

**Backward pass.** During the forward pass PyTorch records every operation in a graph. `loss.backward()` walks that graph in reverse, applying the chain rule, and stores ∂loss/∂θ in the `.grad` field of every one of the 22.7 million parameters. You never write this code; you only make sure every operation you use is differentiable, and all of ours are (matrix products, softmax, exponentials, divisions, indexing). Because of the residual additions, every block receives gradient directly from the output as well as through the blocks above it, which is why deep stacks train at all.

**Gradient clipping.** Compute the L2 norm of all gradients taken together. If it exceeds a maximum M (1.0 here), multiply every gradient by M / (norm + ε). The direction is preserved; only the size is capped. This protects against the occasional batch whose gradient is huge and would otherwise throw the parameters far off.

    example: total norm 5, M = 1  →  every gradient is multiplied by 0.2

**AdamW.** Plain gradient descent moves each parameter by −lr · g. Adam keeps two running averages per parameter: m, the mean of recent gradients (momentum, decay β₁ = 0.9), and v, the mean of recent squared gradients (β₂ = 0.999), and moves by m / √v. The effect is that every parameter moves by roughly lr per step regardless of how large its gradient happens to be, and parameters with noisy gradients (large v relative to m) move less. The bias correction compensates for m and v starting at zero.

```
   m  ←  β₁ m + (1 − β₁) g
   v  ←  β₂ v + (1 − β₂) g²
   α_t ←  lr · √(1 − β₂ᵗ) / (1 − β₁ᵗ)             bias-corrected step size, t = step count
   θ  ←  θ − α_t · m / (√v + ε)                    the Adam step
   θ  ←  θ − lr · λ · θ                            decoupled weight decay, λ = 0.01
```

**Example, first step, g = 0.352, lr = 3e-4.** m = 0.0352, v = 1.24e-4, α₁ = 3e-4 · √0.001 / 0.1 = 9.49e-5, m / √v = 0.0352 / 0.0111 = 3.16, step = 9.49e-5 · 3.16 = 3.0e-4. At step one the move is exactly lr, in the direction opposite to the gradient's sign, for every parameter, whatever the size of its gradient. Weight decay then shrinks the parameter by lr · λ = 0.0003 percent of itself.

**Why the "W".** The original Adam added the decay term into g, where the adaptive scaling by √v distorted it. AdamW applies the decay directly to the parameter (Loshchilov and Hutter, 2019). Weight decay is a mild pull toward zero that discourages any single weight from growing large.

**Optimizer state.** m and v are each the size of the model, so the optimizer holds two extra copies of every parameter. That is why a checkpoint is about three times the size of the weights, and why the optimizer state must be saved to resume a run faithfully.

**Learning-rate schedule: cosine with warmup.**

```
   lr
   3e-4 ┤          ╭────╮
        │        ╱        ╲
        │      ╱            ╲
        │    ╱                ╲
        │  ╱                    ╲
   3e-5 ┤╱                        ╰──────────────
        └──┬───────┬───────────────┬────────────▶ iteration
           0      250           max_iters
           warmup      cosine decay        floor
```

- **Warmup** (iterations 0 … 250): lr grows linearly from 0 to 3e-4. At the start Adam's estimates of v are unreliable and the randomly initialized model produces large gradients; starting small avoids an early blow-up.
- **Cosine decay** (250 … max_iters): lr follows half a cosine from 3e-4 down to 3e-5. Large steps early to cover ground, small steps late to settle into a good minimum.
- **Floor** (after max_iters): stays at 3e-5.

With max_iters = 5000: iteration 125 gives 1.5e-4, iteration 2625 (halfway through the decay) gives 1.65e-4, iteration 5000 gives 3e-5. The schedule is a pure function of the iteration number, which is what makes resuming from a checkpoint exact.

**Code.** `transformer/optimizers.py`: `AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`; `get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)`; `gradient_clipping(parameters, max_l2_norm)` returns the norm it measured, which is worth logging. The training loop writes the scheduled learning rate into `optimizer.param_groups` before every step.

**Alternatives.** SGD with momentum (still common in vision, rarely competitive for Transformers), Adafactor (saves optimizer memory), Lion, Muon. Schedules: constant, linear decay, warmup-stable-decay, inverse square root.

---

## 14. The training loop and what to watch

**One iteration.**

```
   for it in 0 … max_iters − 1:
      1. lr ← schedule(it); write it into the optimizer
      2. x, y ← get_batch(train tokens)                 (B, T) each
      3. logits ← model(x)                              (B, T, V)       forward pass
      4. loss ← cross_entropy(logits, y)                one number
      5. zero the old gradients
      6. loss.backward()                                 a gradient for every parameter
      7. clip the gradients to max norm 1.0
      8. optimizer.step()                                AdamW update
      9. every log_interval:   print / log train loss, lr, grad norm, wall-clock
         every eval_interval:  average the loss over a few validation batches (no gradients)
         every save_interval:  save a checkpoint
```

**Hyperparameters** (`TrainConfig` in `transformer/train.py`, every field is also a command-line flag):

| Field | Meaning | Default |
|---|---|---|
| `train_data`, `val_data` | paths to the `uint16` token arrays | required |
| `vocab_size`, `context_length`, `d_model`, `num_layers`, `num_heads`, `d_ff`, `rope_theta` | the model, as in the notation table | 10000, 256, 512, 4, 16, 1344, 10000 |
| `batch_size`, `max_iters` | B, and how many steps to run; tokens seen = B × T × max_iters | 32, 5000 |
| `max_lr`, `min_lr`, `warmup_iters` | the schedule of section 13; the cosine ends at `max_iters` | 3e-4, 3e-5, 250 |
| `beta1`, `beta2`, `eps`, `weight_decay` | AdamW | 0.9, 0.999, 1e-8, 0.01 |
| `max_grad_norm` | clipping threshold | 1.0 |
| `log_interval`, `eval_interval`, `eval_batches`, `save_interval` | how often to log, evaluate, save | 10, 250, 20, 1000 |
| `out_dir`, `resume_from` | where checkpoints go; which one to resume | checkpoints, none |
| `use_wandb`, `wandb_project`, `run_name` | Weights and Biases logging | on |
| `device`, `seed` | cuda / mps / cpu (auto-detected), random seed | auto, 0 |

**Budget.** The assignment's TinyStories target is 327.68 million tokens, which with B = 32 and T = 256 means 40,000 iterations; the default of 5,000 is a smoke test. A useful rule of thumb: training costs about 6 × (parameters) × (tokens) floating-point operations, roughly 2 per parameter per token for the forward pass and 4 for the backward pass.

**What the logs tell you.**

| Quantity | Healthy | Warning sign |
|---|---|---|
| train loss | starts near ln V = 9.21, falls fast in the first few hundred steps, then slowly; noisy, because every batch is different | stuck at 9.21: nothing is learning (learning rate, or a bug in loss or targets); NaN: learning rate too high or an overflow; sudden spike: lower the learning rate or clip harder |
| validation loss | tracks the train loss closely; with one pass over a large dataset there is no overfitting | far above the train loss: the model is memorizing (only happens when data is repeated) |
| learning rate | follows the curve of section 13 | |
| gradient norm | noisy but bounded, often drifting down | growing or spiking, which usually precedes divergence |
| tokens per second, wall-clock | constant | drops: data loading, logging or evaluation has become the bottleneck |

**Checkpointing.** A checkpoint is a dictionary with `model.state_dict()`, `optimizer.state_dict()` and the iteration number, written with `torch.save`. A state dictionary maps attribute paths to tensors, for example `layers.0.attn.q_proj.weight`, and `load_state_dict` copies each tensor into the parameter with that name. Any model with the same names and shapes can load it, which is exactly how the course tests inject reference weights into these classes. Resuming restores all three parts; skipping the optimizer state would restart Adam's averages from zero and change the trajectory.

**Code.** `transformer/train.py` (`train(cfg)`), `transformer/checkpointing.py` (`save_checkpoint(model, optimizer, iteration, out)`, `load_checkpoint(src, model, optimizer)` returns the iteration).

---

## 15. Generation: turning the classifier into a writer

**The loop.**

```
   ids ← tokenizer.encode(prompt)
   repeat up to max_new_tokens times:
      logits ← model( last T tokens of ids )          only the last position's row is used
      logits ← logits / temperature
      p ← softmax(logits)
      p ← top_p_filter(p)                              optional
      next ← sample one id from p                      or argmax if temperature is 0
      stop if next is <|endoftext|>
      append next to ids
   return tokenizer.decode(ids)
```

Only the last position's logits matter, because the earlier positions predict tokens that are already known. Each new token reruns the whole window, so generating N tokens costs about N²/2 position-forwards; a key-value cache would make it linear.

**Temperature** τ divides the logits before the softmax. τ → 0 picks the single most likely token every time (greedy: deterministic, and prone to repeating itself). τ = 1 samples from the model's own distribution. τ > 1 flattens the distribution and produces more surprising, more error-prone text.

```
   logits (2, 1, 0):    τ = 0.5 → (0.87, 0.12, 0.02)     τ = 1 → (0.67, 0.24, 0.09)     τ = 2 → (0.51, 0.31, 0.19)
```

**Top-p (nucleus) sampling.** Sort the probabilities in descending order, keep the smallest set whose cumulative mass reaches p, zero the rest, and renormalize. This removes the long tail of individually unlikely tokens which together carry enough mass to produce nonsense every few words.

```
   probabilities (0.5, 0.3, 0.15, 0.05), p = 0.9
   cumulative    (0.5, 0.8, 0.95, 1.0)   →  the first three reach 0.9  →  keep (0.5, 0.3, 0.15), drop 0.05
   renormalize   (0.526, 0.316, 0.158, 0)
```

**Code.** `transformer/decoding.py`: `generate(model, prompt_ids, max_new_tokens, temperature=1.0, top_p=1.0, eos_token_id=None, context_length=None)` returns the new ids; `generate_text(model, tokenizer, prompt, …)` wraps it with encoding and decoding and looks up the end-of-text id from the tokenizer. Pass `context_length` so the window never exceeds the RoPE table.

**Alternatives.** Top-k (keep the k most likely tokens), beam search (keeps several candidate continuations; good for translation, repetitive for open-ended text), repetition penalties, speculative decoding (a small model drafts, the big model verifies).

---

## 16. A model you can hold in your head

Everything above, run by hand on a model small enough to print. Every number is the real computation, rounded to two decimals.

**Setup.**

| | Toy | TinyStories config |
|---|---|---|
| vocabulary V | 6: `<eot>`=0, the=1, cat=2, sat=3, on=4, mat=5 | 10,000 |
| width d | 4 | 512 |
| heads h, head width d_k | 2, 2 | 16, 32 |
| feed-forward width d_ff | 8 | 1344 |
| blocks L | 1 | 4 |
| context T, batch B | 3, 1 | 256, 32 |
| parameters | 220 | 22,696,448 |

Weights are initialized exactly as the real model initializes them (truncated normals, norm gains of one). The training text is "the cat sat on the mat `<eot>`", the stream `1 2 3 4 1 5 0`. We take the window starting at 0: input (1, 2, 3) = "the cat sat", target (2, 3, 4) = "cat sat on".

**Step 1, embedding.** The table has 6 rows of 4 numbers. Looking up the three input ids picks three rows.

```
   E (V × d)                                   x0 = E[ids]  (T × d)
   <eot>   0.13  -0.13   0.64   0.10
   the    -0.54   0.36   1.30   0.95            the   -0.54   0.36   1.30   0.95
   cat    -0.70  -1.27  -0.62   0.04            cat   -0.70  -1.27  -0.62   0.04
   sat    -2.33  -0.22  -1.25  -0.73            sat   -2.33  -0.22  -1.25  -0.73
   on     -0.54  -0.32   0.41   1.04
   mat    -0.13   1.37  -0.67   0.35
```

**Step 2, RMSNorm.** Each row is divided by its own root-mean-square; the gains are all 1 at initialization. Every row of n1 now has root-mean-square exactly 1.

```
   n1 = RMSNorm(x0)
   the   -0.62   0.42   1.50   1.09
   cat   -0.89  -1.60  -0.79   0.05
   sat   -1.69  -0.16  -0.91  -0.53
```

**Step 3, projections.** Three 4 × 4 matrices turn n1 into Q, K and V. Head 0 takes columns 0 and 1 of each, head 1 takes columns 2 and 3.

```
   Q (T × d)                            K                                    V
   the   -1.32  -0.69  │  0.52   1.58    2.14   2.02  │ -0.67  -0.61     -1.24   0.93  │  1.75  -0.24
   cat   -0.21   0.42  │ -0.44   0.13   -1.16  -0.39  │ -2.03  -0.01     -0.30   0.43  │ -0.53   1.48
   sat   -0.19   0.88  │ -0.10  -0.19    0.13  -1.38  │ -1.47   0.43      0.29  -0.19  │ -1.33  -0.57
           head 0      │   head 1          head 0     │   head 1            head 0     │   head 1
```

**Step 4, RoPE.** d_k = 2, so each head's query and key is one pair, rotated by (position × 1 radian): 0 rad for "the", 1 rad for "cat", 2 rad for "sat". Values are not rotated.

```
   head 0, Q before → after                      head 0, K after
   the   (-1.32, -0.69) → (-1.32, -0.69)          ( 2.14,  2.02)       position 0: no rotation
   cat   (-0.21,  0.42) → (-0.47,  0.05)          (-0.30, -1.19)       rotated by 1 rad (57°)
   sat   (-0.19,  0.88) → (-0.72, -0.54)          ( 1.20,  0.69)       rotated by 2 rad (115°)
```

Check "cat": a = −0.21, b = 0.42, cos 1 = 0.54, sin 1 = 0.84. New a = −0.21 · 0.54 − 0.42 · 0.84 = −0.47. New b = −0.21 · 0.84 + 0.42 · 0.54 = 0.05.

**Step 5, scores, mask, softmax.** Per head, scores = Q Kᵀ / √2, then the upper triangle is set to −∞, then each row is softmaxed.

```
   head 0                                                        head 1
   raw scores            masked               weights A          weights A
          the   cat  sat        the   cat  sat       the  cat  sat        the  cat  sat
   the  -2.98  0.86 -1.46     -2.98  -∞   -∞     the  1.00 0    0      the  1.00 0    0
   cat  -0.63  0.06 -0.37     -0.63 0.06  -∞     cat  0.33 0.67 0      cat  0.42 0.58 0
   sat  -1.87  0.61 -0.88     -1.87 0.61 -0.88   sat  0.06 0.76 0.17   sat  0.32 0.31 0.37
```

Row "cat" of head 0: exp(−0.63) = 0.53 and exp(0.06) = 1.06, so the weights are 0.53 / 1.59 = 0.33 and 1.06 / 1.59 = 0.67. The first row is always (1, 0, 0): the first token can only see itself. The weights are not meaningful yet; at initialization attention is close to a blurry average over the allowed positions, and training is what sharpens it.

**Step 6, weighted values, merge heads, output projection.**

```
   A · V per head                     concatenated (T × d)             after W_o  (T × d)
   head 0          head 1
   the  -1.24 0.93   1.75 -0.24        -1.24  0.93  1.75 -0.24           0.85  0.64 -0.61  1.44
   cat  -0.61 0.60   0.42  0.76        -0.61  0.60  0.42  0.76          -0.61  1.26 -0.74  1.20
   sat  -0.26 0.36  -0.09  0.16        -0.26  0.36 -0.09  0.16          -0.43  0.41 -0.21  0.36
```

Row "cat" of head 0 is 0.33 · (−1.24, 0.93) + 0.67 · (−0.30, 0.43) = (−0.61, 0.60): a mix of the values of "the" and "cat", nothing from "sat".

**Step 7, first residual addition.** The attention output is added to the stream.

```
   x1 = x0 + attention output
   the    0.31   1.00   0.69   2.38
   cat   -1.32  -0.01  -1.37   1.24
   sat   -2.76   0.20  -1.46  -0.38
```

**Step 8, RMSNorm, feed-forward, second residual addition.** Each position goes through the same SwiGLU on its own; the hidden layer has width 8.

```
   n2 = RMSNorm(x1)                        hidden = SiLU(W₁ n2) ⊙ (W₃ n2)   (T × d_ff)
   the    0.23   0.75   0.52   1.77        -0.85 -0.12  0.11 -0.21 -0.00 -0.03  0.08  0.28
   cat   -1.16  -0.01  -1.21   1.09        -0.97  0.30 -0.02 -0.07  0.13 -0.20 -0.16 -0.12
   sat   -1.75   0.12  -0.93  -0.24        -0.15  0.02  0.22  0.02  0.03 -0.63 -0.03 -0.20

   W₂ · hidden  (T × d)                    x2 = x1 + W₂ · hidden
   the    0.14  -0.33  -0.58   0.41        the    0.45   0.67   0.12   2.79
   cat    0.53  -0.07  -0.56   0.77        cat   -0.79  -0.08  -1.93   2.01
   sat    0.28   0.07  -0.07   0.20        sat   -2.48   0.27  -1.53  -0.18
```

For the first hidden unit of "the": W₁ n2 gave 1.52, SiLU(1.52) = 1.52 · sigmoid(1.52) = 1.24; W₃ n2 gave −0.68; product −0.85. The gate flipped the sign and shrank the unit.

With more blocks, x2 would now enter block 2. Here L = 1, so it goes to the final norm.

**Step 9, final norm and LM head.** nf = RMSNorm(x2); logits = nf · W_lmᵀ, one row of 6 scores per position; softmax gives probabilities.

```
   nf                                       logits (T × V)                                     probabilities
   the   0.31  0.46  0.08  1.92            <eot>   the   cat   sat    on   mat        <eot>  the  cat  sat   on  mat
   cat  -0.55 -0.05 -1.33  1.39     the    1.22 -1.24  1.54  0.19  0.35 -1.09         0.30 0.03 0.41 0.11 0.13 0.03
   sat  -1.69  0.18 -1.04 -0.12     cat    1.24  0.27  0.92  0.97  1.58 -1.09         0.23 0.09 0.17 0.17 0.32 0.02
                                    sat    0.52  0.67 -0.78  1.11  1.16 -0.66         0.16 0.18 0.04 0.28 0.29 0.05
```

Read the first row as: "after seeing `the`, the model gives `cat` a 41 percent chance of coming next, `<eot>` 30 percent, …". Each row sums to 1.

**Step 10, loss.** The targets are cat, sat, on. Pick each target's probability from its row, take minus the log, average.

```
   position   target   p(target)   −log p
   the        cat        0.41       0.88
   cat        sat        0.17       1.75
   sat        on         0.29       1.22
                              mean  1.28        perplexity e^1.28 = 3.6
```

For comparison ln 6 = 1.79. This particular random initialization happened to guess well; averaged over many windows an untrained model sits at ln V.

**Step 11, backward pass.** The gradient at the logits is (p − onehot(target)) / 3, the division because the loss averaged three positions. Negative entries are the true tokens, which will be pushed up; positive entries will be pushed down.

```
   ∂loss/∂logits                                        ∂loss/∂W_lm = (∂loss/∂logits)ᵀ · nf   (V × d)
          <eot>   the   cat   sat    on   mat
   the    0.10  0.01 -0.20  0.04  0.04  0.01            <eot>  -0.10   0.05  -0.15   0.29
   cat    0.08  0.03  0.06 -0.28  0.11  0.01            the    -0.11   0.01  -0.10   0.05
   sat    0.05  0.06  0.01  0.09 -0.24  0.02            cat    -0.12  -0.09  -0.10  -0.30
                                                        sat     0.00   0.05   0.27  -0.33
                                                        on      0.35  -0.03   0.11   0.26
                                                        mat    -0.03   0.01  -0.03   0.03
```

Autograd continues the same way through the final norm, the feed-forward network, attention, the norms and the embedding, producing a gradient for all 220 parameters. The residual path carries gradient straight from the logits back to x0.

**Step 12, one AdamW step.** Take the single weight W_lm[on, 0] = −0.2967 with gradient g = 0.352, lr = 3e-4.

```
   m = 0.1 · 0.352 = 0.0352         v = 0.001 · 0.352² = 1.24e-4
   α₁ = 3e-4 · √(1 − 0.999) / (1 − 0.9) = 9.49e-5
   step = α₁ · m / (√v + 1e-8) = 9.49e-5 · 3.16 = 3.00e-4           ← exactly lr, as always on step one
   W_lm[on, 0] ← −0.2967 − 0.0003 = −0.2970,  then × (1 − 3e-4 · 0.01) for weight decay
```

The gradient was positive, so the weight moved down. Since nf[the, 0] and nf[cat, 0] are positive, a smaller weight lowers the logit for "on" at positions where it was wrongly favored. Every other parameter moves at the same time by its own ±3e-4.

**Step 13, generation from "the cat sat".** Take the last row of logits. Its probabilities at temperature 1 are `<eot>` 0.16, the 0.18, cat 0.04, sat 0.28, on 0.29, mat 0.05.

```
   temperature 0.5:   0.11  0.14  0.01  0.35  0.38  0.01       sharper, "on" and "sat" dominate
   temperature 2.0:   0.17  0.18  0.09  0.23  0.23  0.09       flatter

   top-p 0.9 at temperature 1:
   sorted       on    sat   the   <eot>  mat   cat
   probability  0.29  0.28  0.18  0.16   0.05  0.04
   cumulative   0.29  0.57  0.76  0.91   0.96  1.00     →  the first four reach 0.9; mat and cat are dropped
   renormalized 0.32  0.31  0.20  0.17   0     0
```

A draw from that distribution gives, say, "on". It is appended, and the next step feeds the last T = 3 tokens, "cat sat on", through the whole model again.

**Where the 220 parameters are.**

| Part | Toy | TinyStories |
|---|---|---|
| token embedding V × d | 24 | 5,120,000 |
| attention, 4 d² per block | 64 | 1,048,576 × 4 |
| feed-forward, 3 d d_ff per block | 96 | 2,064,384 × 4 |
| norm gains, d each (two per block, plus final) | 12 | 512 × 9 |
| LM head d × V | 24 | 5,120,000 |
| total | 220 | 22,696,448 |

Of the real total, 17.6 million are "non-embedding" parameters, which is the number the assignment quotes.

---

## 17. Cheat sheet

**Components in order.**

| Component | In | Out | Parameters | One-line purpose | Class |
|---|---|---|---|---|---|
| Tokenizer | text | ids | none (vocab + merges) | text ↔ integers | `Tokenizer` |
| Batching | id stream | (B, T) inputs and targets | none | random windows, targets shifted by one | `get_batch` |
| Embedding | (B, T) | (B, T, d) | V d | id → learned vector | `Embedding` |
| RMSNorm | (B, T, d) | (B, T, d) | d | rescale each position to rms 1, times a gain | `RMSNorm` |
| RoPE | (…, T, d_k) | same | none | rotate q and k by position so scores depend on distance | `RotaryPositionalEmbedding` |
| Causal self-attention | (B, T, d) | (B, T, d) | 4 d² | each position gathers from its past | `CausalMultiHeadSelfAttention` |
| SwiGLU FFN | (B, T, d) | (B, T, d) | 3 d d_ff | per-position computation and memory | `SwiGLU` |
| Transformer block | (B, T, d) | (B, T, d) | 4d² + 3 d d_ff + 2d | norm → attention → add, norm → FFN → add | `TransformerBlock` |
| LM head | (B, T, d) | (B, T, V) | d V | vector → one score per vocabulary entry | `Linear` inside `TransformerLM` |
| Cross-entropy | (B, T, V) + targets | scalar | none | −log p(true next token), averaged | `cross_entropy` |
| AdamW | gradients | updated weights | 2 × model size of state | adaptive step of about lr per parameter | `AdamW` |
| Schedule | iteration | lr | none | linear warmup, cosine decay, floor | `get_lr_cosine_schedule` |
| Clipping | gradients | scaled gradients | none | cap the global gradient norm | `gradient_clipping` |
| Checkpoint | model, optimizer, iteration | file | | save and restore a run | `save_checkpoint`, `load_checkpoint` |
| Decoding | prompt ids | new ids | none | temperature, top-p, sample, stop at `<eot>` | `generate` |

**Sanity checks worth running on any new model.**

- The first validation loss of an untrained model is about ln V (9.21 for V = 10,000).
- Change a token at position 7 and confirm that the logits at positions 0 … 6 do not change (causality).
- Zero the attention and feed-forward output projections: the block must return its input unchanged (residual path).
- RoPE must not change a vector's length, and scores between two tokens must not change when both are shifted by the same offset.
- Every row of the attention weights sums to 1, and the first row is exactly (1, 0, …, 0).
- Train on a single tiny batch repeatedly: the loss must go to nearly zero. If it cannot memorize one batch, something is broken.
- After saving and loading a checkpoint, one more step on the same batch gives identical parameters to the uninterrupted run.

**Design choices here and their common alternatives.**

| Choice | This model | Alternatives |
|---|---|---|
| tokenizer | byte-level BPE | character, word, WordPiece, Unigram |
| position | RoPE on q and k | learned absolute, sinusoidal, T5 bias, ALiBi |
| normalization | RMSNorm, pre-norm | LayerNorm, post-norm |
| activation / FFN | SwiGLU, d_ff ≈ 8/3 d | ReLU or GELU MLP with 4d, GeGLU, Mixture of Experts |
| attention | full causal multi-head | multi-query, grouped-query, sliding window, FlashAttention kernels, KV cache at inference |
| biases | none anywhere | biases in linear layers (GPT-2) |
| embedding and head | separate | tied |
| optimizer | AdamW | SGD + momentum, Adafactor, Lion, Muon |
| schedule | warmup + cosine | constant, linear, warmup-stable-decay |
| decoding | temperature + top-p | greedy, top-k, beam search |

---

## 18. Glossary

- **Token**: the unit of text the model reads and writes, roughly a word piece; an integer id.
- **Context length**: the maximum number of tokens the model looks at, T.
- **Residual stream**: the (T, d) tensor that flows through the blocks and that every sub-layer adds to.
- **Logit**: an unnormalized score; softmax turns a vector of logits into probabilities.
- **Causal**: each position may only use positions before or at itself.
- **Head**: one of h independent attention computations of width d_k.
- **Parameter**: a number learned by training (weights, embedding rows, norm gains). **Buffer**: a stored tensor that is not learned (RoPE tables, masks).
- **State dictionary**: the mapping from parameter names to tensors used to save and load a model.
- **Epoch**: one pass over the dataset. Language models are usually trained for less than one.
- **Perplexity**: exp(loss), the effective number of equally likely choices.
- **Autograd**: the mechanism that records the forward pass and computes gradients in reverse.

---

## 19. Further reading

Course material
- CS336 lectures and handouts: https://cs336.stanford.edu
- Assignment 1 repository: https://github.com/stanford-cs336/assignment1-basics

Papers, in the order the ideas appear above
- Byte-pair encoding for text: Sennrich, Haddow and Birch, 2016. https://arxiv.org/abs/1508.07909
- The Transformer: Vaswani et al., "Attention Is All You Need", 2017. https://arxiv.org/abs/1706.03762
- GPT-2, byte-level BPE and the decoder-only recipe: Radford et al., 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Pre-norm: Xiong et al., "On Layer Normalization in the Transformer Architecture", 2020. https://arxiv.org/abs/2002.04745
- RMSNorm: Zhang and Sennrich, 2019. https://arxiv.org/abs/1910.07467
- RoPE: Su et al., "RoFormer", 2021. https://arxiv.org/abs/2104.09864
- ALiBi, the main relative-bias alternative: Press et al., 2021. https://arxiv.org/abs/2108.12409
- SwiGLU: Shazeer, "GLU Variants Improve Transformer", 2020. https://arxiv.org/abs/2002.05202
- Multi-query attention: Shazeer, 2019. https://arxiv.org/abs/1911.02150. Grouped-query attention: Ainslie et al., 2023. https://arxiv.org/abs/2305.13245
- LLaMA, the architecture this model mirrors (RMSNorm, SwiGLU, RoPE, no biases): Touvron et al., 2023. https://arxiv.org/abs/2302.13971
- Adam: Kingma and Ba, 2015. https://arxiv.org/abs/1412.6980. AdamW: Loshchilov and Hutter, 2019. https://arxiv.org/abs/1711.05101
- Cosine schedules: Loshchilov and Hutter, "SGDR", 2017. https://arxiv.org/abs/1608.03983
- Nucleus (top-p) sampling: Holtzman et al., "The Curious Case of Neural Text Degeneration", 2020. https://arxiv.org/abs/1904.09751
- Scaling laws, where the 6 × parameters × tokens rule comes from: Kaplan et al., 2020. https://arxiv.org/abs/2001.08361. Hoffmann et al., "Chinchilla", 2022. https://arxiv.org/abs/2203.15556

Visual explanations for a first encounter
- Jay Alammar, "The Illustrated Transformer": https://jalammar.github.io/illustrated-transformer/
- 3Blue1Brown, the neural networks series (chapters on Transformers and attention): https://www.3blue1brown.com/topics/neural-networks

Documentation
- PyTorch: https://pytorch.org/docs/stable/ (in particular `torch.nn.Module`, `torch.einsum`, `torch.autograd`, `torch.optim.Optimizer`)
- einops: https://einops.rocks
