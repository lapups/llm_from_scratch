import torch

from llm_from_scratch.transformer.utils import softmax


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    keep = (cumulative - sorted_probs) < top_p
    sorted_probs = sorted_probs * keep

    filtered = torch.zeros_like(probs).scatter(-1, sorted_ids, sorted_probs)
    return filtered / filtered.sum(dim=-1, keepdim=True)


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    context_length: int | None = None,
) -> list[int]:
    model.eval()
    device = next(model.parameters()).device
    ids = list(prompt_ids)
    new_ids = []

    for _ in range(max_new_tokens):
        window = ids[-context_length:] if context_length else ids
        x = torch.tensor([window], dtype=torch.long, device=device)

        logits = model(x)[0, -1]

        if temperature == 0:
            next_id = int(torch.argmax(logits))
        else:
            probs = softmax(logits / temperature, -1)
            if top_p < 1.0:
                probs = top_p_filter(probs, top_p)
            next_id = int(torch.multinomial(probs, num_samples=1))

        if eos_token_id is not None and next_id == eos_token_id:
            break
        ids.append(next_id)
        new_ids.append(next_id)

    return new_ids


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    context_length: int | None = None,
) -> str:
    eos_id = tokenizer.encode("<|endoftext|>")[0]
    prompt_ids = tokenizer.encode(prompt)
    new_ids = generate(model, prompt_ids, max_new_tokens, temperature, top_p, eos_id, context_length)
    return tokenizer.decode(prompt_ids + new_ids)
