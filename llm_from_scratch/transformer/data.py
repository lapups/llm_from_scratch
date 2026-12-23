import numpy as np
import torch


def get_batch(
    x: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(x)
    starts = np.random.randint(0, n - context_length, size=batch_size)
    idx = starts[:, None] + np.arange(context_length)[None, :]
    inputs = x[idx]
    targets = x[idx + 1]
    inputs = torch.from_numpy(inputs.astype(np.int64))
    targets = torch.from_numpy(targets.astype(np.int64))
    return inputs.to(device), targets.to(device)
