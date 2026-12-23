import math
import torch
from typing import Callable, Optional


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")

        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                state["t"] += 1
                t = state["t"]

                m = beta1 * state["m"] + (1 - beta1) * grad
                v = beta2 * state["v"] + (1 - beta2) * grad**2
                state["m"], state["v"] = m, v
                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.data -= alpha_t * m / (torch.sqrt(v) + eps)
                p.data -= lr * weight_decay * p.data
        return loss


def get_lr_cosine_schedule(
    t: int,
    lr_max: float,
    lr_min: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if t < warmup_iters:
        return t / warmup_iters * lr_max

    if t <= cosine_cycle_iters:
        if cosine_cycle_iters == warmup_iters:
            return lr_max

        progress = (t - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        dial = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_min + dial * (lr_max - lr_min)

    return lr_min


def gradient_clipping(parameters, max_l2_norm: float, eps: float = 1e-6) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    total_norm = torch.sqrt(sum((g**2).sum() for g in grads))

    if total_norm >= max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)

    return total_norm.item()
