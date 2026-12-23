import argparse
import time
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from llm_from_scratch.transformer.transformer_lm import TransformerLM
from llm_from_scratch.transformer.optimizers import AdamW, get_lr_cosine_schedule, gradient_clipping
from llm_from_scratch.transformer.utils import cross_entropy
from llm_from_scratch.transformer.data import get_batch
from llm_from_scratch.transformer.checkpointing import load_checkpoint, save_checkpoint


@dataclass
class TrainConfig:
    # Data and paths
    train_data: str
    val_data: str
    out_dir: str = "checkpoints"
    resume_from: str | None = None
    data_dtype: str = "uint16"

    # Model
    vocab_size: int = 10_000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10_000.0

    # Optimizer
    batch_size: int = 32
    max_iters: int = 5_000
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 250
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Logging
    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 1_000
    use_wandb: bool = True
    wandb_project: str = "cs336-a1"
    run_name: str | None = None
    wandb_run_id: str | None = None

    # Misc
    device: str | None = None
    seed: int = 0


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokens(path: str, cfg: TrainConfig) -> np.ndarray:
    if str(path).endswith(".npy"):
        data = np.load(path, mmap_mode="r")
    else:
        data = np.memmap(path, dtype=cfg.data_dtype, mode="r")

    if len(data) <= cfg.context_length:
        raise ValueError(f"{path} has too few tokens ({len(data)})")
    largest = int(data[:1_000_000].max())
    if largest >= cfg.vocab_size:
        raise ValueError(f"{path} contains token {largest}, but vocab_size={cfg.vocab_size}")
    return data


def compute_loss(model, x, y) -> torch.Tensor:
    logits = model(x)
    return cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def estimate_loss(model, data, cfg: TrainConfig, device: str) -> float:
    model.eval()
    total = 0.0
    for _ in range(cfg.eval_batches):
        x, y = get_batch(data, cfg.batch_size, cfg.context_length, device)
        total += compute_loss(model, x, y).item()
    model.train()
    return total / cfg.eval_batches


def train(cfg: TrainConfig) -> torch.nn.Module:
    device = cfg.device or pick_device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    train_data = load_tokens(cfg.train_data, cfg)
    val_data = load_tokens(cfg.val_data, cfg)

    model = TransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
    ).to(device)
    params = list(model.parameters())
    optimizer = AdamW(
        params,
        lr=cfg.max_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    start_iter = 0
    if cfg.resume_from:
        start_iter = load_checkpoint(cfg.resume_from, model, optimizer) + 1
        set_seed(cfg.seed + start_iter)  # avoid replaying the same batches

    run = None
    if cfg.use_wandb:
        import wandb

        run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            config=asdict(cfg),
            id=cfg.wandb_run_id,
            resume="allow",
        )

    print(f"device={device}  parameters={sum(p.numel() for p in params):,}")
    start_time = time.time()
    model.train()

    try:
        for it in range(start_iter, cfg.max_iters):
            lr = get_lr_cosine_schedule(it, cfg.max_lr, cfg.min_lr, cfg.warmup_iters, cfg.max_iters)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch(train_data, cfg.batch_size, cfg.context_length, device)
            loss = compute_loss(model, x, y)

            optimizer.zero_grad()
            loss.backward()
            gradient_clipping(params, cfg.max_grad_norm)
            optimizer.step()

            is_last = it == cfg.max_iters - 1
            metrics = {}
            if it % cfg.log_interval == 0 or is_last:
                metrics["train/loss"] = loss.item()
                metrics["train/lr"] = lr
            if it % cfg.eval_interval == 0 or is_last:
                metrics["val/loss"] = estimate_loss(model, val_data, cfg, device)

            if metrics:
                metrics["wallclock_sec"] = time.time() - start_time
                print(f"iter {it:6d} | " + " | ".join(f"{k} {v:.4g}" for k, v in metrics.items()))
                if run:
                    run.log(metrics, step=it)

            if (it > 0 and it % cfg.save_interval == 0) or is_last:
                save_checkpoint(model, optimizer, it, out_dir / f"ckpt_{it:06d}.pt")
    finally:
        if run:
            run.finish()

    return model


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        if f.type is bool:
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            kind = f.type if f.type in (int, float) else str
            required = f.default is MISSING
            parser.add_argument(f"--{f.name}", type=kind, required=required, default=None if required else f.default)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
