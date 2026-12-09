"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(model, optimizer, obs_batch, action_batch, *, mixed_precision=False):
    """Обновить веса по одному батчу и вернуть MSE."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(obs_batch.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        predicted_actions = model(obs_batch)
        loss = nn.functional.mse_loss(predicted_actions, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()



def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-video", action="store_true",
                        help="Декодировать видео один раз до начала обучения")
    parser.add_argument("--encoder-weights", type=Path,
                        help="Локальные ImageNet-веса для инициализации ResNet-18")
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Ленивая обёртка над LeRobotDataset: один кадр = одна пара (obs, action)."""

    def __init__(self, data_dir: str):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(
            repo_id="local/practice3",
            root=data_dir,
        )
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        obs = sample["observation.images.front"].to(torch.float32)
        action = sample["action"].to(torch.float32)
        return obs, action


class CachedBatches:
    """Раздаёт батчи из кэша в RAM или VRAM, сохраняя кадры как uint8."""

    def __init__(self, path, batch_size, device, shuffle=False):
        from dataset_cache import read_dataset

        frames, actions = read_dataset(Path(path))
        self.frames = frames.to(device)
        self.actions = actions.to(device)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return len(self.actions)

    def __iter__(self):
        order = (
            torch.randperm(len(self), device=self.frames.device)
            if self.shuffle
            else torch.arange(len(self), device=self.frames.device)
        )
        for ids in order.split(self.batch_size):
            frames = self.frames[ids].permute(0, 3, 1, 2).float().div_(255)
            yield frames, self.actions[ids]


def evaluate(model, eval_loader, criterion, device, mixed_precision=False):
    model.eval()
    total_loss = 0.0
    samples = 0
    with torch.inference_mode():
        for obs, actions in eval_loader:
            obs, actions = obs.to(device), actions.to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = criterion(model(obs), actions)
            samples += len(obs)
            total_loss += loss.item() * len(obs)
    return total_loss / samples


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    pin = device == "cuda"
    if args.cache_video:
        train_loader = CachedBatches(args.train_dir, args.batch_size, device, shuffle=True)
        eval_loader = CachedBatches(args.eval_dir, args.batch_size, device)
        train_count, eval_count = len(train_loader), len(eval_loader)
    else:
        train_dataset = EpisodeDataset(args.train_dir)
        eval_dataset = EpisodeDataset(args.eval_dir)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=pin,
        )
        eval_loader = DataLoader(
            eval_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin,
        )
        train_count, eval_count = len(train_dataset), len(eval_dataset)

    model = BCPolicy(pretrained=args.encoder_weights is None).to(device)
    if args.encoder_weights:
        weights = torch.load(args.encoder_weights, map_location="cpu", weights_only=True)
        weights.pop("fc.weight")
        weights.pop("fc.bias")
        model.encoder.load_state_dict(weights)
    mixed_precision = pin and torch.cuda.is_bf16_supported()
    if pin:
        torch.set_float32_matmul_precision("high")
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=pin)
    criterion = nn.MSELoss()

    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join("logs", args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    best_eval_loss = float("inf")
    best_epoch = 0

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {train_count} steps | Eval: {eval_count} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        samples = 0
        for obs, actions in train_loader:
            obs, actions = obs.to(device), actions.to(device)
            loss_value = train_step(model, optimizer, obs, actions, mixed_precision=mixed_precision)
            train_loss_sum += loss_value * len(obs)
            samples += len(obs)

        train_loss = train_loss_sum / samples
        eval_loss = evaluate(model, eval_loader, criterion, device, mixed_precision)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "eval_loss": eval_loss,
                "train_loss": train_loss,
            }, os.path.join(ckpt_dir, "best.pt"))

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "eval_loss": eval_loss,
        "train_loss": train_loss,
    }, os.path.join(ckpt_dir, "last.pt"))

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
