"""Собирает графики и таблицу из журналов и результатов прогонов."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DATASETS = {"pilot": 5, "train_1k": 1000, "train_10k": 10000, "eval": 200}
BC_MODELS = ("bc_1k", "bc_10k")


def read_losses(model):
    events = EventAccumulator(str(Path("logs") / model), size_guidance={"scalars": 0}).Reload()
    train = {point.step: point.value for point in events.Scalars("train/loss")}
    valid = {point.step: point.value for point in events.Scalars("eval/loss")}
    if not train or train.keys() != valid.keys():
        raise ValueError(f"{model}: журналы train и eval неполные")
    first = min(train)
    return [(step - first + 1, train[step], valid[step]) for step in sorted(train)]


def read_rollouts(model):
    path = Path("results") / f"{model}.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    success = [row for row in rows if row["success"] == "1"]
    failures = Counter(row["diagnostic"] for row in rows if row["success"] == "0")
    return {
        "episodes": len(rows),
        "successes": len(success),
        "success_rate": len(success) / len(rows),
        "median_success_steps": median(int(row["steps"]) for row in success) if success else None,
        "failure_reasons": dict(failures),
    }, [row["seed"] for row in rows]


def score_common_eval(summary):
    """Compare both best checkpoints on the same recorded observations."""
    import torch

    from inference import load_bc_policy
    from train_bc import CachedBatches, evaluate

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = CachedBatches(Path("dataset/eval"), 128, device)
    for model in BC_MODELS:
        checkpoint = Path("logs") / model / "checkpoints" / "best.pt"
        policy = load_bc_policy(checkpoint, device)
        mse = evaluate(policy, data, torch.nn.MSELoss(), device)
        summary["models"][model]["common_eval_mse"] = mse
        print(f"{model}: MSE {mse:.8f} на общих {len(data)} кадрах eval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-eval", action="store_true",
                        help="Дополнительно посчитать MSE обеих моделей на одном eval")
    args = parser.parse_args()
    summary = {"datasets": {}, "models": {}}
    for name, expected in DATASETS.items():
        path = Path("dataset") / name
        info = json.loads((path / "meta" / "info.json").read_text(encoding="utf-8"))
        if info["total_episodes"] != expected:
            raise ValueError(f"{name}: ожидалось {expected} эпизодов")
        summary["datasets"][name] = {
            "episodes": info["total_episodes"],
            "frames": info["total_frames"],
            "fps": info["fps"],
            "bytes": sum(file.stat().st_size for file in path.rglob("*")
                         if file.is_file() and file.suffix in {".json", ".parquet", ".mp4"}),
        }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    with Path("results/loss.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "epoch", "train_mse", "eval_mse"))
        for model in BC_MODELS:
            history = read_losses(model)
            for record in history:
                writer.writerow((model, *record))

            epoch, train, valid = zip(*history, strict=True)
            best_epoch, _, best_valid = min(history, key=lambda row: row[2])
            axes[0].plot(epoch, train, label=model)
            axes[1].plot(epoch, valid, label=model)
            axes[1].scatter(best_epoch, best_valid, zorder=3)
            summary["models"][model] = {
                "epochs": len(history),
                "last_train_mse": train[-1],
                "last_eval_mse": valid[-1],
                "best_eval_mse": best_valid,
                "best_epoch": best_epoch,
            }

    for axis, title in zip(axes, ("Ошибка на обучении", "Ошибка на валидации"), strict=True):
        axis.set(title=title, xlabel="Эпоха", ylabel="MSE", yscale="log")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig("results/loss.png", dpi=160)
    plt.close(fig)

    reference_seeds = None
    for model in (*BC_MODELS, "rl_expert"):
        rollout, seeds = read_rollouts(model)
        if len(seeds) != 50 or (reference_seeds is not None and seeds != reference_seeds):
            raise ValueError("Для каждой политики требуется один и тот же набор из 50 эпизодов")
        reference_seeds = seeds
        summary["models"].setdefault(model, {}).update(rollout)

    if args.common_eval:
        score_common_eval(summary)

    Path("results/summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
