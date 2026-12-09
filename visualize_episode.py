"""Кадры и управляющие команды из одного эпизода NPZ."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/demo.png"))
    args = parser.parse_args()

    with np.load(args.episode, allow_pickle=False) as episode:
        images = episode["obs"]
        actions = episode["actions"]
        success = bool(episode["success"])
    if not len(images) or actions.shape != (len(images), 8):
        raise ValueError("В эпизоде должна быть одна команда из 8 чисел на каждый кадр")

    print(f"Кадры: {images.shape}, {images.dtype}")
    print(f"Действия: {actions.shape}, {actions.dtype}. Успех: {int(success)}")
    steps = np.unique(np.linspace(0, len(images) - 1, min(5, len(images)), dtype=int))
    fig = plt.figure(figsize=(11, 5.2), layout="constrained")
    grid = fig.add_gridspec(2, len(steps), height_ratios=(1, 1))
    for column, step in enumerate(steps):
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(images[step], interpolation="nearest")
        ax.set_title(f"Шаг {step}")
        ax.set_axis_off()
        print(f"Шаг {step}: {np.array2string(actions[step], precision=3)}")

    axis = fig.add_subplot(grid[1, :])
    axis.plot(actions[:, :7], alpha=0.7)
    axis.plot(actions[:, 7], color="black", linewidth=2, label="Захват")
    axis.set(xlabel="Шаг", ylabel="Действие", ylim=(-1.08, 1.08))
    axis.grid(alpha=0.22)
    axis.legend(loc="lower right")
    fig.suptitle(f"Камера на захвате и команды роботу · {len(images)} шагов")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
