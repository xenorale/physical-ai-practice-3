"""Последовательное чтение LeRobot v3 из видео и Parquet для обучения."""

import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch


def read_dataset(root: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with (root / "meta" / "info.json").open(encoding="utf-8") as file:
        info = json.load(file)
    if info["codebase_version"] != "v3.0":
        raise ValueError("Ожидается LeRobot v3.0")

    camera = "observation.images.front"
    shape = info["features"][camera]["shape"]
    total = info["total_frames"]
    images = np.empty((total, *shape), dtype=np.uint8)
    index = 0
    for video in sorted((root / "videos" / camera).glob("chunk-*/*.mp4")):
        with video.open("rb") as file, av.open(file) as container:
            for frame in container.decode(video=0):
                if index == total:
                    raise ValueError(f"{root}: в видео больше кадров, чем в метаданных")
                images[index] = frame.to_ndarray(format="rgb24")
                index += 1

    tables = pq.read_table(root / "data", columns=["index", "action"])
    tables = tables.sort_by("index")
    if index != total or not np.array_equal(tables["index"].to_numpy(), np.arange(total)):
        raise ValueError(f"{root}: число кадров не совпадает с индексами действий")
    actions = np.asarray(tables["action"].to_pylist(), dtype=np.float32)
    return torch.from_numpy(images), torch.from_numpy(actions)
