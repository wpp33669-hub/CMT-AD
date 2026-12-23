"""设备选择、随机种子以及模型权重的保存和读取。"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    """固定 Python、NumPy 和 PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, epoch, directory):
    """保存预训练权重，供特征提取和联合训练加载。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("train_model_%d.pth" % epoch)
    torch.save(model.state_dict(), path)


def load_weights(model, path, device):
    """兼容纯 state_dict 和含 state_dict 的训练检查点。"""
    state = torch.load(str(path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)


def latest_weights(directory):
    """按保存时间查找最新的预训练权重。"""
    paths = list(Path(directory).glob("train_model_*.pth"))
    if not paths:
        raise FileNotFoundError("No checkpoint found in %s" % directory)
    return max(paths, key=lambda path: path.stat().st_mtime)
