"""固定输入与特征缓存。联合训练逐批重算编码器输出，使梯度能回传到两侧编码器。"""
from __future__ import annotations
import ast
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from data_preprocessing import _window, _least_frequent, encode_templates
from kpi_pretraining import KPIAutoencoder, pretrain_kpi
from log_pretraining import StrongLogAutoencoder
from utils import load_weights, latest_weights


CACHE_VERSION = "mixed-train-v4"


def semantic_signature(config):
    """由模板与 BERT 文件生成摘要，防止复用过期语义向量。"""
    digest = hashlib.sha256(str(config.window_length).encode())
    paths = [config.template_csv, config.bert_vocab_file]
    model_dir = Path(config.bert_model_dir)
    paths.extend(sorted(model_dir.glob("*.bin")))
    paths.extend(sorted(model_dir.glob("*.safetensors")))
    if (model_dir / "config.json").exists():
        paths.append(model_dir / "config.json")
    for path in paths:
        digest.update(str(Path(path).resolve()).encode())
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def feature_signature(config, log_checkpoint=None, kpi_checkpoint=None):
    """检查数据、配置和预训练权重是否与特征缓存配套。"""
    paths = [
        config.data.source_csv,
        config.data.template_csv,
        log_checkpoint or latest_weights(config.log.checkpoint_dir),
        kpi_checkpoint or latest_weights(config.kpi.checkpoint_dir),
    ]
    metadata = {
        "version": CACHE_VERSION,
        "kpi_encoder": "lstm-cosine-2gcn-mse",
        "window": config.data.window_length,
        "kpis": config.data.kpi_columns,
        "semantic_limit": config.data.least_log_events,
        "max_rows": config.data.max_rows,
        "profile": config.data.local_feature_profile,
        "kpi_model": asdict(config.kpi),
        "log_model": asdict(config.log),
        "semantic_signature": semantic_signature(config.data),
    }
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, default=str).encode())
    for path in paths:
        path = Path(path)
        digest.update(str(path.resolve()).encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def feature_cache_matches(path, config, log_checkpoint=None, kpi_checkpoint=None):
    """缓存存在且摘要一致时才允许复用。"""
    if not Path(path).exists():
        return False
    with np.load(path) as cache:
        return "feature_signature" in cache.files and str(
            cache["feature_signature"]
        ) == feature_signature(config, log_checkpoint, kpi_checkpoint)


def raw_windows(config):
    """仅训练集拟合统计量，分别构造三分区的窗口和局部统计特征。"""
    if config.local_feature_profile != "compact":
        raise ValueError("Only the current compact feature profile is supported")
    frame = pd.read_csv(config.source_csv, nrows=config.max_rows)
    required_columns = {"split", "label", config.event_column, *config.kpi_columns}
    if not required_columns.issubset(frame.columns):
        raise ValueError(
            "Local MSDS encoder requires columns: %s"
            % sorted(required_columns - set(frame.columns))
        )
    templates = pd.read_csv(config.template_csv)
    event_to_index = {event: i for i, event in enumerate(templates.template_id)}
    training_rows = frame.split.eq("train")
    training_kpis = frame.loc[training_rows, list(config.kpi_columns)].to_numpy(np.float32)
    kpi_minimum, kpi_range = (
        training_kpis.min(0),
        np.maximum(training_kpis.max(0) - training_kpis.min(0), 1e-8),
    )
    result = {}
    for name, source in [("train", "train"), ("cluster", "val"), ("test", "test")]:
        rows = frame[frame.split.eq(source)]
        kpi_windows = _window(
            (rows.loc[:, list(config.kpi_columns)].to_numpy(np.float32) - kpi_minimum) / kpi_range,
            config.window_length,
        )
        window_labels = _window(rows.label.to_numpy(), config.window_length).max(1)
        event_sequences = [
            [event_to_index[e] for e in ast.literal_eval(s)] for s in rows[config.event_column]
        ]
        event_counts = np.zeros((len(rows), len(event_to_index)), np.float32)
        for i, events in enumerate(event_sequences):
            event_counts[i] = np.bincount(events, minlength=len(event_to_index))
        event_presence = (event_counts > 0).astype(np.float32)
        presence_windows = np.lib.stride_tricks.sliding_window_view(
            event_presence, config.window_length, axis=0
        )
        local_log_features = np.concatenate(
            [presence_windows.mean(-1), presence_windows.max(-1)], 1
        )
        statistics = [
            kpi_windows.mean(1),
            kpi_windows.std(1),
            kpi_windows.min(1),
            kpi_windows.max(1),
            np.abs(np.diff(kpi_windows, axis=1)).max(1),
            kpi_windows[:, -1] - kpi_windows[:, 0],
        ]
        kpi_statistics = np.concatenate(statistics, 1)
        window_starts = np.arange(len(kpi_windows))
        result[name] = {
            "kpi": kpi_windows.astype(np.float32),
            "local": local_log_features.astype(np.float32),
            "stats": kpi_statistics.astype(np.float32),
            "y": window_labels,
            "starts": window_starts,
            "seq": event_sequences,
        }
    return result


def pretrain_compact(config, device):
    """混合训练窗口做 KPI 重构预训练；验证分区只评估。"""
    raw = raw_windows(config.data)
    loaders = {
        k: DataLoader(torch.from_numpy(v["kpi"]), batch_size=config.kpi.batch_size, shuffle=k == "train")
        for k, v in raw.items() if k in ("train", "cluster")
    }
    return pretrain_kpi(loaders["train"], loaders["cluster"], config.data, config.kpi, device)


def pool_log_features(states, lengths):
    """[批量, 事件数, 隐藏维度] 按真实长度做均值／最大值／标准差拼接。"""
    valid = torch.arange(states.shape[1], device=states.device)[None, :] < lengths[:, None]
    mean = (states * valid[:, :, None]).sum(1) / lengths[:, None]
    maximum = states.masked_fill(~valid[:, :, None], -float("inf")).max(1).values
    variance = ((states - mean[:, None]).square() * valid[:, :, None]).sum(1) / lengths[:, None]
    # A zero variance must also have a finite derivative during joint training.
    return torch.cat([mean, maximum, variance.clamp(min=1e-12).sqrt()], 1)


def template_vectors(config, device=None):
    """加载固定模板语义缓存；缺失时调用 BERT 生成。"""
    path = Path("experiments") / ("template_vectors_" + semantic_signature(config)[:16] + ".npy")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        encoding_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        np.save(path, encode_templates(config, encoding_device))
    return torch.tensor(np.load(path), dtype=torch.float32)


class JointFeatureEncoder(torch.nn.Module):
    """固定窗口注册为缓冲区；日志与 KPI 编码器参与联合梯度更新。"""

    def __init__(
        self,
        config,
        vectors=None,
        pretrained=True,
        log_checkpoint=None,
        kpi_checkpoint=None,
    ):
        super().__init__()
        self.log_model = StrongLogAutoencoder(config.data.window_length, config.log)
        self.kpi_model = KPIAutoencoder(config.data, config.kpi)
        if pretrained:
            load_weights(
                self.log_model, log_checkpoint or latest_weights(config.log.checkpoint_dir), "cpu"
            )
            load_weights(
                self.kpi_model, kpi_checkpoint or latest_weights(config.kpi.checkpoint_dir), "cpu"
            )
        vectors = template_vectors(config.data) if vectors is None else vectors.detach().cpu()
        self.register_buffer("templates", torch.cat([vectors, torch.zeros_like(vectors[:1])]))
        parts = raw_windows(config.data)
        sequences = []
        for part in parts.values():
            selected = [
                _least_frequent(events, config.data.least_log_events) for events in part["seq"]
            ]
            sequences.extend(
                sum(selected[i : i + config.data.window_length], []) for i in part["starts"]
            )
        lengths = torch.tensor([max(len(seq), 1) for seq in sequences])
        ids = torch.full((len(sequences), int(lengths.max())), len(vectors), dtype=torch.long)
        for i, sequence in enumerate(sequences):
            ids[i, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        self.register_buffer("event_ids", ids, persistent=False)
        self.register_buffer("lengths", lengths, persistent=False)
        for key in ("kpi", "local", "stats"):
            self.register_buffer(
                key,
                torch.from_numpy(np.concatenate([p[key] for p in parts.values()])),
                persistent=False,
            )
        self.split_sizes = {name: len(part["starts"]) for name, part in parts.items()}

    def train(self, mode=True):
        """eval 关闭日志 dropout，不冻结梯度；KPI 训练模式支持 cuDNN LSTM 反传。"""
        super().train(mode)
        # KPI 编码器没有 dropout；这里的训练模式不会改变特征计算。
        self.log_model.eval()
        self.kpi_model.train(mode)
        return self

    def forward(self, indices):
        """只分块编码器计算以降低显存，外层损失仍使用完整批次。"""
        features = [self._encode(chunk) for chunk in indices.split(16)]
        return tuple(torch.cat([pair[modality] for pair in features]) for modality in (0, 1))

    def _encode(self, window_indices):
        event_lengths = self.lengths[window_indices]
        semantic_inputs = self.templates[self.event_ids[window_indices]]
        if self.training and torch.is_grad_enabled():
            semantic_states, _ = checkpoint(
                self.log_model.log_model.encode, semantic_inputs, event_lengths, use_reentrant=False
            )
        else:
            semantic_states, _ = self.log_model.log_model.encode(semantic_inputs, event_lengths)
        log_features = torch.cat(
            [pool_log_features(semantic_states, event_lengths), self.local[window_indices]], 1
        )
        kpi_features = torch.cat(
            [
                self.kpi_model.encode_batch(self.kpi[window_indices]).flatten(1),
                self.stats[window_indices],
            ],
            1,
        )
        return log_features, kpi_features


@torch.no_grad()
def build_feature_cache(config, device, destination, log_checkpoint=None, kpi_checkpoint=None):
    """缓存用于 PCA 初始化和输入校验；联合训练逐批重算编码器输出。"""
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    raw_partitions = raw_windows(config.data)
    kpi_model = KPIAutoencoder(config.data, config.kpi).to(device).eval()
    load_weights(kpi_model, kpi_checkpoint or latest_weights(config.kpi.checkpoint_dir), device)
    log_model = StrongLogAutoencoder(config.data.window_length, config.log).to(device).eval()
    log_path = log_checkpoint or latest_weights(config.log.checkpoint_dir)
    load_weights(log_model, log_path, device)
    embeddings = template_vectors(config.data, device).to(device)
    output = {}
    for name, part in raw_partitions.items():
        semantic_ids = [
            _least_frequent(events, config.data.least_log_events) for events in part["seq"]
        ]
        log_batches = []
        kpi_batches = []
        for start in range(0, len(part["starts"]), 128):
            indices = part["starts"][start : start + 128]
            event_sequences = [
                sum(semantic_ids[i : i + config.data.window_length], []) for i in indices
            ]
            lengths = torch.tensor([len(s) for s in event_sequences], device=device)
            semantic_inputs = torch.zeros(
                len(event_sequences), int(lengths.max()), embeddings.shape[1], device=device
            )
            for j, seq in enumerate(event_sequences):
                semantic_inputs[j, : len(seq)] = embeddings[seq]
            semantic_states, _ = log_model.log_model.encode(semantic_inputs, lengths)
            log_batches.append(pool_log_features(semantic_states, lengths).cpu().numpy())
            kpi_batches.append(
                kpi_model.encode_batch(
                    torch.tensor(part["kpi"][start : start + 128], device=device)
                )
                .flatten(1)
                .cpu()
                .numpy()
            )
        output[name + "_log"] = np.concatenate(
            [np.concatenate(log_batches), part["local"]], 1
        ).astype(np.float32)
        output[name + "_kpi"] = np.concatenate(
            [np.concatenate(kpi_batches), part["stats"]], 1
        ).astype(np.float32)
        output[name + "_y"] = part["y"]
        print("Cached", name, output[name + "_log"].shape, output[name + "_kpi"].shape, flush=True)
    # Cache key records all inputs; labels are never input features.
    output["source_signature"] = np.array(
        hashlib.sha256(Path(config.data.source_csv).read_bytes()).hexdigest()
    )
    output["protocol"] = np.array(CACHE_VERSION)
    output["feature_signature"] = np.array(
        feature_signature(config, log_checkpoint, kpi_checkpoint)
    )
    np.savez_compressed(destination, **output)
    return output


