"""读取对齐数据并构造窗口。内部 cluster 对应源 CSV 的 val，仅用于验证。"""

from __future__ import annotations

import ast
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def load_templates(config):
    """读取模板映射，检查空白与重复编号。"""
    templates = pd.read_csv(config.template_csv, dtype=str, keep_default_na=False)
    if not {"template_id", "template"}.issubset(templates.columns):
        raise ValueError("Template CSV requires template_id and template columns")
    if templates.empty or templates["template_id"].duplicated().any():
        raise ValueError("Template IDs must be unique and nonempty")
    if templates["template_id"].str.strip().eq("").any():
        raise ValueError("Template IDs must not be blank")
    blank = templates["template"].str.strip().eq("")
    if blank.any():
        warnings.warn(
            "Blank template text for %s; using an explicit empty-log placeholder"
            % templates.loc[blank, "template_id"].tolist()
        )
        templates.loc[blank, "template"] = "empty log message"
    return templates


def _window(values, length):
    """沿时间轴构造连续窗口；数据不足一个窗口时直接报错。"""
    if len(values) < length:
        raise ValueError("Data length is smaller than window length")
    index = np.arange(length)[None, :] + np.arange(len(values) - length + 1)[:, None]
    return values[index]


def preprocess_kpi(frame, config, scaler=None):
    """归一化并构造 KPI 窗口；验证和测试复用训练集拟合的 scaler。"""
    features = frame.loc[:, list(config.kpi_columns)].to_numpy(dtype=np.float32)
    labels = frame[config.label_column].to_numpy(dtype=np.int64)
    if len(config.kpi_columns) != config.kpi_feature_count:
        raise ValueError("kpi_columns and kpi_feature_count disagree")
    if not np.isfinite(features).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("KPIs must be finite and labels must be binary")
    if scaler is None:
        scaler = MinMaxScaler().fit(features)
    features = scaler.transform(features)
    feature_windows = _window(features, config.window_length)
    label_windows = _window(labels, config.window_length)
    window_labels = np.any(label_windows.astype(bool), axis=1).astype(np.int64)
    return (
        pd.DataFrame({"kpi_column": feature_windows.tolist(), "label": window_labels.tolist()}),
        scaler,
    )


def _parse_events(value):
    events = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(events, list) or any(not isinstance(event, str) for event in events):
        raise ValueError("Log events must be a list of template IDs")
    return events


def _least_frequent(events, count):
    """保留若干低频事件，并维持其首次出现的顺序。"""
    frequencies = Counter(events)
    selected = [event for event, _ in frequencies.most_common()[: -count - 1 : -1]]
    return sorted(selected, key=events.index) if events else []


def preprocess_log_events(frame, config, event_to_index):
    """模板编号映射为索引后，按时间顺序拼成窗口日志序列。"""
    semantic_sequences = []
    for events in frame[config.event_column].map(_parse_events):
        unknown = set(events) - event_to_index.keys()
        if unknown:
            raise ValueError("Unknown template IDs: %s" % sorted(unknown))
        semantic_sequences.append(
            [event_to_index[event] for event in _least_frequent(events, config.least_log_events)]
        )
    semantic_windows = []
    for start in range(len(frame) - config.window_length + 1):
        semantic_windows.append(
            [
                event
                for row in semantic_sequences[start : start + config.window_length]
                for event in row
            ]
        )
    return semantic_windows


def encode_templates(config, device, templates=None):
    """固定 BERT 提取语义，再做 SVD 白化与归一化；语义维度沿用窗口长度。"""
    if templates is None:
        templates = load_templates(config)["template"].tolist()
    try:
        from transformers import BertModel, BertTokenizer, logging
    except ImportError as exc:
        raise RuntimeError("transformers is required for log preprocessing") from exc
    logging.set_verbosity_warning()
    tokenizer = BertTokenizer.from_pretrained(str(config.bert_vocab_file))
    model = BertModel.from_pretrained(str(config.bert_model_dir)).to(device).eval()
    vectors = []
    with torch.no_grad():
        for template in tqdm(templates, desc="BERT templates"):
            inputs = tokenizer(
                template, return_tensors="pt", padding=True, truncation=True, max_length=64
            )
            inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
            states = model(**inputs, output_hidden_states=True).hidden_states
            vectors.append(((states[-1] + states[1]).mean(dim=1))[0].cpu().numpy())
    vectors = np.asarray(vectors)
    mean = vectors.mean(axis=0, keepdims=True)
    covariance = np.cov(vectors.T)
    left, singular, _ = np.linalg.svd(covariance)
    whitening = np.linalg.pinv((left @ np.diag(singular ** 0.5)).T)
    encoded = (vectors - mean) @ whitening[:, : config.window_length]
    return encoded / np.linalg.norm(encoded, axis=1, keepdims=True).clip(min=1e-12)


def build_processed_dataset(config, device):
    """按 CSV 固定分区分别滑窗，保存供日志预训练使用的 PKL。"""
    frame = pd.read_csv(config.source_csv, memory_map=True, nrows=config.max_rows)
    if "split" not in frame or not frame["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Source CSV requires a split column with train/val/test values")
    templates = load_templates(config)
    event_to_index = {event: i for i, event in enumerate(templates["template_id"])}
    raw_partitions = {
        name: frame.loc[frame["split"] == source].copy()
        for name, source in (("train", "train"), ("cluster", "val"), ("test", "test"))
    }
    for name, raw in raw_partitions.items():
        if len(raw) < config.window_length:
            raise ValueError("%s partition needs at least one full window" % name)
    embeddings = encode_templates(config, device, templates["template"].tolist())
    kpi_scaler = None
    partitions = []
    for split_name in ("train", "cluster", "test"):
        raw = raw_partitions[split_name]
        kpi, kpi_scaler = preprocess_kpi(raw, config, kpi_scaler)
        semantic_ids = preprocess_log_events(raw, config, event_to_index)
        semantic = [[embeddings[event].tolist() for event in window] for window in semantic_ids]
        logs = pd.DataFrame({"Column": semantic})
        merged = pd.concat([logs, kpi], axis=1)
        merged = merged[merged["Column"].map(bool)].reset_index(drop=True)
        merged["logs_len"] = merged["Column"].map(len)
        merged["split"] = split_name
        partitions.append(merged)
    merged = pd.concat(partitions, ignore_index=True)
    merged.to_pickle(config.processed_file)
    return merged


def load_processed_dataset(config):
    """读取已处理的 PKL；缺失时提示先执行 preprocess。"""
    if not config.processed_file.exists():
        raise FileNotFoundError("Run the preprocess stage first: %s" % config.processed_file)
    return pd.read_pickle(config.processed_file)


class StrongLogDataset(Dataset):
    """按窗口提供日志语义和真实长度，用于重构预训练。"""

    def __init__(self, frame):
        self.rows = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        return row["Column"], int(row["logs_len"])


def collate_logs(batch):
    """不等长日志补零到批内同长，同时返回真实长度以屏蔽填充值。"""
    maximum = max(item[1] for item in batch)
    dimension = len(batch[0][0][0])
    padded, lengths = [], []
    for semantic, length in batch:
        padded.append(list(semantic) + [[0.0] * dimension for _ in range(maximum - len(semantic))])
        lengths.append(length)
    return (
        torch.tensor(padded, dtype=torch.float32),
        torch.tensor(lengths, dtype=torch.long),
    )


def make_log_dataloaders(frame, batch_size):
    """创建日志预训练的训练与验证加载器；KPI 直接读取原始窗口。"""
    if "split" not in frame.columns:
        raise ValueError(
            "Processed data is stale: rerun the preprocess stage to create disjoint splits"
        )
    loaders = {}
    for split_name in ("train", "cluster"):
        partition = frame[frame["split"] == split_name]
        loaders[split_name] = DataLoader(
            StrongLogDataset(partition),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_logs,
        )
    return loaders
