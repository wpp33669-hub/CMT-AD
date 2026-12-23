"""论文 KPI 分支：LSTM 余弦构图、两层 GCN 编码、GCN＋MLP 重构序列。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from utils import load_weights


class NodeLSTMEncoder(nn.Module):
    """分别读取每个指标的序列，用最后状态表示时域特征。"""

    def __init__(self, hidden_dimension=32):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_dimension, batch_first=True)

    def forward(self, values):
        _, (hidden, _) = self.lstm(values.unsqueeze(-1).float())
        return hidden[-1]


class GraphConvolution(nn.Module):
    """批量图卷积：先变换节点特征，再聚合邻居信息。"""

    def __init__(self, input_dimension, output_dimension):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dimension, output_dimension))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        support = features @ self.weight
        return F.relu(adjacency @ support)


class StrongKPIEncoder(nn.Module):
    """以 LSTM 时间特征构图，再用两层 GCN 提取时空表示。"""

    def __init__(self, hidden, top_k):
        super().__init__()
        self.top_k = top_k
        self.node_lstm = NodeLSTMEncoder(hidden)
        self.gc1 = GraphConvolution(hidden, hidden)
        self.gc2 = GraphConvolution(hidden, hidden)

    def forward(self, values):
        """输入 [批量, 指标数, 时间长度]，返回节点表示与带自环的邻接矩阵。"""
        batch_size, node_count, length = values.shape
        temporal = self.node_lstm(values.reshape(batch_size * node_count, length)).reshape(
            batch_size, node_count, -1
        )
        unit = F.normalize(temporal, dim=-1)
        similarity = unit @ unit.transpose(1, 2)
        identity = torch.eye(node_count, device=values.device).unsqueeze(0)
        similarity = similarity.masked_fill(identity.bool(), -float("inf"))
        neighbors = similarity.topk(min(self.top_k, node_count - 1), dim=-1).indices
        # 按论文式（2）—（3）取 Top-K 并加自环，使用 A + I 传播。
        adjacency = torch.zeros_like(similarity).scatter_(2, neighbors, 1.0) + identity
        encoded = self.gc2(self.gc1(temporal, adjacency), adjacency)
        return encoded, adjacency


class KPIAutoencoder(nn.Module):
    """GCN＋MLP 重构原 KPI 窗口；预训练只使用均方误差。"""

    def __init__(self, data_config, config):
        super().__init__()
        self.data_config = data_config
        hidden = config.lstm_hidden
        self.GAE_kpi = StrongKPIEncoder(hidden, config.top_k)
        self.decoder_gcn = GraphConvolution(hidden, hidden)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, data_config.window_length)
        )

    def encode_batch(self, batch):
        """输出 [批量, 指标数, 32]，供跨模态特征提取使用。"""
        return self.GAE_kpi(batch.transpose(1, 2))[0]

    def forward(self, batch):
        encoded, adjacency = self.GAE_kpi(batch.transpose(1, 2))
        reconstructed = self.decoder_mlp(self.decoder_gcn(encoded, adjacency))
        return F.mse_loss(reconstructed, batch.transpose(1, 2))


def _epoch(loader, model, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    for batch in tqdm(loader, desc="KPI train" if training else "KPI eval"):
        batch = batch[:, :, : model.data_config.kpi_feature_count].to(device)
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            loss = model(batch)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.item()
    return total / max(len(loader), 1)


def pretrain_kpi(train_loader, validation_loader, data_config, config, device):
    """训练分区更新参数，按验证重构误差保存最佳权重并早停。"""
    model = KPIAutoencoder(data_config, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = config.checkpoint_dir / "train_model_best.pth"
    best_loss, stale_epochs = float("inf"), 0
    for epoch in range(config.epochs):
        train_loss = _epoch(train_loader, model, device, optimizer)
        validation_loss = _epoch(validation_loader, model, device)
        print(
            "KPI %d/%d: train=%.4f validation=%.4f"
            % (epoch + 1, config.epochs, train_loss, validation_loss)
        )
        if validation_loss < best_loss:
            best_loss, stale_epochs = validation_loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break
    load_weights(model, checkpoint, device)
    return model
