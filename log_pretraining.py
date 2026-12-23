"""日志重构预训练：CNN 捕获局部模式，Transformer 建模上下文。"""

from __future__ import annotations

import math

import torch
from torch import nn
from tqdm import tqdm

from utils import save_checkpoint


class PositionalEncoding(nn.Module):
    """添加位置编码，区分事件的时间位置。"""

    def __init__(self, dimension, maximum, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        encoding = torch.zeros(maximum, dimension)
        positions = torch.arange(maximum).float().unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, dimension, 2).float() * (-math.log(10000.0) / dimension)
        )
        encoding[:, 0::2] = torch.sin(positions * frequency)
        encoding[:, 1::2] = torch.cos(positions * frequency)
        self.register_buffer("pe", encoding)

    def forward(self, values):
        return self.dropout(values + self.pe[: values.shape[1]].unsqueeze(0))


def padding_mask(lengths, maximum):
    """真实长度以外的位置标记为 True，供 Transformer 屏蔽补零。"""
    return torch.arange(maximum, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)


class CNNTransformerAE(nn.Module):
    """输入投影、局部卷积、Transformer 编码与语义重构。"""

    def __init__(self, input_dimension, config):
        super().__init__()
        self.in_proj = nn.Linear(input_dimension, config.d_model)
        padding = config.cnn_kernel_size // 2
        self.cnn = nn.Sequential(
            nn.Conv1d(config.d_model, config.cnn_channels, config.cnn_kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Conv1d(config.cnn_channels, config.d_model, config.cnn_kernel_size, padding=padding),
            nn.ReLU(),
        )
        self.pos_enc = PositionalEncoding(
            config.d_model, config.max_sequence_length, config.dropout
        )
        encoder = nn.TransformerEncoderLayer(
            config.d_model, config.nhead, config.feedforward_dimension, config.dropout
        )
        decoder = nn.TransformerEncoderLayer(
            config.d_model, config.nhead, config.feedforward_dimension, config.dropout
        )
        self.transformer_enc = nn.TransformerEncoder(encoder, config.encoder_layers)
        self.transformer_dec = nn.TransformerEncoder(decoder, config.decoder_layers)
        self.out_mlp = nn.Sequential(
            nn.Linear(config.d_model, config.feedforward_dimension),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dimension, input_dimension),
        )

    def encode(self, inputs, lengths=None):
        hidden = self.in_proj(inputs)
        hidden = self.pos_enc(hidden + self.cnn(hidden.transpose(1, 2)).transpose(1, 2))
        mask = padding_mask(lengths, inputs.shape[1]) if lengths is not None else None
        sequence = self.transformer_enc(
            hidden.transpose(0, 1), src_key_padding_mask=mask
        ).transpose(0, 1)
        if mask is None:
            pooled = sequence.mean(dim=1)
        else:
            valid = ~mask
            pooled = (sequence * valid.unsqueeze(2)).sum(1) / valid.sum(1).clamp(min=1).unsqueeze(1)
        return sequence, pooled

    def decode(self, sequence, lengths=None):
        mask = padding_mask(lengths, sequence.shape[1]) if lengths is not None else None
        decoded = self.transformer_dec(
            sequence.transpose(0, 1), src_key_padding_mask=mask
        ).transpose(0, 1)
        return self.out_mlp(decoded)


class StrongLogAutoencoder(nn.Module):
    """日志语义自编码器；保留层名称以兼容既有权重。"""

    def __init__(self, input_dimension, config):
        super().__init__()
        self.log_model = CNNTransformerAE(input_dimension, config)

    def forward(self, inputs, lengths):
        semantic_sequence, semantic_global = self.log_model.encode(inputs, lengths)
        reconstructed = self.log_model.decode(
            semantic_sequence + semantic_global.unsqueeze(1), lengths
        )
        return reconstructed


def masked_reconstruction_loss(prediction, target, lengths):
    """只计算真实事件位置的均方误差，忽略补零位置。"""
    mask = ~padding_mask(lengths, target.shape[1])
    squared_error = (prediction - target).pow(2) * mask.unsqueeze(2)
    denominator = mask.sum().clamp(min=1) * target.shape[2]
    return squared_error.sum() / denominator


def _epoch(loader, model, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    for inputs, lengths in tqdm(loader, desc="Log train" if training else "Log eval"):
        inputs, lengths = inputs.to(device), lengths.to(device)
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            semantic_reconstruction = model(inputs, lengths)
            loss = masked_reconstruction_loss(semantic_reconstruction, inputs, lengths)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.item()
    return total / max(len(loader), 1)


def pretrain_logs(train_loader, validation_loader, input_dimension, config, device):
    """训练集更新参数，验证集只计算重构误差。"""
    model = StrongLogAutoencoder(input_dimension, config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    for epoch in range(config.epochs):
        train_loss = _epoch(train_loader, model, device, optimizer)
        validation_loss = _epoch(validation_loader, model, device)
        print(
            "Log %d/%d: train=%.4f validation=%.4f"
            % (epoch + 1, config.epochs, train_loss, validation_loss)
        )
        save_checkpoint(model, epoch, config.checkpoint_dir)
    return model
