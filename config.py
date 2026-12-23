"""统一实验配置；数据、两侧编码器、跨模态约束和 DEC 参数按阶段分组。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class DataConfig:
    """输入路径、窗口长度、列名和固定语义模型配置。"""

    source_csv: Path = BASE_DIR / "msds_transformer_suitable_60000.csv"
    template_csv: Path = BASE_DIR / "template_processed.csv"
    bert_model_dir: Path = Path(r"D:\wpp\AD_CMKT\Bert\bert-base-uncased")
    bert_vocab_file: Path = Path(r"D:\wpp\AD_CMKT\Bert\bert-base-uncased-vocab.txt")
    processed_file: Path = Path("df_msds_mixed_train.pkl")
    max_rows: int = 60_000
    window_length: int = 20
    kpi_feature_count: int = 5
    kpi_columns: tuple[str, ...] = ("value1", "value2", "value3", "value4", "value5")
    label_column: str = "label"
    local_feature_profile: str = "compact"
    least_log_events: int = 5
    event_column: str = "templateid_grouped"


@dataclass
class KPIConfig:
    """KPI 模型结构与重构预训练参数。"""

    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    patience: int = 5
    lstm_hidden: int = 32
    top_k: int = 2
    checkpoint_dir: Path = Path("checkpoints_KPI_temporal")


@dataclass
class LogConfig:
    """日志 CNN–Transformer 的结构与重构预训练参数。"""

    batch_size: int = 64
    epochs: int = 12
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    d_model: int = 128
    cnn_channels: int = 128
    cnn_kernel_size: int = 3
    nhead: int = 8
    encoder_layers: int = 2
    decoder_layers: int = 2
    feedforward_dimension: int = 256
    dropout: float = 0.1
    max_sequence_length: int = 200
    # 保留该字段以兼容历史缓存签名；当前日志模型不使用图分支。
    graph_hidden: int = 128
    checkpoint_dir: Path = Path("checkpoints_Log_mixed_train")


@dataclass
class CMKTConfig:
    """共享表示、置信度融合和各类约束的参数。"""
    modality_dimension: int = 32
    common_dimension: int = 32
    # Student-t parameter used by DEC; this is not the paper's regularization alpha.
    dec_alpha: float = 1.0
    pkt_temperature: float = 0.2
    # Paper notation: structural-consistency balance beta.
    structural_weight: float = 0.2
    semantic_prototypes: int = 16
    semantic_temperature: float = 0.2
    # Paper notation: semantic-consistency balance lambda.
    semantic_weight: float = 0.05
    stability_cross_weight: float = 1.0
    stability_margin: float = 1.0
    # 平滑低置信度窗口，避免微小熵差异使某个模态独占融合。
    gate_confidence_floor: float = 0.01


@dataclass
class ExperimentConfig:
    """组合各阶段配置，供训练、保存和重载使用。"""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    kpi: KPIConfig = field(default_factory=KPIConfig)
    log: LogConfig = field(default_factory=LogConfig)
    cmkt: CMKTConfig = field(default_factory=CMKTConfig)
