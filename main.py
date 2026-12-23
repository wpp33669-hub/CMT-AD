"""项目入口：预处理、预训练、跨模态 DEC、三态规则拟合与评估。"""

from __future__ import annotations

import argparse
import torch
from types import SimpleNamespace
from pathlib import Path

from config import ExperimentConfig
from data_preprocessing import build_processed_dataset, load_processed_dataset, make_log_dataloaders
from log_pretraining import pretrain_logs
from utils import get_device, seed_everything


def run_optimization(config, device, args, final_test=False):
    """默认训练路径：检查缓存，再训练或续训联合模型。"""
    from feature_cache import build_feature_cache, feature_cache_matches
    from cmkt_optimization import run as optimize

    features = args.features or Path("experiments/cmkt_features_temporal.npz")
    if args.rebuild_features or not feature_cache_matches(
        features, config, args.log_checkpoint, args.kpi_checkpoint
    ):
        build_feature_cache(config, device, features, args.log_checkpoint, args.kpi_checkpoint)
    optimize(
        SimpleNamespace(
            features=str(features),
            output=str(args.experiment_output),
            dimension=args.dimension,
            clusters=args.clusters,
            seed=config.seed,
            batch_size=64,
            updates_per_segment=args.updates_per_segment,
            lr=args.optimization_lr,
            alignment_epochs=5,
            alignment_lr=args.alignment_lr,
            alignment_encoder_lr=args.alignment_encoder_lr,
            epochs=args.optimization_epochs,
            final_test=final_test,
            encoder_lr=args.encoder_lr,
            stability_weight=args.stability_weight,
            resume=str(args.resume) if args.resume else None,
        ),
        config,
        args.log_checkpoint,
        args.kpi_checkpoint,
    )


def run(args):
    """按阶段执行；验证只评估，测试不参与参数与阈值选择。"""
    config = ExperimentConfig()
    if args.source is not None:
        config.data.source_csv = args.source
    if args.templates is not None:
        config.data.template_csv = args.templates
    if args.bert_model is not None:
        config.data.bert_model_dir = args.bert_model
    if args.bert_vocab is not None:
        config.data.bert_vocab_file = args.bert_vocab
    if args.processed is not None:
        config.data.processed_file = args.processed
    config.data.max_rows = args.max_rows
    seed_everything(config.seed)
    torch.set_num_threads(4)
    device = get_device()
    print("PyTorch device:", device)

    if args.stage in ("evaluate", "fit-decision"):
        from cmkt_optimization import evaluate_checkpoint

        fitting = args.stage == "fit-decision"
        output = args.evaluation_output or args.checkpoint.parent / (
            "validation_decision.json" if fitting else "reloaded_test.json"
        )
        evaluate_checkpoint(
            args.checkpoint,
            args.features,
            split="cluster" if fitting else "test",
            output=output,
            refit_decision=fitting,
        )
        return
    if args.stage == "optimize":
        run_optimization(config, device, args, final_test=args.final_test)
        return

    frame = None
    if args.stage in ("preprocess", "all"):
        frame = build_processed_dataset(config.data, device)
        print("Processed %d windows -> %s" % (len(frame), config.data.processed_file))
    if args.stage in ("pretrain-kpi", "all"):
        from feature_cache import pretrain_compact

        seed_everything(config.seed)
        pretrain_compact(config, device)
    if args.stage in ("pretrain-log", "all"):
        if frame is None:
            frame = load_processed_dataset(config.data)
        loaders = make_log_dataloaders(frame, config.log.batch_size)
        seed_everything(config.seed)
        pretrain_logs(
            loaders["train"],
            loaders["cluster"],
            config.data.window_length,
            config.log,
            device,
        )

    if args.stage == "all":
        run_optimization(config, device, args, final_test=True)


def parse_args():
    """集中定义此入口支持的命令行选项。"""
    parser = argparse.ArgumentParser(description="CMT-AD multimodal anomaly detection")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=(
            "preprocess",
            "pretrain-kpi",
            "pretrain-log",
            "optimize",
            "fit-decision",
            "evaluate",
            "all",
        ),
        help="pipeline stage (default: all)",
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--templates", type=Path, help="template_id/template mapping CSV")
    parser.add_argument("--bert-model", type=Path)
    parser.add_argument("--bert-vocab", type=Path)
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--max-rows", type=int, default=60_000)
    parser.add_argument("--log-checkpoint", type=Path)
    parser.add_argument("--kpi-checkpoint", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument(
        "--experiment-output", type=Path, default=Path("checkpoints_CMKT_temporal")
    )
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--optimization-epochs", type=int, default=2)
    parser.add_argument(
        "--updates-per-segment", type=int, default=118,
        help="maximum optimizer updates per alignment or DEC segment",
    )
    parser.add_argument("--optimization-lr", type=float, default=1e-5)
    parser.add_argument("--alignment-lr", type=float, default=1e-3)
    parser.add_argument("--alignment-encoder-lr", type=float, default=1e-5)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="evaluate independent test after validation selection",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints_CMKT_temporal/best.pth")
    )
    parser.add_argument("--evaluation-output", type=Path)
    parser.add_argument("--encoder-lr", type=float, default=2e-8)
    parser.add_argument("--stability-weight", type=float, default=0.06)
    parser.add_argument("--resume", type=Path, help="warm-start joint weights and centers")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
