"""混合训练集更新参数、拟合参考与三态规则；验证集选模型，测试集只评估。"""
from __future__ import annotations
import copy
import json
import hashlib
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import ExperimentConfig
from regularization import CMKTRegularizer, dec_soft_assign, transfer_stability_loss
from utils import get_device, seed_everything
from feature_cache import JointFeatureEncoder


DECISION_PROTOCOL = "reference-three-state-v1"


def metrics(labels, predictions):
    """异常标签固定为 1，汇总二分类指标。"""
    result = {
        k: float(fn(labels, predictions, zero_division=0))
        for k, fn in [("precision", precision_score), ("recall", recall_score), ("f1", f1_score)]
    }
    result.update(
        accuracy=float(accuracy_score(labels, predictions)),
        confusion_matrix=confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        predicted_anomaly_fraction=float(np.mean(predictions)),
    )
    return result


def global_dec_target(assignments):
    """用完整训练集的簇频率构造 DEC 目标，避免各批次目标不一致。"""
    sharpened = assignments.square() / assignments.sum(0).clamp(min=1e-8)
    return (sharpened / sharpened.sum(1, keepdim=True).clamp(min=1e-8)).detach()


class AnchoredCMKT(nn.Module):
    """投影并融合两种模态；重构仅用于无中心对齐预热。"""

    def __init__(self, log_dim, kpi_dim, config, dimension):
        super().__init__()
        config.modality_dimension = config.common_dimension = dimension
        self.config = config
        self.feature_encoder = None
        self.log_projection = nn.Linear(log_dim, dimension)
        self.kpi_projection = nn.Linear(kpi_dim, dimension)
        self.regularizer = CMKTRegularizer(config)
        self.decoder = nn.Linear(dimension, log_dim + kpi_dim)
        for layer in [self.regularizer.proj_log, self.regularizer.proj_kpi]:
            nn.init.eye_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Residual fusion starts from the information-preserving average.
        nn.init.zeros_(self.regularizer.fuse[-1].weight)
        nn.init.zeros_(self.regularizer.fuse[-1].bias)
        self.register_buffer("log_mean", torch.zeros(log_dim))
        self.register_buffer("kpi_mean", torch.zeros(kpi_dim))
        self.register_buffer("log_scale", torch.ones(log_dim))
        self.register_buffer("kpi_scale", torch.ones(kpi_dim))

    @torch.no_grad()
    def initialize(self, train_log, train_kpi):
        """训练特征的 PCA 初始化投影与重构层，不使用验证或测试数据。"""
        for name, values in [("log", train_log), ("kpi", train_kpi)]:
            getattr(self, name + "_mean").copy_(values.mean(0))
            getattr(self, name + "_scale").copy_(values.std(0, unbiased=False).clamp(min=0.05))
        normalized_logs, normalized_kpis = self.normalize(train_log, train_kpi)
        joint_features = torch.cat([normalized_logs, normalized_kpis], 1).cpu().numpy()
        pca = PCA(
            n_components=self.config.common_dimension, random_state=42, svd_solver="randomized"
        ).fit(joint_features[::2])
        pca_components = torch.tensor(pca.components_, device=train_log.device)
        pca_mean = torch.tensor(pca.mean_, device=train_log.device)
        log_dimension = normalized_logs.shape[1]
        self.log_projection.weight.copy_(2 * pca_components[:, :log_dimension])
        self.kpi_projection.weight.copy_(2 * pca_components[:, log_dimension:])
        self.log_projection.bias.copy_(-pca_components @ pca_mean)
        self.kpi_projection.bias.copy_(-pca_components @ pca_mean)
        self.decoder.weight.copy_(pca_components.T)
        self.decoder.bias.copy_(pca_mean)
        print("PCA retained variance:", float(pca.explained_variance_ratio_.sum()), flush=True)

    def normalize(self, logs, kpis):
        """按训练统计量标准化，并平衡两种模态的维度差异。"""
        logs = ((logs - self.log_mean) / self.log_scale).clamp(-20, 20) / (logs.shape[1] ** 0.5)
        kpis = ((kpis - self.kpi_mean) / self.kpi_scale).clamp(-20, 20) / (kpis.shape[1] ** 0.5)
        return logs, kpis

    def forward(self, logs, kpis, centers=None):
        """返回融合表示、迁移损失、重构损失和稳定性损失。"""
        if self.feature_encoder is not None:
            logs, kpis = self.feature_encoder(logs)
        normalized_logs, normalized_kpis = self.normalize(logs, kpis)
        log_features, kpi_features = (
            self.log_projection(normalized_logs),
            self.kpi_projection(normalized_kpis),
        )
        if centers is None:
            transfer_loss = self.regularizer.center_free_alignment_loss(log_features, kpi_features)
            fused_features = self.regularizer.forward_no_centers(log_features, kpi_features)
        else:
            transfer_loss, fused_features, *_ = self.regularizer(
                log_features, kpi_features, centers
            )
        reconstruction_loss = fused_features.new_zeros(())
        if centers is None:
            reconstruction_loss = F.mse_loss(
                self.decoder(fused_features),
                torch.cat([normalized_logs, normalized_kpis], 1).detach(),
            )
        stability_loss = fused_features.new_zeros(())
        if centers is not None and self.training:
            stability_loss = transfer_stability_loss(
                self.regularizer.proj_log(log_features),
                self.regularizer.proj_kpi(kpi_features),
                centers,
                self.config.dec_alpha,
                self.config.stability_cross_weight,
                self.config.stability_margin,
            )
        return fused_features, transfer_loss, reconstruction_loss, stability_loss


class CachedDEC(nn.Module):
    """融合编码器加可训练聚类中心；保留原类名以兼容现有调用。"""

    def __init__(self, encoder, centers):
        super().__init__()
        self.encoder = encoder
        self.cluster_centers = nn.Parameter(centers.clone())

    def forward(self, log_inputs, kpi_inputs):
        fused_features, transfer_loss, _, stability_loss = self.encoder(
            log_inputs, kpi_inputs, self.cluster_centers
        )
        return (
            dec_soft_assign(fused_features, self.cluster_centers, self.encoder.config.dec_alpha),
            fused_features,
            transfer_loss,
            stability_loss,
        )


@torch.no_grad()
def infer(model, log_inputs, kpi_inputs, batch_size=1024):
    """无梯度推断，返回每个窗口的簇概率和融合表示。"""
    model.eval()
    all_assignments = []
    all_features = []
    if model.encoder.feature_encoder is not None:
        batch_size = 128
    for start in range(0, len(log_inputs), batch_size):
        assignments, fused_features, *_ = model(
            log_inputs[start : start + batch_size], kpi_inputs[start : start + batch_size]
        )
        all_assignments.append(assignments)
        all_features.append(fused_features)
    return torch.cat(all_assignments), torch.cat(all_features)


def file_sha256(path):
    """分块计算文件摘要，检查模型、数据和缓存是否匹配。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def nearest_center_distance(features, centers):
    """分块计算最近中心的欧氏距离，避免一次占用过多显存。"""
    centers = centers.to(device=features.device, dtype=torch.float64)
    return torch.cat([
        torch.cdist(chunk.double(), centers, compute_mode="donot_use_mm_for_euclid_dist")
        .min(1).values
        for chunk in features.split(1024)
    ])


@torch.no_grad()
def fit_normal_reference(model, normal_logs, normal_kpis, encoded=None):
    """CMT-AD 实现扩展：用训练集正常标签校准评分参考，不参与梯度更新。"""
    normal_assignments, normal_features = (
        infer(model, normal_logs, normal_kpis) if encoded is None else encoded
    )
    reference_clustering = KMeans(
        n_clusters=min(32, len(normal_features[::3])), n_init=3, random_state=42
    )
    reference_clustering.fit(normal_features.cpu().numpy()[::3])
    reference_centers = torch.tensor(
        reference_clustering.cluster_centers_, device=normal_logs.device, dtype=torch.float64
    )
    distances = nearest_center_distance(normal_features, reference_centers)
    return {
        "centers": reference_centers,
        "scale": torch.quantile(distances, 0.95).clamp(min=1e-6),
        "rarity": -normal_assignments.mean(0).clamp(min=1e-8).log(),
    }


@torch.no_grad()
def score_with_reference(model, log_inputs, kpi_inputs, reference, encoded=None):
    """使用已保存的正常参考评分，不在验证／测试分布上重新拟合参考。"""
    assignments, fused_features = (
        infer(model, log_inputs, kpi_inputs) if encoded is None else encoded
    )
    distances = nearest_center_distance(fused_features, reference["centers"]) / reference["scale"]
    anomaly_scores = distances + 0.1 * (assignments * reference["rarity"]).sum(1)
    return np.round(anomaly_scores.cpu().numpy(), 5), assignments.argmax(1).cpu().numpy()


@torch.no_grad()
def fit_three_state_decision(training_scores, training_features):
    """训练评分聚成低／中／高三类；高分组提供候选异常中心，不读取异常标签。"""
    if len(np.unique(training_scores)) < 3:
        raise ValueError("Three-state fitting requires at least three distinct training scores")
    clustering = KMeans(n_clusters=3, n_init=10, random_state=42)
    score_centers = np.sort(clustering.fit(training_scores.reshape(-1, 1)).cluster_centers_.ravel())
    boundaries = (score_centers[:-1] + score_centers[1:]) * 0.5
    abnormal_core = training_features.double().cpu().numpy()[training_scores >= boundaries[1]]
    abnormal_centers = KMeans(
        n_clusters=min(3, len(abnormal_core)), n_init=10, random_state=42
    ).fit(abnormal_core).cluster_centers_
    return {
        "score_centers": torch.tensor(score_centers),
        "boundaries": torch.tensor(boundaries),
        "abnormal_centers": torch.tensor(abnormal_centers),
    }


@torch.no_grad()
def predict_three_states(scores, features, reference, decision):
    """0 正常、1 过渡、2 异常；仅过渡样本比较两类参考中心的最近距离。"""
    states = np.searchsorted(decision["boundaries"].cpu().numpy(), scores, side="right")
    predictions = (states == 2).astype(np.int64)
    transitional = states == 1
    if transitional.any():
        selected = features[torch.tensor(transitional, device=features.device)]
        normal_distance = nearest_center_distance(selected, reference["centers"])
        abnormal_distance = nearest_center_distance(selected, decision["abnormal_centers"])
        predictions[transitional] = (abnormal_distance < normal_distance).cpu().numpy()
    return predictions, states


def three_state_report(labels, scores, features, reference, decision):
    """汇总最终二分类指标，以及距离细分前的三态窗口数量。"""
    predictions, states = predict_three_states(scores, features, reference, decision)
    report = metrics(labels, predictions)
    report["state_counts"] = dict(zip(
        ("normal", "transitional", "abnormal"), np.bincount(states, minlength=3).tolist()
    ))
    return report


def joint_inputs(feature_encoder, split, device):
    """分区转换为全局窗口索引，供联合模型读取固定输入。"""
    start = 0
    for name, size in feature_encoder.split_sizes.items():
        if name == split:
            indices = torch.arange(start, start + size, device=device)
            return indices, indices
        start += size
    raise ValueError("Unknown split: %s" % split)


def joint_optimizer(module, lr, encoder_lr):
    """基编码器与投影／融合／中心使用不同学习率。"""
    groups = []
    for is_encoder, rate in ((False, lr), (True, encoder_lr)):
        parameters = [
            p
            for name, p in module.named_parameters()
            if p.requires_grad and ("feature_encoder." in name) == is_encoder
        ]
        if parameters:
            groups.append({"params": parameters, "lr": rate})
    return torch.optim.Adam(groups, weight_decay=0)


def run(args, experiment=None, log_checkpoint=None, kpi_checkpoint=None):
    """联合训练完整流程：训练集更新，验证集评估，保存最佳非空簇模型。"""
    seed_everything(args.seed)
    torch.set_num_threads(4)
    device = get_device()
    # 1. 读取缓存并明确分区用途；cluster 是历史命名，实际对应验证集。
    cached_data = np.load(args.features)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if "protocol" not in cached_data or str(cached_data["protocol"]) != "mixed-train-v4":
        raise ValueError("Rebuild features and pretrain on the complete mixed training split first")
    train_logs = torch.tensor(cached_data["train_log"], device=device)
    train_kpis = torch.tensor(cached_data["train_kpi"], device=device)
    normal_train_mask = torch.tensor(cached_data["train_y"] == 0, device=device)
    experiment = experiment or ExperimentConfig()
    cmkt_config = experiment.cmkt
    encoder = AnchoredCMKT(
        train_logs.shape[1], train_kpis.shape[1], cmkt_config, args.dimension
    ).to(device)
    resume_state = torch.load(args.resume, map_location=device) if args.resume else None
    if resume_state and resume_state["feature_cache_sha256"] != file_sha256(args.features):
        raise ValueError("Warm-start checkpoint and feature cache differ")
    if not resume_state:
        encoder.initialize(train_logs, train_kpis)
    # 2. 固定窗口按索引读取，两侧编码器始终参与联合训练。
    encoder.feature_encoder = JointFeatureEncoder(
        experiment, log_checkpoint=log_checkpoint, kpi_checkpoint=kpi_checkpoint
    ).to(device)
    if file_sha256(experiment.data.source_csv) != str(cached_data["source_signature"]):
        raise ValueError("Raw inputs differ from the feature cache source")
    train_logs, train_kpis = joint_inputs(encoder.feature_encoder, "train", device)
    validation_logs, validation_kpis = joint_inputs(encoder.feature_encoder, "cluster", device)
    if resume_state:
        model = CachedDEC(encoder, resume_state["state_dict"]["cluster_centers"])
        model.load_state_dict(resume_state["state_dict"])
    initial_log = encoder.feature_encoder.log_model.log_model.in_proj.weight.detach().clone()
    initial_kpi = encoder.feature_encoder.kpi_model.GAE_kpi.node_lstm.lstm.weight_ih_l0.detach().clone()
    reference_logs, reference_kpis = train_logs[normal_train_mask], train_kpis[normal_train_mask]
    print(
        "Split roles:",
        {
            "optimization_train": len(train_logs),
            "validation_only": len(validation_logs),
            "normal_reference": len(reference_logs),
        },
        flush=True,
    )
    train_batches = DataLoader(
        torch.arange(len(train_logs)), batch_size=args.batch_size, shuffle=True
    )
    # 每段重新打乱样本，达到更新预算即停止；验证仍使用完整验证集。
    updates_per_segment = min(len(train_batches), args.updates_per_segment)
    if updates_per_segment < 1:
        raise ValueError("updates_per_segment must be positive")
    # 3. 从头训练时先做无中心对齐；续训时沿用检查点中的对齐结果。
    if not resume_state:
        optimizer = joint_optimizer(encoder, args.alignment_lr, args.alignment_encoder_lr)
        for epoch in range(args.alignment_epochs):
            encoder.train()
            alignment_losses = []
            for batch_indices in tqdm(
                islice(train_batches, updates_per_segment), total=updates_per_segment,
                desc="Alignment %d" % (epoch + 1), mininterval=30, ascii=True
            ):
                _, transfer_loss, reconstruction_loss, _ = encoder(
                    train_logs[batch_indices], train_kpis[batch_indices]
                )
                total_loss = reconstruction_loss + 0.01 * transfer_loss
                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(encoder.parameters(), 5)
                optimizer.step()
                alignment_losses.append([total_loss.item(), reconstruction_loss.item()])
            print("Alignment", epoch + 1, np.mean(alignment_losses, 0).tolist(), flush=True)
    # 4. 初始化聚类中心，或恢复续训模型及其中心。
    if not resume_state:
        with torch.no_grad():
            encoder.eval()
            fused_features = torch.cat([
                encoder(train_logs[i : i + 128], train_kpis[i : i + 128])[0]
                for i in range(0, len(train_logs), 128)
            ])
        centers = torch.tensor(
            KMeans(n_clusters=args.clusters, n_init=10, random_state=args.seed)
            .fit(fused_features.cpu().numpy())
            .cluster_centers_,
            device=device,
        )
        model = CachedDEC(encoder, centers)
    initial_centers = model.cluster_centers.detach().clone()
    optimizer = joint_optimizer(model, args.lr * 0.2, args.encoder_lr)
    validation_labels = cached_data["cluster_y"]
    best_validation_f1 = -1
    best_model_state = None
    best_reference = best_decision = None
    best_epoch = None
    history = []
    # 5. 训练集产生 DEC 目标，验证集选模型；二者始终分开。
    for epoch in range(args.epochs + 1):
        assignments, fused_features = infer(model, train_logs, train_kpis)
        counts = np.bincount(assignments.argmax(1).cpu().numpy(), minlength=args.clusters)
        target_distribution = global_dec_target(assignments)
        normal_reference = fit_normal_reference(
            model,
            reference_logs,
            reference_kpis,
            encoded=(assignments[normal_train_mask], fused_features[normal_train_mask]),
        )
        training_scores, _ = score_with_reference(
            model, train_logs, train_kpis, normal_reference, encoded=(assignments, fused_features)
        )
        decision = fit_three_state_decision(training_scores, fused_features)
        validation_encoded = infer(model, validation_logs, validation_kpis)
        anomaly_scores, _ = score_with_reference(
            model, validation_logs, validation_kpis, normal_reference, encoded=validation_encoded
        )
        report = three_state_report(
            validation_labels, anomaly_scores, validation_encoded[1], normal_reference, decision
        )
        report.update(
            epoch=epoch,
            dec_cluster_counts=counts.tolist(),
            feature_std=float(fused_features.std(0).mean()),
            score_boundaries=decision["boundaries"].tolist(),
        )
        history.append(report)
        print("Validation", json.dumps(report), flush=True)
        if (
            report["f1"] > best_validation_f1
            and (counts > 0).all()
            and (epoch > 0 or args.stability_weight == 0)
        ):
            best_validation_f1 = report["f1"]
            best_model_state = copy.deepcopy(model.state_dict())
            best_reference = copy.deepcopy(normal_reference)
            best_decision = copy.deepcopy(decision)
            best_epoch = epoch
        if epoch == args.epochs:
            break
        model.train()
        batch_losses = []
        for batch_indices in tqdm(
            islice(train_batches, updates_per_segment), total=updates_per_segment,
            desc="DEC %d" % (epoch + 1), mininterval=30, ascii=True
        ):
            (
                batch_assignments,
                _,
                transfer_loss,
                stability_loss,
            ) = model(train_logs[batch_indices], train_kpis[batch_indices])
            clustering_loss = F.kl_div(
                batch_assignments.clamp(min=1e-8).log(),
                target_distribution[batch_indices],
                reduction="batchmean",
            )
            # transfer_loss 已包含结构项 0.2 和语义项 0.05 的权重。
            total_loss = (
                clustering_loss
                + transfer_loss
                + args.stability_weight * stability_loss
            )
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            batch_losses.append(
                [
                    clustering_loss.item(),
                    transfer_loss.item(),
                    stability_loss.item(),
                ]
            )
        print(
            "Losses [DEC, structural + semantic, stability]:",
            np.mean(batch_losses, axis=0).tolist(),
            flush=True,
        )
    if best_model_state is None:
        raise RuntimeError("No valid noncollapsed checkpoint")
    model.load_state_dict(best_model_state)
    encoder_updates = {
        "log_weight_change_l2": float(
            (encoder.feature_encoder.log_model.log_model.in_proj.weight - initial_log).norm()
        ),
        "kpi_weight_change_l2": float(
            (encoder.feature_encoder.kpi_model.GAE_kpi.node_lstm.lstm.weight_ih_l0 - initial_kpi).norm()
        ),
    }
    print("Encoder updates:", encoder_updates, flush=True)
    # 6. 模型、正常参考、三态规则来自同一最佳轮次，测试时不重新拟合。
    normal_reference, decision = best_reference, best_decision
    torch.save(
        {
            "state_dict": best_model_state,
            "args": vars(args),
            "config": cmkt_config,
            "reference": {key: value.cpu() for key, value in normal_reference.items()},
            "decision": {key: value.cpu() for key, value in decision.items()},
            "decision_protocol": DECISION_PROTOCOL,
            "feature_cache_sha256": file_sha256(args.features),
            "validation_f1": best_validation_f1,
            "joint_config": experiment,
            "source_signature": str(cached_data["source_signature"]),
            "encoder_updates": encoder_updates,
            "protocol": "mixed-train-v4",
            "selected_epoch": best_epoch,
            "center_change_l2": float((model.cluster_centers - initial_centers).norm()),
        },
        output_dir / "best.pth",
    )
    (output_dir / "validation.json").write_text(
        json.dumps({"args": vars(args), "history": history}, indent=2)
    )
    if args.final_test:
        test_logs, test_kpis = joint_inputs(encoder.feature_encoder, "test", device)
        test_encoded = infer(model, test_logs, test_kpis)
        anomaly_scores, _ = score_with_reference(
            model, test_logs, test_kpis, normal_reference, encoded=test_encoded
        )
        report = three_state_report(
            cached_data["test_y"], anomaly_scores, test_encoded[1], normal_reference, decision
        )
        report["encoder_updates"] = encoder_updates
        (output_dir / "test.json").write_text(json.dumps(report, indent=2))
        print("Independent final test", report, flush=True)


def evaluate_checkpoint(
    checkpoint, features=None, split="test", output=None, refit_decision=False
):
    """默认读取保存的规则；显式 refit_decision 才从训练集拟合并保存三态规则。"""
    if refit_decision and split != "cluster":
        raise ValueError("Fit the decision on training inputs and report on the validation split")
    seed_everything(42)
    torch.set_num_threads(4)
    device = get_device()
    state = torch.load(checkpoint, map_location=device)
    if not refit_decision and "decision" not in state:
        raise ValueError("Checkpoint has no three-state rule; run main.py fit-decision first")
    feature_path = features or state["args"]["features"]
    if file_sha256(feature_path) != state["feature_cache_sha256"]:
        raise ValueError("Feature cache differs from the cache used by this checkpoint")
    with np.load(feature_path) as cached_data:
        encoder = AnchoredCMKT(
            cached_data["train_log"].shape[1],
            cached_data["train_kpi"].shape[1],
            state["config"],
            state["args"]["dimension"],
        ).to(device)
        experiment = state["joint_config"]
        if file_sha256(experiment.data.source_csv) != state["source_signature"]:
            raise ValueError("Raw inputs differ from the checkpoint source")
        encoder.feature_encoder = JointFeatureEncoder(
            experiment, vectors=state["state_dict"]["encoder.feature_encoder.templates"][:-1],
            pretrained=False,
        ).to(device)
        model = CachedDEC(encoder, state["state_dict"]["cluster_centers"].to(device))
        model.load_state_dict(state["state_dict"])
        normal_reference = {key: value.to(device) for key, value in state["reference"].items()}
        if refit_decision:
            train_inputs = joint_inputs(encoder.feature_encoder, "train", device)
            train_q, train_features = infer(model, *train_inputs)
            training_scores, _ = score_with_reference(
                model, *train_inputs, normal_reference, encoded=(train_q, train_features)
            )
            state["decision"] = fit_three_state_decision(training_scores, train_features)
        log_inputs, kpi_inputs = joint_inputs(encoder.feature_encoder, split, device)
        encoded = infer(model, log_inputs, kpi_inputs)
        anomaly_scores, clusters = score_with_reference(
            model, log_inputs, kpi_inputs, normal_reference, encoded=encoded
        )
        report = three_state_report(
            cached_data[split + "_y"], anomaly_scores, encoded[1], normal_reference, state["decision"]
        )
        if refit_decision:
            state["decision_protocol"] = DECISION_PROTOCOL
            state["validation_f1"] = report["f1"]
            state["reference"] = {key: value.cpu() for key, value in normal_reference.items()}
            torch.save(state, checkpoint)
        report.update(
            split=split,
            decision_protocol=state["decision_protocol"],
            score_boundaries=state["decision"]["boundaries"].tolist(),
            dec_cluster_counts=np.bincount(clusters, minlength=state["args"]["clusters"]).tolist(),
            checkpoint_sha256=file_sha256(checkpoint),
        )
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved checkpoint evaluation:", json.dumps(report), flush=True)
    return report


