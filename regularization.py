"""置信度融合、结构／语义一致性和论文稳定性正则。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def entropy_confidence(assignments, epsilon=1e-8):
    """分配越集中，归一化熵越低，置信度越高。"""
    assignments = assignments.clamp(min=epsilon)
    entropy = -(assignments * assignments.log()).sum(dim=1)
    entropy /= torch.log(assignments.new_tensor(assignments.shape[1])) + epsilon
    return 1.0 - entropy


def dec_soft_assign(features, centers, alpha=1.0, epsilon=1e-12):
    """由特征与中心距离计算 Student-t 软分配，再逐行归一化。"""
    distance = ((features.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(dim=2)
    assignments = (1.0 + distance / alpha).pow(-(alpha + 1.0) / 2.0)
    return assignments / assignments.sum(dim=1, keepdim=True).clamp(min=epsilon)


def pkt_loss(teacher, student, temperature=0.2, epsilon=1e-8):
    """对齐批内样本关系的概率分布，保留跨模态结构信息。"""
    teacher, student = F.normalize(teacher, dim=-1), F.normalize(student, dim=-1)
    left = F.softmax(teacher @ teacher.T / temperature, dim=1).clamp(min=epsilon)
    right = F.softmax(student @ student.T / temperature, dim=1).clamp(min=epsilon)
    return (left * (left.log() - right.log())).sum(dim=1).mean()


def transfer_stability_loss(
    log_features, kpi_features, centers, alpha=1.0, cross_weight=1.0, margin=1.0
):
    """论文式（14）—（17）：软中心拉近、指数分离和跨模态不同簇的欧氏间隔。"""
    off_diagonal = ~torch.eye(len(centers), dtype=torch.bool, device=centers.device)
    pairs = max(len(centers) * (len(centers) - 1), 1)
    soft_centers, intra = [], log_features.new_zeros(())
    for features in (log_features, kpi_features):
        q = dec_soft_assign(features, centers, alpha)
        centroid = q.T @ features / (q.sum(0)[:, None] + 1e-10)
        distances = (features[:, None] - centroid[None]).square().sum(-1)
        pull = (q * distances).sum(1).mean()
        separation = (centroid[:, None] - centroid[None]).square().sum(-1)
        push = (-separation[off_diagonal]).exp().sum() / pairs
        intra = intra + pull + push
        soft_centers.append(centroid)
    cross_distances = torch.cdist(soft_centers[0], soft_centers[1])
    cross = F.relu(margin - cross_distances[off_diagonal]).sum() / pairs
    return intra + cross_weight * cross


class CMKTRegularizer(nn.Module):
    """估计模态置信度，融合后约束结构与语义。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.proj_log = nn.Linear(config.modality_dimension, config.common_dimension)
        self.proj_kpi = nn.Linear(config.modality_dimension, config.common_dimension)
        self.fuse = nn.Sequential(
            nn.Linear(config.common_dimension, config.common_dimension),
            nn.ReLU(),
            nn.Linear(config.common_dimension, config.common_dimension),
        )
        self.prototypes = nn.Parameter(
            torch.randn(config.semantic_prototypes, config.common_dimension)
        )

    def _prototype_assignment(self, features):
        return F.softmax(
            F.normalize(features, dim=-1)
            @ F.normalize(self.prototypes, dim=-1).T
            / self.config.semantic_temperature,
            dim=1,
        )

    @staticmethod
    def _kl(left, right, epsilon=1e-8):
        left, right = left.clamp(min=epsilon), right.clamp(min=epsilon)
        return (left * (left.log() - right.log())).sum(dim=1).mean()

    def forward_no_centers(self, log_features, kpi_features):
        """聚类中心尚未初始化时，先等权融合完成对齐预热。"""
        projected_log, projected_kpi = self.proj_log(log_features), self.proj_kpi(kpi_features)
        mixed = 0.5 * (projected_log + projected_kpi)
        return mixed + self.fuse(mixed)

    def center_free_alignment_loss(self, log_features, kpi_features):
        """中心初始化之前的对齐损失，不使用真实异常标签。"""
        projected_log, projected_kpi = self.proj_log(log_features), self.proj_kpi(kpi_features)
        middle = self.forward_no_centers(log_features, kpi_features)
        loss = F.mse_loss(projected_log, projected_kpi)
        loss += self.config.structural_weight * pkt_loss(
            projected_log, projected_kpi, self.config.pkt_temperature
        )
        loss += 0.5 * (F.mse_loss(middle, projected_log) + F.mse_loss(middle, projected_kpi))
        return loss

    def forward(self, log_features, kpi_features, centers):
        """置信度门控融合，计算论文的结构与语义一致性损失。"""
        projected_log, projected_kpi = self.proj_log(log_features), self.proj_kpi(kpi_features)
        log_confidence = entropy_confidence(
            dec_soft_assign(projected_log, centers, self.config.dec_alpha)
        )
        kpi_confidence = entropy_confidence(
            dec_soft_assign(projected_kpi, centers, self.config.dec_alpha)
        )
        log_confidence = log_confidence + self.config.gate_confidence_floor
        kpi_confidence = kpi_confidence + self.config.gate_confidence_floor
        denominator = log_confidence + kpi_confidence + 1e-8
        log_weight, kpi_weight = log_confidence / denominator, kpi_confidence / denominator
        mixed = log_weight.unsqueeze(1) * projected_log + kpi_weight.unsqueeze(1) * projected_kpi
        middle = mixed + self.fuse(mixed)
        loss = (1 - log_weight).mean() * (
            self.config.structural_weight
            * pkt_loss(middle, projected_log, self.config.pkt_temperature)
        )
        loss += (1 - kpi_weight).mean() * (
            self.config.structural_weight
            * pkt_loss(middle, projected_kpi, self.config.pkt_temperature)
        )
        if self.config.semantic_weight > 0:
            middle_assignment = self._prototype_assignment(middle)
            semantic = (1 - log_weight).mean() * self._kl(
                middle_assignment, self._prototype_assignment(projected_log)
            )
            semantic += (1 - kpi_weight).mean() * self._kl(
                middle_assignment, self._prototype_assignment(projected_kpi)
            )
            loss += self.config.semantic_weight * semantic
        return loss, middle, log_weight, kpi_weight


