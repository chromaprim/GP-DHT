import csv
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csgraph,linalg


class MetricLogger(object):
    def __init__(self, attr_names, parse_formats, save_path):
        self._attr_format_dict = OrderedDict(zip(attr_names, parse_formats))
        self._file = open(save_path, "w")
        self._csv = csv.writer(self._file)
        self._csv.writerow(attr_names)
        self._file.flush()

    def log(self, **kwargs):
        self._csv.writerow(
            [
                parse_format % kwargs[attr_name]
                for attr_name, parse_format in self._attr_format_dict.items()
            ]
        )
        self._file.flush()

    def close(self):
        self._file.close()


def torch_total_param_num(net):
    return sum([np.prod(p.shape) for p in net.parameters()])


def torch_net_info(net, save_path=None):
    info_str = (
            "Total Param Number: {}\n".format(torch_total_param_num(net))
            + "Params:\n"
    )
    for k, v in net.named_parameters():
        info_str += "\t{}: {}, {}\n".format(k, v.shape, np.prod(v.shape))
    info_str += str(net)
    if save_path is not None:
        with open(save_path, "w") as f:
            f.write(info_str)
    return info_str


def to_etype_name(rating):
    return str(rating).replace(".", "_")


def make_wavelet_basis(adj, scales=[1, 2, 3]):
    """
    Generate graph wavelet bases from the normalized Laplacian of the adjacency matrix.

    Args:
        adj (scipy.sparse matrix): Adjacency matrix of the graph (shape N x N).
        scales (list of float): List of wavelet scales t.

    Returns:
        dict: A mapping from scale to wavelet basis matrix (numpy.ndarray).
    """
    # Compute normalized graph Laplacian
    L = csgraph.laplacian(adj, normed=True)
    # Determine number of eigenpairs to compute (up to 100 or N-1)
    n = adj.shape[0]
    k = min(n - 1, 100)
    # Compute the smallest k eigenvalues and eigenvectors of L
    eigvals, eigvecs = linalg.eigsh(L, k=k, which='SM')

    basis_dict = {}
    for t in scales:
        # Scale-specific filter
        g = np.exp(-t * eigvals)
        # Construct wavelet basis: U * diag(g) * U^T
        basis = eigvecs.dot(np.diag(g)).dot(eigvecs.T)
        basis_dict[t] = basis

    return basis_dict



def effective_rank(X: torch.Tensor) -> float:
    """
    Compute the Effective Rank of a feature matrix X.
    X should be shape (n_samples, n_features)
    """
    X = X - X.mean(dim=0)  # 中心化
    _, S, _ = torch.linalg.svd(X, full_matrices=False)  # 奇异值分解
    S = S / S.sum()  # 概率化
    S = torch.clamp(S, min=1e-12)  # 防止log 0
    entropy = -(S * torch.log(S)).sum()
    return torch.exp(entropy).item()



class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0, reduction='mean'):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, z1, z2, label):
        # z1: TF embedding, z2: target embedding, label: 1 for pos, 0 for neg
        euclidean_distance = F.pairwise_distance(z1, z2)
        loss = label * torch.pow(euclidean_distance, 2) + \
               (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        return torch.mean(loss) if self.reduction == 'mean' else torch.sum(loss)


class CosineContrastiveLoss(nn.Module):
    def __init__(self, margin=0.5, reduction='mean'):
        super(CosineContrastiveLoss, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, z1, z2, label):
        # 计算余弦相似度 (范围在[-1, 1]之间)
        cosine_sim = F.cosine_similarity(z1, z2)

        # 对于正样本对，我们希望相似度高(接近1)
        # 对于负样本对，我们希望相似度低(低于margin)
        loss = label * (1 - cosine_sim) + \
               (1 - label) * torch.clamp(cosine_sim - self.margin, min=0.0)

        return torch.mean(loss) if self.reduction == 'mean' else torch.sum(loss)


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07, reduction='mean'):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        self.reduction = reduction
        self.cross_entropy = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self, z1, z2, label=None):
        # 标准化向量
        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)

        # 计算相似度矩阵
        logits = torch.matmul(z1, z2.T) / self.temperature

        # 如果提供了标签，使用监督式对比学习
        if label is not None:
            # 创建目标: 正样本对的对角线位置
            labels = torch.arange(z1.size(0)).to(z1.device)
            return self.cross_entropy(logits, labels)
        else:
            # 无监督情况 - 假设z1和z2是同一批数据的两个增强视图
            labels = torch.arange(z1.size(0)).to(z1.device)
            loss_i = self.cross_entropy(logits, labels)
            loss_j = self.cross_entropy(logits.T, labels)
            return (loss_i + loss_j) / 2


class TripletLoss(nn.Module):
    def __init__(self, margin=1.0, reduction='mean'):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, anchor, positive, negative):
        # 计算正负样本距离
        pos_dist = F.pairwise_distance(anchor, positive, 2)
        neg_dist = F.pairwise_distance(anchor, negative, 2)

        # 计算triplet损失
        loss = torch.clamp(pos_dist - neg_dist + self.margin, min=0.0)

        return torch.mean(loss) if self.reduction == 'mean' else torch.sum(loss)


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, reduction='mean'):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(self, features, labels):
        # 标准化特征
        features = F.normalize(features, p=2, dim=1)

        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # 创建掩码以识别正样本对 (相同标签)
        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()

        # 减去对角线 (自身相似度)
        mask = mask.fill_diagonal_(0)

        # 计算指数和
        exp_sim = torch.exp(similarity_matrix)
        sum_exp_sim = torch.sum(exp_sim * (1 - mask), dim=1, keepdim=True)

        # 计算正样本对的概率
        log_prob = similarity_matrix - torch.log(exp_sim.diag().unsqueeze(1) + sum_exp_sim)

        # 只对正样本对计算损失
        loss = - (mask * log_prob).sum(1) / mask.sum(1)

        return loss.mean() if self.reduction == 'mean' else loss.sum()

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    https://arxiv.org/pdf/2004.11362.pdf
    """
    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """
        Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss

        Args:
            features: tensor of shape [batch_size, 2, feature_dim]
            labels: ground truth of shape [batch_size]
            mask: contrastive mask of shape [batch_size, batch_size], mask_{i,j}=1 if sample j
                  has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar
        """
        device = features.device

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...], got {}'.format(features.shape))
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.ones_like(mask).scatter_(1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device), 0)
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


# 改进的SupCon使用示例
class ImprovedSupCon(nn.Module):
    def __init__(self, temperature=0.1, base_temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        device = features.device

        # 特征归一化
        features = F.normalize(features, dim=1)

        # 计算相似度矩阵
        sim_matrix = torch.matmul(features, features.T)

        # 创建正样本掩码
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # 排除自身
        self_mask = torch.eye(labels.size(0)).to(device)
        mask = mask - self_mask

        # 计算困难负样本权重
        with torch.no_grad():
            weights = mask * sim_matrix.detach().exp()
            weights = weights / weights.sum(dim=1, keepdim=True)

        # 计算logits
        logits = sim_matrix / self.temperature

        # 计算加权损失
        exp_logits = torch.exp(logits) * (1 - self_mask)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True))

        # 计算加权平均损失
        loss = - (weights * log_prob * mask).sum(dim=1) / mask.sum(dim=1)
        loss = loss.mean() * self.temperature / self.base_temperature

        # 添加特征分散正则化
        cov = torch.cov(features.T)
        eye = torch.eye(cov.size(0)).to(device)
        disp_loss = torch.norm(cov - eye, p='fro')  # 特征分散损失

        return loss + 0.01 * disp_loss
class ContrastiveLoss1(nn.Module):
    def __init__(self, margin=1.0, reduction='mean'):
        super(ContrastiveLoss1, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, x1, x2, label):
        """
        x1: [B, D] - TF embedding
        x2: [B, D] - Gene embedding
        label: [B]  - 1 for positive pair, 0 for negative pair
        """
        # Ensure float
        label = label.float()

        # 计算欧氏距离
        distance = F.pairwise_distance(x1, x2, p=2)

        # 对比损失函数：
        # 正样本: 距离越小越好 => loss = distance^2
        # 负样本: 距离大于 margin 越好 => loss = max(0, margin - distance)^2
        loss_pos = label * torch.pow(distance, 2)
        loss_neg = (1 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)

        loss = loss_pos + loss_neg

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class GenePairSupCon(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, contrast_features, labels):
        """
        contrast_features: [B, 2, D] 基因对特征（2=基因1、基因2）
        labels: [B] 基因对标签（0/1，是否为有效调控对）
        """
        device = contrast_features.device
        B, N, D = contrast_features.shape  # N=2（基因对）

        # 提取基因对中的两个基因特征
        gene1 = contrast_features[:, 0, :]  # [B, D]
        gene2 = contrast_features[:, 1, :]  # [B, D]

        # 计算同一基因对内部的相似度（正样本）
        pair_sim = torch.sum(gene1 * gene2, dim=1)  # [B]（点积即余弦相似度，因已归一化）

        # 计算不同基因对之间的相似度（负样本）
        # 将基因1和基因2分别与其他所有基因对的基因计算相似度
        all_genes = torch.cat([gene1, gene2], dim=0)  # [2B, D]
        cross_sim = torch.matmul(gene1, all_genes.T)  # [B, 2B]（当前基因1与所有基因的相似度）

        # 掩码：排除同一基因对的基因（只保留不同基因对的负样本）
        mask = torch.eye(B, device=device).repeat(1, 2)  # [B, 2B]，对角线为1（同一基因对）
        cross_sim = cross_sim * (1 - mask)  # 过滤掉同一基因对的基因

        # 构建InfoNCE损失
        # 正样本logits + 负样本logits
        logits = torch.cat([pair_sim.unsqueeze(1), cross_sim], dim=1)  # [B, 1+2B-1]
        logits = logits / self.temperature

        # 标签：正样本在第0位
        targets = torch.zeros(B, dtype=torch.long, device=device)

        # 计算交叉熵损失
        loss = F.cross_entropy(logits, targets)

        return loss