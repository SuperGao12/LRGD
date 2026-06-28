import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np
from IPython import embed


class CrossEntropyLabelSmooth(nn.Module):
    """Cross entropy loss with label smoothing regularizer.
    Reference:
    Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    Equation: y = (1 - epsilon) * y + epsilon / K.
    Args:
        num_classes (int): number of classes.
        epsilon (float): weight.
    """

    def __init__(self, num_classes=0, epsilon=0.1, topk_smoothing=False):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1).cuda()
        self.k = 1 if not topk_smoothing else self.num_classes // 50

    def forward(self, inputs, targets):
        """
        Args:
            inputs: prediction matrix (before softmax) with shape (batch_size, num_classes)
            targets: ground truth labels with shape (num_classes)
        """
        log_probs = self.logsoftmax(inputs)
        if self.k > 1:
            topk = torch.argsort(-log_probs)[:, :self.k]
            targets = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1 - self.epsilon)
            targets += torch.zeros_like(log_probs).scatter_(1, topk, self.epsilon / self.k)
        else:
            targets = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
            targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        loss = (- targets * log_probs).mean(0).sum()
        return loss





##################
def cosine_dist(x, y):
    """
    Args:
      x: pytorch Variable, with shape [B, m, d]
      y: pytorch Variable, with shape [B, n, d]
    Returns:
      dist: pytorch Variable, with shape [B, m, n]
    """
    B = x.size(0)
    m, n = x.size(1), y.size(1)
    x_norm = torch.pow(x, 2).sum(2, keepdim=True).sqrt().expand(B, m, n)
    y_norm = torch.pow(y, 2).sum(2, keepdim=True).sqrt().expand(B, n, m).transpose(-2, -1)
    xy_intersection = x @ y.transpose(-2, -1)
    dist = xy_intersection / (x_norm * y_norm)
    return torch.abs(dist)


class Dissimilar(object):
    def __init__(self, dynamic_balancer=True):
        self.dynamic_balancer = dynamic_balancer

    def __call__(self, features):
        B, N, C = features.shape
        dist_mat = cosine_dist(features, features)  # B*N*N
        # dist_mat = euclidean_dist(features, features)
        # 上三角index
        top_triu = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
        _dist = dist_mat[:, top_triu]

        # 1.用softmax替换平均，使得相似度更高的权重更大
        if self.dynamic_balancer:
            weight = F.softmax(_dist, dim=-1)
            dist = torch.mean(torch.sum(weight * _dist, dim=1))
        # 2.直接平均
        else:
            dist = torch.mean(_dist, dim=(0, 1))
        return dist
########################


class WeightedCrossEntropyLoss(nn.Module):
    """
    加权的交叉熵损失类
    """

    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, input, target, target_cross,reduction='mean'):

        # log_probs= softmax(input)
        log_probs = F.log_softmax(input,dim=1)

        batch_size = target.shape[0]
        nll_loss = -log_probs[range(batch_size), target]  # 形状 (N,)

        nll_loss = nll_loss * torch.sin(target_cross.T)
        # nll_loss = nll_loss * (target_cross.T)
        # nll_loss = nll_loss * (target_cross.T).pow(2)
        # nll_loss = nll_loss * torch.exp(target_cross.T)

        # Step 4: 聚合损失
        if reduction == 'mean':
            return nll_loss.mean()
        elif reduction == 'sum':
            return nll_loss.sum() #  / batch_size
        else:  # 'none'
            return nll_loss


class CMDAloss(nn.Module):
    def __init__(self):
        super(CMDAloss, self).__init__()
        self.KL = nn.KLDivLoss(reduction='sum')

    def forward(self, f_out_rgb, f_out_ir, memory_rgb_hat, memory_ir_hat, r2i, i2r):
        r2i_tensor = torch.tensor(list(r2i.values()), dtype=torch.long)
        offset1 = len(i2r)  # CMhl
        r2i_tensor = torch.cat((r2i_tensor, r2i_tensor + offset1))  # CMhl

        i2r_tensor = torch.tensor(list(i2r.values()), dtype=torch.long)
        offset2 = len(r2i)  # CMhl
        i2r_tensor = torch.cat((i2r_tensor, i2r_tensor + offset2))  # CMhl

        f_out_rgb = F.normalize(f_out_rgb,dim=1)
        f_out_ir = F.normalize(f_out_ir,dim=1)


        similarity_rgb_matrix_2 = torch.cdist(f_out_rgb, memory_rgb_hat)
        similarity_rgb_matrix_2 = similarity_rgb_matrix_2 / similarity_rgb_matrix_2.max()
        similarity_rgb_matrix_2 = F.softmax(similarity_rgb_matrix_2 ,dim=1)


        similarity_rgb_ir_matrix_2 = torch.cdist(f_out_rgb, memory_ir_hat[r2i_tensor])
        similarity_rgb_ir_matrix_2 = similarity_rgb_ir_matrix_2 / similarity_rgb_ir_matrix_2.max()
        similarity_rgb_ir_matrix_2 = F.softmax(similarity_rgb_ir_matrix_2, dim=1)


        kl_rgb_2 = self.KL(F.log_softmax(similarity_rgb_matrix_2,dim=1), F.softmax(similarity_rgb_ir_matrix_2,dim=1)) + self.KL(
            F.log_softmax(similarity_rgb_ir_matrix_2,dim=1), F.softmax(similarity_rgb_matrix_2,dim=1))

        similarity_ir_matrix_2 = torch.cdist(f_out_ir, memory_ir_hat)
        similarity_ir_matrix_2 = similarity_ir_matrix_2/similarity_ir_matrix_2.max()

        similarity_ir_rgb_matrix_2 = torch.cdist(f_out_ir, memory_rgb_hat[i2r_tensor])
        similarity_ir_rgb_matrix_2 = similarity_ir_rgb_matrix_2/similarity_ir_rgb_matrix_2.max()

        kl_ir_2 = self.KL(F.log_softmax(similarity_ir_matrix_2,dim=1), F.softmax(similarity_ir_rgb_matrix_2,dim=1)) + self.KL(
            F.log_softmax(similarity_ir_rgb_matrix_2,dim=1), F.softmax(similarity_ir_matrix_2,dim=1))

        return 100 * (kl_rgb_2 + kl_ir_2)




class Adapt_Fusion(torch.nn.Module):
    def __init__(self, lambda_val=0.95):
        super(Adapt_Fusion, self).__init__()
        self.lambda_val = lambda_val  # 插值系数


    def forward(self, f_rgb, m_ir, labels_p):

        f_rgb = f_rgb.float()
        m_ir = m_ir.float()
        labels_p = labels_p.float()

        sum_P = torch.sum(labels_p, dim=1, keepdim=True)
        norm_P = labels_p / sum_P
        weighted_ir = torch.mm(norm_P, m_ir)
        f_rgb_updated = self.lambda_val * f_rgb + (1 - self.lambda_val) * weighted_ir

        return f_rgb_updated


class AdaptiveContrastiveLoss(torch.nn.Module):
    def __init__(self,temp=0.2):
        super(AdaptiveContrastiveLoss, self).__init__()
        self.temp = temp

    def forward(self, feat_rgb, feat_rgb_a, labels):

        feat_rgb = F.normalize(feat_rgb, p=2, dim=1)
        feat_rgb_a = F.normalize(feat_rgb_a, p=2, dim=1)

        n = labels.shape[0]
        row = labels.unsqueeze(1).repeat(1, n)
        col = labels.unsqueeze(0).repeat(n, 1)
        mask = (row == col).float()

        sim_weight = torch.mm(feat_rgb, feat_rgb.t())  # [batch_size, batch_size]

        w_pos = torch.softmax(sim_weight / self.temp, dim=1)
        w_neg = torch.softmax(-sim_weight / self.temp, dim=1)

        feat_prob = torch.softmax(torch.mm(feat_rgb, feat_rgb_a.t()) / self.temp,dim=1)

        loss_pull = -(mask * w_pos * torch.log(feat_prob)).sum(dim=1).mean()
        loss_push = -((1-mask) * w_neg * torch.log(1 - feat_prob)).sum(dim=1).mean()

        loss = loss_pull + loss_push

        return loss