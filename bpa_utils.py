# 文件名: bpa_utils.py
import torch
import torch.nn.functional as F
import numpy as np

def get_boundary_mask(targets, kernel_size=7):
    """
    使用形态学梯度 (膨胀 - 腐蚀) 提取边界掩码 B(x)。
    
    参数:
    - kernel_size: 控制边界带的宽度。
      k=3 -> 窄边界 (默认)
      k=7 -> 扩展边界 (包含距离真实边界约 3 像素的区域)
    """
    if targets.dim() == 3:
        targets_u = targets.unsqueeze(1)
    else:
        targets_u = targets
    
    pad = kernel_size // 2
    targets_float = targets_u.float()
    
    # 膨胀: MaxPool, 腐蚀: -MaxPool(-x)
    dilated = F.max_pool2d(targets_float, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-targets_float, kernel_size=kernel_size, stride=1, padding=pad)
    
    boundary = (dilated - eroded) > 0
    return boundary.squeeze(1) # (B, H, W) bool

def compute_pixel_margins(logits, targets):
    """
    计算像素级 margin
    m_p(x) = z_{y_p} - max_{c != y_p} z_c
    """
    # logits: (B, C, H, W)
    if targets.dim() == 3:
        targets_u = targets.unsqueeze(1) # (B, 1, H, W)
    else:
        targets_u = targets
        
    # 获取真实类别的 logit
    true_logits = torch.gather(logits, 1, targets_u.long()).squeeze(1) # (B, H, W)
    
    # 获取其他类别的最大 logit
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, targets_u.long(), False)
    
    masked_logits = logits.masked_fill(~mask, float('-inf'))
    max_other_logits, _ = masked_logits.max(dim=1) # (B, H, W)
    
    margins = true_logits - max_other_logits
    return margins

def compute_prototypes(features, margins, targets, boundary_mask, q_hard=0.2, q_easy=0.8, num_classes=2):
    """
    计算 hard/easy 边界原型
    """
    # features: (B, D, H, W) -> (N_total, D)
    # margins: (B, H, W)
    
    device = features.device
    D = features.shape[1]
    
    # 1. 展平并只选择边界像素
    mask_flat = boundary_mask.reshape(-1)
    boundary_idx = torch.nonzero(mask_flat).squeeze()
    
    if boundary_idx.numel() == 0:
        # 如果没有边界像素，返回零向量
        empty_proto = {c: torch.zeros(D, device=device) for c in range(num_classes)}
        return empty_proto, empty_proto

    # 提取边界处的数据
    b_features = features.permute(0, 2, 3, 1).reshape(-1, D)[boundary_idx]
    b_margins = margins.reshape(-1)[boundary_idx]
    b_targets = targets.reshape(-1)[boundary_idx]
    
    # 2. 计算分位点阈值
    # 注意：这里是在当前 batch (或 validation set) 上计算
    gamma_hard = torch.quantile(b_margins, q_hard)
    gamma_easy = torch.quantile(b_margins, q_easy)
    
    is_hard = b_margins <= gamma_hard
    is_easy = b_margins >= gamma_easy
    
    protos_hard = {}
    protos_easy = {}
    
    for c in range(num_classes):
        class_mask = (b_targets == c)
        
        # Hard 原型
        idx_hard = class_mask & is_hard
        if idx_hard.any():
            protos_hard[c] = b_features[idx_hard].mean(dim=0)
        else:
            protos_hard[c] = torch.zeros(D, device=device)
            
        # Easy 原型
        idx_easy = class_mask & is_easy
        if idx_easy.any():
            protos_easy[c] = b_features[idx_easy].mean(dim=0)
        else:
            protos_easy[c] = torch.zeros(D, device=device)
            
    return protos_hard, protos_easy

def bpa_alignment_loss(local_protos_hard, local_protos_easy, ref_protos_hard, ref_protos_easy, lambda_easy=0.5):
    """
    计算 BPA 对齐损失
    L = sum_c (||P_hard - Ref_hard||^2 + lambda * ||P_easy - Ref_easy||^2)
    """
    loss = 0.0
    valid_classes = 0
    
    for c in local_protos_hard.keys():
        # 如果参考原型不存在或为零（可能是第一轮或无邻居），跳过
        if c not in ref_protos_hard: continue
        
        ph = local_protos_hard[c]
        ref_ph = ref_protos_hard[c]
        
        pe = local_protos_easy[c]
        ref_pe = ref_protos_easy[c]
        
        # 简单检查是否为零向量 (避免对齐空原型)
        if torch.sum(ref_ph**2) == 0: continue
        
        l_hard = F.mse_loss(ph, ref_ph)
        l_easy = F.mse_loss(pe, ref_pe)
        
        loss += l_hard + lambda_easy * l_easy
        valid_classes += 1
        
    if valid_classes > 0:
        return loss / valid_classes
    else:
        return torch.tensor(0.0, device=local_protos_hard[0].device)