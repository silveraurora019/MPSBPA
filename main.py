# 文件名: main.py (MPS + BPA 集成版本)

import logging
import torch
import os
import numpy as np
import random
import argparse
import copy
from pathlib import Path
import torch.nn.functional as F

from utils import set_for_logger
from dataloaders import build_dataloader
# 确保 loss.py 中包含 DiceLoss, JointLoss
from loss import DiceLoss, JointLoss
from nets import build_model

# --- 导入 MPS 聚合器 ---
from aggregator_mps import MPSAggregator
# --- 导入 MPS 相似度计算 (用于服务器端构建参考原型) ---
import mps_similarity as mps
# --- 导入 BPA 工具函数 ---
# 假设 bpa_utils.py 已创建，包含 get_boundary_mask, compute_pixel_margins, compute_prototypes, bpa_alignment_loss
from bpa_utils import get_boundary_mask, compute_pixel_margins, compute_prototypes, bpa_alignment_loss


@torch.no_grad()
def get_client_stats_and_protos(local_models, dataloaders, device, args):
    """
     Algorithm 1 结尾:
    在验证集上评估，提取：
    1. Logits 和 Targets -> 用于 MPS 计算 Margin Profile [cite: 776-777]
    2. Hard/Easy 边界原型 -> 用于 BPA 下一轮对齐 [cite: 778-779]
    """
    all_logits_list = []
    all_targets_list = []
    all_protos_list = [] # List[Dict]

    # 下采样尺寸，用于 MPS 加速 (减小计算量)
    downsample_size = (64, 64) 
    
    # 确定类别数
    num_classes = 3 if args.dataset == 'fundus' else 2

    for model, loader in zip(local_models, dataloaders):
        model.eval()
        client_logits = []
        client_targets = []
        
        # BPA 原型累积容器
        accum_features = []
        accum_margins = []
        accum_targets = []
        
        # 限制验证步数以节省时间，若显存充足可遍历全部
        max_batches = 10 
        batch_count = 0
        
        try:
            for x, target in loader:
                if batch_count >= max_batches: break
                
                x = x.to(device)
                target = target.to(device)
                
                # 1. 模型前向传播
                # UNet_pro 返回 (output, z, shadow_features)
                # features 用于计算边界原型 [cite: 631]
                out = model(x)
                if isinstance(out, tuple):
                    logits, _, features = out
                else:
                    logits = out
                    features = None # 普通 UNet 不支持 BPA
                
                # --- A. 收集 MPS 数据 (Logits/Targets) ---
                # 下采样以减少通信和计算 [cite: 708]
                logits_down = F.interpolate(logits, size=downsample_size, mode='bilinear', align_corners=False)
                if target.dim() == 3:
                    target_u = target.unsqueeze(1)
                else:
                    target_u = target
                target_down = F.interpolate(target_u.float(), size=downsample_size, mode='nearest').long().squeeze(1)
                
                # 展平并存储
                client_logits.append(logits_down.permute(0, 2, 3, 1).reshape(-1, logits_down.shape[1]).cpu())
                client_targets.append(target_down.reshape(-1).cpu())
                
                # --- B. 收集 BPA 数据 (Features/Margins) ---
                # 仅当模型支持且开启 BPA 时 [cite: 611-644]
                if features is not None:
                    # B.1 计算边界掩码 [cite: 603-605]
                    boundary_mask = get_boundary_mask(target.squeeze(1))
                    
                    # B.2 计算像素级 margin [cite: 597]
                    margins = compute_pixel_margins(logits, target.squeeze(1))
                    
                    # B.3 筛选边界像素 (减少存储) [cite: 606]
                    mask_flat = boundary_mask.view(-1)
                    if mask_flat.any():
                        idx = torch.nonzero(mask_flat).squeeze()
                        # 特征需调整为 (N, D)
                        feat_flat = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
                        
                        accum_features.append(feat_flat[idx].cpu())
                        accum_margins.append(margins.view(-1)[idx].cpu())
                        accum_targets.append(target.view(-1)[idx].cpu())

                batch_count += 1
            
            # --- 汇总 MPS 数据 ---
            if len(client_logits) > 0:
                all_logits_list.append(torch.cat(client_logits, dim=0))
                all_targets_list.append(torch.cat(client_targets, dim=0))
            else:
                all_logits_list.append(None)
                all_targets_list.append(None)

            # --- 汇总与计算 BPA 原型 ---
            if len(accum_features) > 0:
                # 拼接所有 batch 的边界数据
                all_f = torch.cat(accum_features, dim=0).to(device) # (N_boundary, D)
                all_m = torch.cat(accum_margins, dim=0).to(device)  # (N_boundary)
                all_t = torch.cat(accum_targets, dim=0).to(device)  # (N_boundary)
                
                # 构造一个全为 True 的 dummy mask，因为 all_f 已经是筛选过的边界像素
                # 为了复用 compute_prototypes，我们需要构造伪造的 (1, H, W) 维度
                # 这里简单处理：直接将展平的数据视为一个 batch=1 的输入
                
                # [cite: 621, 643-644] 计算 Hard/Easy 原型
                # 复用 bpa_utils 中的逻辑，但需要调整维度适配
                # 这里手动实现更直接：
                
                q_hard = args.bpa_q_hard
                q_easy = args.bpa_q_easy
                
                gamma_hard = torch.quantile(all_m, q_hard)
                gamma_easy = torch.quantile(all_m, q_easy)
                
                is_hard = all_m <= gamma_hard
                is_easy = all_m >= gamma_easy
                
                p_hard_dict = {}
                p_easy_dict = {}
                
                for c in range(num_classes):
                    c_mask = (all_t == c)
                    # Hard Proto [cite: 643]
                    idx_h = c_mask & is_hard
                    if idx_h.any():
                        p_hard_dict[c] = all_f[idx_h].mean(dim=0)
                    else:
                        p_hard_dict[c] = torch.zeros(all_f.shape[1], device=device)
                        
                    # Easy Proto [cite: 644]
                    idx_e = c_mask & is_easy
                    if idx_e.any():
                        p_easy_dict[c] = all_f[idx_e].mean(dim=0)
                    else:
                        p_easy_dict[c] = torch.zeros(all_f.shape[1], device=device)
                
                all_protos_list.append({'hard': p_hard_dict, 'easy': p_easy_dict})
            else:
                all_protos_list.append(None)

        except Exception as e:
             logging.error(f"提取 Stats/Protos 时出错: {e}")
             all_logits_list.append(None)
             all_targets_list.append(None)
             all_protos_list.append(None)
    
    return all_logits_list, all_targets_list, all_protos_list


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    parser.add_argument('--data_root', type=str, required=False, default="/data/myn/dataset/Fundus", help="Data directory")
    parser.add_argument('--dataset', type=str, default='fundus', 
                        help="Dataset type: 'fundus' or 'prostate'")
    
    parser.add_argument('--model', type=str, default='unet_pro', help='Model type: unet or unet_pro')

    parser.add_argument('--rounds', type=int, default=300, help='number of maximum communication round')
    parser.add_argument('--epochs', type=int, default=1, help='number of local epochs')
    parser.add_argument('--device', type=str, default='cuda:1', help='The device to run the program')

    parser.add_argument('--log_dir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--save_dir', type=str, required=False, default="./weights/", help='Log directory path')

    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help="L2 regularization strength")
    parser.add_argument('--batch-size', type=int, default=8, help='input batch size for training')
    parser.add_argument('--experiment', type=str, default='experiment_mps_bpa-f-05', help='Experiment name')

    parser.add_argument('--test_step', type=int, default=1)
    
    # --- MPS 参数 [cite: 730-740] ---
    parser.add_argument('--mps_gamma', type=float, default=1.0, help='Gamma for MPS similarity')
    parser.add_argument('--mps_temp', type=float, default=0.1, help='Temperature for softmax weighting in MPS')
    parser.add_argument('--sim_start_round', type=int, default=0, help='Round to start using MPS aggregation')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate for the model')

    # --- BPA 参数 [cite: 730-740] ---
    parser.add_argument('--bpa_start_round', type=int, default=5, help='Round to start BPA alignment')
    parser.add_argument('--bpa_alpha', type=float, default=0.1, help='Weight alpha for BPA loss [cite: 688]')
    parser.add_argument('--bpa_lambda', type=float, default=0.5, help='Weight lambda for easy prototype [cite: 683]')
    parser.add_argument('--bpa_q_hard', type=float, default=0.3, help='Quantile for hard pixels [cite: 620]')
    parser.add_argument('--bpa_q_easy', type=float, default=0.7, help='Quantile for easy pixels [cite: 620]')
    parser.add_argument('--bpa_k', type=int, default=2, help='Top-K neighbors for server prototype construction [cite: 734]')

    args = parser.parse_args()
    return args

def communication(server_model, models, client_weights):
    with torch.no_grad():
        device = next(server_model.parameters()).device
        if not isinstance(client_weights, torch.Tensor):
            client_weights = torch.tensor(client_weights, dtype=torch.float32, device=device)
        else:
            client_weights = client_weights.to(device)
            
        client_weights = client_weights / client_weights.sum()
        
        for key in server_model.state_dict().keys():
            temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32, device=device)
            for client_idx in range(len(client_weights)):
                temp += client_weights[client_idx] * models[client_idx].state_dict()[key].to(device)
            server_model.state_dict()[key].data.copy_(temp)
    return server_model

def train(cid, model, dataloader, device, optimizer, epochs, loss_func, 
          ref_protos=None, args=None):
    """
     Algorithm 1: 客户端本地训练
    """
    model.train()
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    num_classes = 3 if args.dataset == 'fundus' else 2

    for epoch in range(epochs):
        train_acc = 0.
        loss_all = 0.
        if len(dataloader) == 0:
            continue
        
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            
            # 1. 前向传播 [cite: 758]
            # 只有 UNet_pro 返回中间特征 (用于 BPA)
            if is_unet_pro:
                output, _, features = model(x) 
            else:
                output = model(x)
                features = None
                
            optimizer.zero_grad()
            
            # 2. 常规分割损失 L_seg [cite: 759]
            l_seg = loss_func(output, target)
            
            # 3. 计算 BPA 对齐损失 L_bpa [cite: 765-770]
            l_bpa = torch.tensor(0.0, device=device)
            
            # 条件: UNet_pro, 有参考原型, 且 features 可用
            if is_unet_pro and ref_protos is not None and features is not None:
                # 3a. 提取当前 batch 的边界掩码和 Margin [cite: 761-762]
                with torch.no_grad():
                    boundary_mask = get_boundary_mask(target)
                    margins = compute_pixel_margins(output, target)
                
                # 3b. 计算当前 batch 的原型 (用于与参考原型对齐) [cite: 763]
                # 注意: 训练时使用 mini-batch 原型计算 Loss [cite: 690]
                batch_p_hard, batch_p_easy = compute_prototypes(
                    features, margins, target, boundary_mask, 
                    q_hard=args.bpa_q_hard, q_easy=args.bpa_q_easy, 
                    num_classes=num_classes
                )
                
                # 3c. 计算对齐损失 [cite: 683, 768]
                l_bpa = bpa_alignment_loss(
                    batch_p_hard, batch_p_easy, 
                    ref_protos['hard'], ref_protos['easy'], 
                    lambda_easy=args.bpa_lambda
                )
            
            # 4. 总损失 [cite: 688, 772]
            total_loss = l_seg + args.bpa_alpha * l_bpa
            
            loss_all += total_loss.item()
            train_acc += DiceLoss().dice_coef(output, target).item()
            
            total_loss.backward()
            optimizer.step()
        
        if len(dataloader) > 0:
            avg_loss = loss_all / len(dataloader)
            train_acc = train_acc / len(dataloader)
            logging.info('Client: [%d]  Epoch: [%d]  train_loss: %f (seg: %.4f, bpa: %.4f) train_acc: %f'%(
                cid, epoch, avg_loss, l_seg.item(), l_bpa.item(), train_acc))

def test(model, dataloader, device, loss_func):
    model.eval()
    loss_all = 0
    test_acc = 0
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    
    if len(dataloader) == 0:
        return 0.0, 0.0

    with torch.no_grad():
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            if is_unet_pro:
                output, _, _ = model(x)
            else:
                output = model(x)
            loss = loss_func(output, target)
            loss_all += loss.item()
            test_acc += DiceLoss().dice_coef(output, target).item()
        
    acc = test_acc / len(dataloader)
    loss = loss_all / len(dataloader)
    return loss, acc

def main(args):
    set_for_logger(args)
    logging.info(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device)

    # 2. 动态定义客户端列表
    if args.dataset == 'fundus':
        clients = ['site1', 'site2', 'site3', 'site4']
    elif args.dataset == 'prostate':
        clients = ['site1', 'site2', 'site3', 'site4', 'site5', 'site6']
    else:
        raise ValueError(f"Unknown client list for dataset: {args.dataset}")

    # 3. build dataset
    train_dls, val_dls, test_dls, client_weight = build_dataloader(args, clients)
    client_weight_tensor = torch.tensor(client_weight, dtype=torch.float32, device=device)

    # 4. build model
    local_models, global_model = build_model(args, clients, device)

    # --- 初始化 MPS Aggregator ---
    mps_aggregator = MPSAggregator(
        device=device,
        gamma=args.mps_gamma,
        temperature=args.mps_temp
    )
    logging.info(f"MPS Aggregator initialized. Gamma={args.mps_gamma}, Temp={args.mps_temp}")

    # --- BPA 状态初始化 ---
    # 存储每个客户端的“参考边界原型” (Reference Boundary Prototypes)
    # [cite: 790] Algorithm 2: 初始化为零向量或空
    client_ref_protos = [None] * len(clients) 

    loss_fun = JointLoss() 
    
    optimizer = []
    for id in range(len(clients)):
        optimizer.append(torch.optim.Adam(local_models[id].parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99)))

    best_dice = 0
    best_dice_round = 0
    best_local_dice = []

    weight_save_dir = os.path.join(args.save_dir, args.experiment)
    Path(weight_save_dir).mkdir(parents=True, exist_ok=True)
    logging.info('checkpoint will be saved at {}'.format(weight_save_dir))

    
    for r in range(args.rounds):
        logging.info('-------- Commnication Round: %3d --------'%r)

        # 1. 本地训练 [cite: 799]
        # 服务器下发模型 (已在上一轮末尾完成分发) 和 参考原型 [cite: 797]
        for idx, client in enumerate(clients):
            # 只有当轮次 >= bpa_start_round 时才传入参考原型计算 BPA Loss
            ref = client_ref_protos[idx] if r >= args.bpa_start_round else None
            
            train(idx, local_models[idx], train_dls[idx], device, optimizer[idx], 
                  args.epochs, loss_fun, 
                  ref_protos=ref, args=args)
            
        temp_locals = copy.deepcopy(local_models)
        
        # --- 服务器端聚合与原型构建 (MPS + BPA) ---
        
        # 2. 收集客户端统计信息 (Algorithm 2 Step 3)
        # 客户端上传: Delta_theta, M_i (MPS), P_i (BPA) [cite: 801-802]
        logging.info("Retrieving client stats (Margin Profiles & Boundary Prototypes)...")
        logits_list, targets_list, client_protos_list = get_client_stats_and_protos(
            temp_locals, val_dls, device, args
        )
        
        # 3. MPS 聚合逻辑
        if r >= args.sim_start_round:
            logging.info('Calculating Margin Profile Similarity (MPS)...')
            
            # 3a. 计算 MPS 权重 [cite: 807]
            mps_weights = mps_aggregator.compute_weights(logits_list, targets_list)
            
            # 3b. 计算相似度矩阵 S (用于 BPA 邻居选择) [cite: 805]
            # 我们需要显式计算 S 矩阵
            # 过滤无效数据
            valid_l = [l.to(device) for l in logits_list if l is not None]
            valid_t = [t.to(device) for t in targets_list if t is not None]
            
            if mps_weights is not None and len(valid_l) > 1:
                aggr_weights = mps_weights
                
                # [cite: 805] 计算 S 矩阵用于 BPA
                S_matrix = mps.mps_from_logits_targets(
                    valid_l, valid_t, gamma=args.mps_gamma
                )
                
                # --- 4. 构建下一轮的 BPA 参考原型 (Algorithm 2 Step 5)  ---
                logging.info(f"Constructing Reference Prototypes for Next Round (Top-{args.bpa_k} neighbors)...")
                
                # 重新初始化列表
                new_ref_protos = [None] * len(clients)
                
                # 对每个客户端 i
                for i in range(len(clients)):
                    if client_protos_list[i] is None: continue
                    
                    # 4a. 构造行为相似邻域 N_i [cite: 811]
                    # 基于 S[i] 选择 Top-K (排除自己)
                    sims = S_matrix[i].clone()
                    sims[i] = -1.0 # 排除自己
                    
                    # 防止 K 大于有效客户端数
                    actual_K = min(args.bpa_k, len(clients) - 1)
                    if actual_K <= 0: continue
                    
                    topk_weights, topk_indices = torch.topk(sims, actual_K)
                    
                    # 4b. 加权平均构造参考原型 [cite: 815-816]
                    # Ref_P = sum(S_ij * P_j) / sum(S_ij)
                    
                    sum_w = 0.0
                    p_hard_accum = {}
                    p_easy_accum = {}
                    
                    # 初始化累加器
                    first_proto = client_protos_list[i]['hard']
                    for c in first_proto.keys():
                        p_hard_accum[c] = torch.zeros_like(first_proto[c])
                        p_easy_accum[c] = torch.zeros_like(first_proto[c])
                    
                    valid_neighbors = 0
                    for neighbor_idx, w in zip(topk_indices, topk_weights):
                        nid = neighbor_idx.item()
                        w_val = w.item()
                        
                        if client_protos_list[nid] is None: continue
                        
                        sum_w += w_val
                        valid_neighbors += 1
                        
                        # 累加
                        for c in p_hard_accum.keys():
                            p_hard_accum[c] += w_val * client_protos_list[nid]['hard'][c].to(device)
                            p_easy_accum[c] += w_val * client_protos_list[nid]['easy'][c].to(device)
                            
                    # 归一化
                    if valid_neighbors > 0 and sum_w > 1e-6:
                        ref_p = {'hard': {}, 'easy': {}}
                        for c in p_hard_accum.keys():
                            ref_p['hard'][c] = p_hard_accum[c] / sum_w
                            ref_p['easy'][c] = p_easy_accum[c] / sum_w
                        new_ref_protos[i] = ref_p
                
                # 更新参考原型供下一轮使用
                client_ref_protos = new_ref_protos
                
            else:
                logging.warning("MPS computation failed or insufficient clients. Fallback to FedAvg.")
                aggr_weights = client_weight_tensor
            
            # 5. 执行聚合 [cite: 808]
            communication(global_model, temp_locals, aggr_weights)

        else: 
            # 早期轮次使用 FedAvg
            logging.info('Using standard FedAvg aggregation.')
            communication(global_model, temp_locals, client_weight_tensor)


        # 6. 分发全局模型 [cite: 796]
        global_w = global_model.state_dict()
        for idx, client in enumerate(clients):
            local_models[idx].load_state_dict(global_w)


        if r % args.test_step == 0:
            # 7. 测试
            avg_loss = []
            avg_dice = []
            for idx, client in enumerate(clients):
                loss, dice = test(local_models[idx], test_dls[idx], device, loss_fun)
                logging.info('client: %s  test_loss:  %f   test_acc:  %f '%(client, loss, dice))
                avg_dice.append(dice)
                avg_loss.append(loss)

            avg_dice_v = sum(avg_dice) / len(avg_dice) if len(avg_dice) > 0 else 0
            avg_loss_v = sum(avg_loss) / len(avg_loss) if len(avg_loss) > 0 else 0
            
            logging.info('Round: [%d]  avg_test_loss: %f avg_test_acc: %f std_test_acc: %f'%(r, avg_loss_v, avg_dice_v, np.std(np.array(avg_dice))))

            # 保存最佳模型
            if best_dice < avg_dice_v:
                best_dice = avg_dice_v
                best_dice_round = r
                best_local_dice = avg_dice

                weight_save_path = os.path.join(weight_save_dir, 'best.pth')
                torch.save(global_model.state_dict(), weight_save_path)
            

    logging.info('-------- Training complete --------')
    logging.info('Best avg dice score %f at round %d '%( best_dice, best_dice_round))
    for idx, client in enumerate(clients):
        logging.info('client: %s  test_acc:  %f '%(client, best_local_dice[idx] if idx < len(best_local_dice) else 0.0))


if __name__ == '__main__':
    args = get_args()
    main(args)