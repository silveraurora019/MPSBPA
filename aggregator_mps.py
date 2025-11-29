# 文件名: aggregator_mps.py
# -*- coding: utf-8 -*-
import torch
import logging
import mps_similarity as mps

class MPSAggregator:
    """
    MPS 聚合器：
    1. 接收各客户端的 Logits 和 Targets。
    2. 调用 mps_similarity 计算 Margin Profile。
    3. 计算相似度矩阵 S。
    4. 将相似度转换为聚合权重 w。
    """
    def __init__(self, device, gamma=1.0, temperature=0.1):
        self.device = device
        self.gamma = gamma
        self.temperature = temperature
        # 定义分位点，可以根据需要调整
        self.quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)

    def compute_weights(self, logits_list, targets_list):
        """
        计算聚合权重
        :param logits_list: List[Tensor], 每个元素形状为 [N_samples, C]
        :param targets_list: List[Tensor], 每个元素形状为 [N_samples]
        """
        # 1. 检查数据有效性
        valid_logits = []
        valid_targets = []
        
        # 过滤掉空的数据（以防某个客户端验证集加载失败）
        for l, t in zip(logits_list, targets_list):
            if l is not None and t is not None and l.shape[0] > 0:
                valid_logits.append(l.to(self.device))
                valid_targets.append(t.to(self.device))
            else:
                logging.warning("发现无效或空的 logits/targets，跳过该客户端。")
                # 为了保持索引对应，插入全零（影响极小）或者处理索引映射。
                # 这里简单起见，我们假设所有客户端都成功，否则回退。
                return None 

        if len(valid_logits) < 2:
            logging.warning("有效客户端数量少于2，无法计算相似度。")
            return None

        try:
            # 2. 计算相似度矩阵 S [M, M]
            # 使用 mps_similarity.py 提供的端到端函数
            S_mps = mps.mps_from_logits_targets(
                logits_list=valid_logits,
                targets_list=valid_targets,
                quantiles=self.quantiles,
                gamma=self.gamma
            )
            
            logging.info(f"MPS 相似度矩阵:\n{S_mps.cpu().numpy()}")

            # 3. 将相似度转换为权重
            # w_i ∝ sum_j S_ij
            # 使用带温度的 softmax 使权重分布更平滑或更尖锐
            w_score = S_mps.sum(dim=1) # [M]
            
            if self.temperature > 0:
                weights = torch.softmax(w_score / self.temperature, dim=0)
            else:
                weights = w_score / w_score.sum()
                
            return weights

        except Exception as e:
            logging.error(f"MPS 计算过程中出错: {e}")
            return None
        
    def construct_ref_prototypes(self, client_protos_list, similarity_matrix, K=3):
        """
        根据 MPS 相似度矩阵构建参考原型
        P_bar_i = sum(S_ij * P_j) / sum(S_ij) for j in Neighbors(i)
        """
        # client_protos_list: List[Dict], 每个元素包含 'hard', 'easy' 字典
        # similarity_matrix: (M, M) Tensor
        
        M = len(client_protos_list)
        ref_protos_list = []
        
        # 确保相似度矩阵在 CPU 上处理方便
        S = similarity_matrix.cpu()
        
        for i in range(M):
            # 1. 寻找邻居
            # 取相似度最高的 K 个 (排除自己)
            sims = S[i].clone()
            sims[i] = -1.0 # 排除自己
            
            actual_K = min(K, M - 1)
            if actual_K <= 0:
                ref_protos_list.append(None) # 无邻居
                continue
                
            # Top-K 索引
            weights, indices = torch.topk(sims, actual_K)
            
            # 2. 加权平均
            sum_weights = 0.0
            p_hard_sum = {}
            p_easy_sum = {}
            
            # 初始化累加器 (假设类别 0, 1)
            # 动态获取类别列表
            if client_protos_list[i] is None: 
                ref_protos_list.append(None)
                continue
                
            classes = client_protos_list[i]['hard'].keys()
            for c in classes:
                p_hard_sum[c] = 0.0
                p_easy_sum[c] = 0.0
            
            valid_neighbor_count = 0
            
            for idx, w in zip(indices, weights):
                j = idx.item()
                w = w.item()
                
                # 跳过无效客户端
                if client_protos_list[j] is None: continue
                
                sum_weights += w
                valid_neighbor_count += 1
                
                for c in classes:
                    # 注意：client_protos_list[j]['hard'][c] 是 Tensor
                    # 我们需要确保它们在同一个 device
                    p_hard = client_protos_list[j]['hard'][c].to(self.device)
                    p_easy = client_protos_list[j]['easy'][c].to(self.device)
                    
                    p_hard_sum[c] += w * p_hard
                    p_easy_sum[c] += w * p_easy
            
            if valid_neighbor_count > 0 and sum_weights > 1e-6:
                ref_p = {'hard': {}, 'easy': {}}
                for c in classes:
                    ref_p['hard'][c] = p_hard_sum[c] / sum_weights
                    ref_p['easy'][c] = p_easy_sum[c] / sum_weights
                ref_protos_list.append(ref_p)
            else:
                ref_protos_list.append(None)
                
        return ref_protos_list