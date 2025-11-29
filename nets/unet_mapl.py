# 文件名: nets/unet_mapl.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from .unet import _block, UNet_pro  # 复用您现有的基础模块

class PromptGenerator(nn.Module):
    """
    Prompt 生成器：将 MPS Profile (例如长度为5的分位点向量) 映射为瓶颈层特征维度的向量。
    """
    def __init__(self, input_dim=5, output_dim=512, hidden_dim=64):
        super(PromptGenerator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=False),  # 避免 inplace 错误
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, output_dim),
            # 这里保持线性输出，让网络自主学习 Prompt 的幅度
        )

    def forward(self, x):
        # x: [B, input_dim]
        return self.net(x)

class UNet_MAPL(UNet_pro):
    """
    支持 MPS Prompt 注入的 U-Net。
    继承自您现有的 UNet_pro。
    """
    def __init__(self, in_channels=3, out_channels=2, init_features=32, 
                 quantile_len=5, dropout_p=0.0, **kwargs):
        # 初始化父类 UNet_pro
        super(UNet_MAPL, self).__init__(in_channels, out_channels, init_features, dropout_p=dropout_p, **kwargs)
        
        # 计算瓶颈层的特征维度。
        # 在 UNet_pro 中，bottleneck 输出是 features * 16。
        # 默认 init_features=32 -> bottleneck=512
        self.bottleneck_dim = init_features * 16
        
        # 实例化 Prompt 生成器
        # 注意：这个生成器是模型的一部分，会随模型一起训练
        self.prompt_generator = PromptGenerator(
            input_dim=quantile_len, 
            output_dim=self.bottleneck_dim
        )
        
    def forward(self, x, mps_profile):
        """
        Args:
            x: 图像 [B, C, H, W]
            mps_profile: 当前客户端的 MPS Profile [B, K] 或 [K]
        """
        # --- 编码器部分 (与原 UNet_pro 相同) ---
        enc1 = self.encoder1(x)
        enc1_ = self.pool1(enc1)
        enc2 = self.encoder2(enc1_)
        enc2_ = self.pool2(enc2)
        enc3 = self.encoder3(enc2_)
        enc3_ = self.pool3(enc3)
        enc4 = self.encoder4(enc3_)
        enc4_ = self.pool4(enc4)
        
        bottleneck = self.bottleneck(enc4_) # [B, 512, H/16, W/16]

        # --- MAPL 核心逻辑: Prompt 注入 ---
        # 1. 确保 profile 是 batch 形式
        if mps_profile.dim() == 1:
            # [K] -> [B, K]
            mps_profile = mps_profile.unsqueeze(0).expand(x.size(0), -1)
        
        # 2. 生成 Prompt 特征
        # prompt_emb: [B, 512]
        prompt_emb = self.prompt_generator(mps_profile)
        
        # 3. 注入 Prompt (空间广播相加，类似于 FiLM 的 Bias 项)
        # [B, 512] -> [B, 512, 1, 1]
        prompt_emb = prompt_emb.unsqueeze(-1).unsqueeze(-1)
        
        # 将 Prompt 叠加到瓶颈层特征上
        # 这样模型可以根据 profile 动态调整特征的分布
        bottleneck = bottleneck + prompt_emb
        
        # --- 后续处理 (计算 z, shadow 等辅助变量，与原 UNet_pro 保持一致) ---
        z = F.adaptive_avg_pool2d(bottleneck, 2).view(bottleneck.shape[0], -1)

        # --- 解码器部分 (与原 UNet_pro 相同) ---
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        
        shadow = dec1
        out = self.conv(dec1)
        
        return out, z, shadow