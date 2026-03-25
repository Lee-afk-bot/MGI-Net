"""
物理感知 DiT 架构 (Physics-Aware Diffusion Transformer)
对应论文 Fig 1B, 2A

核心创新：通过 AdaLN (Adaptive Layer Normalization) 将物理变量 (T, C) 注入到 Transformer Block 中
物理变量不是简单的拼接，而是被投影为缩放系数 γ 和偏移系数 β
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class TimestepEmbedder(nn.Module):
    """
    扩散步数嵌入模块
    将扩散步数 t 映射到高维空间
    """
    
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.frequency_embedding_size = frequency_embedding_size
        
        # 频率嵌入层
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True)
        )
    
    @staticmethod
    def timestep_embedding(timesteps: torch.Tensor, freq_embed_size: int, max_period: int = 10000) -> torch.Tensor:
        """
        使用正弦位置编码嵌入扩散步数
        
        Args:
            timesteps: 扩散步数张量 [batch_size]
            freq_embed_size: 频率嵌入维度
            max_period: 最大周期
            
        Returns:
            embedded_timesteps: 嵌入后的张量 [batch_size, freq_embed_size]
        """
        half = freq_embed_size // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        
        args = timesteps[:, None].float() * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        if freq_embed_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        
        return embedding
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: 扩散步数 [batch_size]
            
        Returns:
            t_emb: 时间嵌入 [batch_size, hidden_size]
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class PhysicalConditionEmbedder(nn.Module):
    """
    物理条件嵌入模块
    将温度 T 和浓度 C 等物理变量嵌入到高维空间
    
    对应论文 Eq 1 中的物理参数注入
    """
    
    def __init__(self, physical_dim: int = 2, hidden_size: int = 768):
        """
        Args:
            physical_dim: 物理变量维度 (T, C) = 2
            hidden_size: 隐藏层维度
        """
        super().__init__()
        self.physical_dim = physical_dim
        self.hidden_size = hidden_size
        
        # 物理变量嵌入网络
        self.physical_embed = nn.Sequential(
            nn.Linear(physical_dim, hidden_size // 2, bias=True),
            nn.LayerNorm(hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, hidden_size, bias=True)
        )
    
    def forward(self, physical_params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            physical_params: 物理参数 [batch_size, physical_dim]
                            physical_params[:, 0] = T (温度)
                            physical_params[:, 1] = C (浓度)
                            
        Returns:
            physical_emb: 物理条件嵌入 [batch_size, hidden_size]
        """
        # 归一化物理参数 (假设 T: 700-1000°C, C: 0-10 wt%)
        T_norm = (physical_params[:, 0:1] - 700.0) / 300.0  # 归一化到 [0, 1]
        C_norm = physical_params[:, 1:2] / 10.0  # 归一化到 [0, 1]
        
        normalized_params = torch.cat([T_norm, C_norm], dim=1)
        physical_emb = self.physical_embed(normalized_params)
        
        return physical_emb


class AdaptiveLayerNorm(nn.Module):
    """
    自适应层归一化 (AdaLN)
    核心创新点：物理变量通过 γ (缩放) 和 β (偏移) 影响特征
    
    对应论文 Fig 1B 中的条件注入机制
    """
    
    def __init__(self, normalized_shape: int, condition_dim: int = 768):
        """
        Args:
            normalized_shape: 归一化的形状
            condition_dim: 条件嵌入维度
        """
        super().__init__()
        self.normalized_shape = normalized_shape
        
        # 标准的 LayerNorm 参数
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        
        # 从条件生成 γ 和 β 的投影层
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, 2 * normalized_shape, bias=True)
        )
    
    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 [batch_size, seq_len, normalized_shape]
            condition: 条件嵌入 [batch_size, condition_dim]
            
        Returns:
            x_normalized: 归一化后的特征
        """
        # 生成缩放和偏移系数
        shift_scale = self.adaLN_modulation(condition)
        gamma, beta = shift_scale.chunk(2, dim=-1)
        
        # 调整维度以匹配 x
        gamma = gamma.unsqueeze(1)  # [batch_size, 1, normalized_shape]
        beta = beta.unsqueeze(1)
        
        # 标准 LayerNorm
        x_norm = F.layer_norm(x, [self.normalized_shape], eps=1e-6)
        
        # 应用自适应缩放和偏移
        x_normalized = x_norm * (1 + gamma) + beta
        
        return x_normalized


class TransformerBlock(nn.Module):
    """
    带有 AdaLN 条件的 Transformer Block
    物理变量通过 AdaLN 影响每一层的特征表示
    """
    
    def __init__(self, hidden_size: int = 768, num_heads: int = 12, 
                 mlp_ratio: float = 4.0, condition_dim: int = 768):
        """
        Args:
            hidden_size: 隐藏层维度
            num_heads: 注意力头数
            mlp_ratio: MLP 中间层维度比例
            condition_dim: 条件嵌入维度
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # 自注意力层
        self.norm1 = AdaptiveLayerNorm(hidden_size, condition_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )
        
        # MLP 层
        self.norm2 = AdaptiveLayerNorm(hidden_size, condition_dim)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden_dim, hidden_size),
            nn.Dropout(0.1)
        )
    
    def forward(self, x: torch.Tensor, condition: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: 输入特征 [batch_size, seq_len, hidden_size]
            condition: 条件嵌入 [batch_size, condition_dim]
            attn_mask: 注意力掩码
            
        Returns:
            x: 输出特征 [batch_size, seq_len, hidden_size]
        """
        # 自注意力层 (带 AdaLN 条件)
        x_norm = self.norm1(x, condition)
        attn_output, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask, need_weights=False)
        x = x + attn_output
        
        # MLP 层 (带 AdaLN 条件)
        x_norm = self.norm2(x, condition)
        mlp_output = self.mlp(x_norm)
        x = x + mlp_output
        
        return x


class DiTModel(nn.Module):
    """
    物理感知的 Diffusion Transformer (DiT)
    
    核心特性:
    1. 通过 AdaLN 注入物理参数 T 和 C
    2. 支持潜空间扩散生成
    3. 扩散步数 T_steps = 1000
    
    对应论文 Fig 1B, 2A
    """
    
    def __init__(self, 
                 input_dim: int = 256,
                 hidden_size: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 physical_dim: int = 2,
                 latent_dim: int = 256):
        """
        Args:
            input_dim: 输入维度 (潜空间维度)
            hidden_size: Transformer 隐藏层维度
            depth: Transformer 层数
            num_heads: 注意力头数
            physical_dim: 物理变量维度 (T, C) = 2
            latent_dim: 潜空间维度
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.physical_dim = physical_dim
        self.latent_dim = latent_dim
        
        # 扩散步数设置 (对应论文要求)
        self.T_steps = 1000
        
        # 输入投影层
        self.input_proj = nn.Linear(input_dim, hidden_size)
        
        # 时间嵌入
        self.timestep_embedder = TimestepEmbedder(hidden_size)
        
        # 物理条件嵌入
        self.physical_embedder = PhysicalConditionEmbedder(physical_dim, hidden_size)
        
        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=4.0,
                condition_dim=hidden_size
            ) for _ in range(depth)
        ])
        
        # 最终归一化层
        self.final_norm = AdaptiveLayerNorm(hidden_size, hidden_size)
        
        # 输出投影层
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, input_dim)
        )
    
    def forward(self, 
                x: torch.Tensor,
                t: torch.Tensor,
                physical_params: torch.Tensor,
                **kwargs) -> torch.Tensor:
        """
        DiT 前向传播
        
        Args:
            x: 输入噪声或潜变量 [batch_size, seq_len, input_dim]
            t: 扩散步数 [batch_size]
            physical_params: 物理参数 [batch_size, physical_dim]
                           physical_params[:, 0] = T (温度)
                           physical_params[:, 1] = C (浓度)
                           
        Returns:
            x_out: 预测的噪声 [batch_size, seq_len, input_dim]
        """
        # 时间嵌入
        t_emb = self.timestep_embedder(t)
        
        # 物理条件嵌入
        p_emb = self.physical_embedder(physical_params)
        
        # 融合时间和物理条件
        condition = t_emb + p_emb
        
        # 输入投影
        x = self.input_proj(x)
        
        # 通过 Transformer blocks
        for block in self.blocks:
            x = block(x, condition)
        
        # 最终归一化和输出投影
        x = self.final_norm(x, condition)
        x_out = self.output_proj(x)
        
        return x_out
    
    def get_physical_embedding(self, T: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        """
        获取物理条件的嵌入表示
        
        Args:
            T: 温度 [batch_size]
            C: 浓度 [batch_size]
            
        Returns:
            physical_emb: 物理嵌入 [batch_size, hidden_size]
        """
        physical_params = torch.stack([T, C], dim=1)
        return self.physical_embedder(physical_params)
    
    def sample(self, 
               num_samples: int,
               T: torch.Tensor,
               C: torch.Tensor,
               device: str = 'cuda') -> torch.Tensor:
        """
        采样生成新的晶体结构
        
        Args:
            num_samples: 样本数量
            T: 温度 [num_samples]
            C: 浓度 [num_samples]
            device: 计算设备
            
        Returns:
            samples: 生成的样本 [num_samples, seq_len, latent_dim]
        """
        self.eval()
        
        # 初始化随机噪声
        seq_len = 64  # 序列长度 (可根据实际调整)
        x = torch.randn(num_samples, seq_len, self.latent_dim, device=device)
        
        # 反向扩散过程 (简化版 DDPM 采样)
        with torch.no_grad():
            for i in reversed(range(self.T_steps)):
                if i % 100 == 0:  # 每 100 步打印一次
                    print(f"Sampling step {i}/{self.T_steps}")
                    
                t = torch.full((num_samples,), i, dtype=torch.long, device=device)
                physical_params = torch.stack([T, C], dim=1)
                
                noise_pred = self.forward(x, t, physical_params)
                
                # 简化的 DDPM 采样
                alpha = 0.99
                x = alpha * x + (1 - alpha) * noise_pred
        
        return x
