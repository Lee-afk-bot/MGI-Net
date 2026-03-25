"""
扩散过程逻辑 (Diffusion Process)
对应论文 Fig 2C-E

实现前向扩散和反向去噪过程，支持条件生成
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
from .dit_model import DiTModel


class DiffusionScheduler:
    """
    扩散调度器
    管理噪声调度 β_t, α_t, ᾱ_t
    
    对应论文 Fig 2C 的扩散过程示意
    """
    
    def __init__(self, 
                 T_steps: int = 1000,
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02,
                 schedule_type: str = 'linear'):
        """
        Args:
            T_steps: 扩散步数 (默认 1000，对应论文要求)
            beta_start: 噪声调度起始值
            beta_end: 噪声调度结束值
            schedule_type: 调度类型 ('linear', 'cosine')
        """
        self.T_steps = T_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule_type = schedule_type
        
        # 预计算噪声调度
        self._prepare_schedule()
    
    def _prepare_schedule(self):
        """准备噪声调度系数"""
        if self.schedule_type == 'linear':
            # 线性噪声调度
            self.betas = torch.linspace(
                self.beta_start, self.beta_end, self.T_steps
            )
        elif self.schedule_type == 'cosine':
            # 余弦噪声调度
            s = 0.008
            steps = self.T_steps + 1
            x = torch.linspace(0, self.T_steps, steps)
            alpha_bars = torch.cos(((x / self.T_steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alpha_bars = alpha_bars / alpha_bars[0]
            self.betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")
        
        # 计算 α_t = 1 - β_t
        self.alphas = 1.0 - self.betas
        
        # 计算 ᾱ_t = ∏_{s=1}^t α_s
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # 用于反向过程的系数
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])
        
        # 计算反向过程的方差
        self.betas_prev = self.betas
        self.variance = self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
    
    def get_variance(self, t: torch.Tensor) -> torch.Tensor:
        """获取时间步 t 的方差"""
        return self.variance[t]
    
    def q_sample(self, 
                 x_0: torch.Tensor, 
                 t: torch.Tensor, 
                 noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向扩散过程采样 (Forward Diffusion)
        q(x_t | x_0) = N(x_t; √ᾱ_t x_0, (1-ᾱ_t)I)
        
        Args:
            x_0: 初始数据 [batch_size, ...]
            t: 时间步 [batch_size]
            noise: 噪声 ε ~ N(0, I)
            
        Returns:
            x_t: 加噪后的数据
            noise: 使用的噪声
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # 获取 ᾱ_t
        alpha_bar_t = self.alphas_cumprod[t].view(-1, *[1]*(x_0.dim()-1))
        
        # 重参数化技巧
        x_t = torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise
        
        return x_t, noise
    
    def q_posterior_mean_variance(self, 
                                   x_0: torch.Tensor,
                                   x_t: torch.Tensor,
                                   t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算后验分布 q(x_{t-1} | x_t, x_0) 的均值和方差
        
        Args:
            x_0: 初始数据
            x_t: t 时刻的数据
            t: 时间步
            
        Returns:
            posterior_mean: 后验均值
            posterior_variance: 后验方差
        """
        # 系数计算
        sqrt_recip_alphas = torch.rsqrt(self.alphas_cumprod[t]).view(-1, *[1]*(x_0.dim()-1))
        sqrt_alpha_bar_t = torch.sqrt(self.alphas_cumprod[t]).view(-1, *[1]*(x_0.dim()-1))
        sqrt_1_minus_alpha_bar_t = torch.sqrt(1 - self.alphas_cumprod[t]).view(-1, *[1]*(x_0.dim()-1))
        
        # 后验均值
        posterior_mean = (
            sqrt_recip_alphas * (
                self.alphas_cumprod_prev[t].view(-1, *[1]*(x_0.dim()-1)) * x_t +
                self.betas[t].view(-1, *[1]*(x_0.dim()-1)) * x_0
            )
        )
        
        # 后验方差
        posterior_variance = self.get_variance(t).view(-1, *[1]*(x_0.dim()-1))
        
        return posterior_mean, posterior_variance


class DiffusionProcess(nn.Module):
    """
    扩散过程管理器
    封装前向和反向扩散逻辑
    
    对应论文 Fig 2C-E
    """
    
    def __init__(self, 
                 model: DiTModel,
                 scheduler: Optional[DiffusionScheduler] = None,
                 device: str = 'cuda'):
        """
        Args:
            model: DiT 模型
            scheduler: 扩散调度器
            device: 计算设备
        """
        super().__init__()
        self.model = model
        self.device = device
        self.scheduler = scheduler or DiffusionScheduler(T_steps=model.T_steps)
    
    def forward_diffusion(self, 
                          x_0: torch.Tensor,
                          physical_params: torch.Tensor,
                          t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向扩散过程
        将数据逐步加噪到接近纯噪声
        
        Args:
            x_0: 初始数据 [batch_size, seq_len, latent_dim]
            physical_params: 物理参数 [batch_size, 2]
            t: 可选的时间步
            
        Returns:
            x_t: 加噪后的数据
            noise: 添加的噪声
            t: 使用的时间步
        """
        batch_size = x_0.shape[0]
        
        if t is None:
            # 随机选择时间步
            t = torch.randint(0, self.scheduler.T_steps, (batch_size,), device=self.device)
        
        # 使用调度器进行前向扩散采样
        x_t, noise = self.scheduler.q_sample(x_0, t)
        
        return x_t, noise, t
    
    def reverse_diffusion_step(self,
                                x_t: torch.Tensor,
                                t: torch.Tensor,
                                physical_params: torch.Tensor) -> torch.Tensor:
        """
        单步反向扩散去噪
        
        Args:
            x_t: t 时刻的潜变量
            t: 当前时间步
            physical_params: 物理参数 (T, C)
            
        Returns:
            x_{t-1}: t-1 时刻的潜变量
        """
        # 使用 DiT 模型预测噪声
        with torch.no_grad():
            noise_pred = self.model(x_t, t, physical_params)
        
        # 获取调度系数（确保索引正确）
        batch_size = x_t.shape[0]
        alpha = self.scheduler.alphas[t].view(batch_size, 1, 1)
        alpha_bar = self.scheduler.alphas_cumprod[t].view(batch_size, 1, 1)
        beta = self.scheduler.betas[t].view(batch_size, 1, 1)
        
        # 从 x_t 预测 x_0
        sqrt_recip_alpha_bar = torch.rsqrt(alpha_bar)
        x_0_pred = sqrt_recip_alpha_bar * (x_t - torch.sqrt(1 - alpha_bar) * noise_pred)
        
        # 计算 x_{t-1}
        sqrt_alpha = torch.sqrt(alpha)
        posterior_mean = (1.0 / sqrt_alpha) * (x_t - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * noise_pred)
        
        # 添加随机性 (仅在 t > 0 时)
        if t[0] > 0:
            variance = self.scheduler.get_variance(t).view(batch_size, 1, 1)
            noise = torch.randn_like(x_t)
            x_t_minus_1 = posterior_mean + torch.sqrt(variance) * noise
        else:
            x_t_minus_1 = posterior_mean
        
        return x_t_minus_1
    
    @torch.no_grad()
    def sample(self,
               num_samples: int,
               physical_params: torch.Tensor,
               T_steps: int = 1000,
               return_trajectory: bool = False) -> torch.Tensor:
        """
        完整的反向扩散采样过程 (Reverse Diffusion)
        从纯噪声生成新的晶体结构
        
        Args:
            num_samples: 样本数量
            physical_params: 物理参数 [num_samples, 2]
            T_steps: 扩散步数 (默认 1000)
            return_trajectory: 是否返回整个生成轨迹
            
        Returns:
            samples: 生成的样本 [num_samples, seq_len, latent_dim]
            trajectory: 如果 return_trajectory=True，返回所有中间步骤
        """
        self.model.eval()
        
        # 初始化纯噪声 (x_T ~ N(0, I))
        seq_len = 64  # 序列长度
        latent_dim = self.model.latent_dim
        x_T = torch.randn(num_samples, seq_len, latent_dim, device=self.device)
        
        x_t = x_T
        
        if return_trajectory:
            trajectory = [x_t.cpu()]
        
        # 反向扩散循环
        for i in reversed(range(T_steps)):
            t = torch.full((num_samples,), i, dtype=torch.long, device=self.device)
            
            # 单步去噪
            x_t = self.reverse_diffusion_step(x_t, t, physical_params)
            
            if return_trajectory and i % 100 == 0:
                trajectory.append(x_t.cpu())
        
        if return_trajectory:
            return x_t, trajectory
        else:
            return x_t
    
    def compute_loss(self,
                     x_0: torch.Tensor,
                     physical_params: torch.Tensor) -> torch.Tensor:
        """
        计算扩散模型的训练损失
        
        Args:
            x_0: 真实数据
            physical_params: 物理参数
            
        Returns:
            loss: MSE 损失
        """
        # 前向扩散
        x_t, noise, t = self.forward_diffusion(x_0, physical_params)
        
        # 预测噪声
        noise_pred = self.model(x_t, t, physical_params)
        
        # MSE 损失
        loss = torch.nn.functional.mse_loss(noise_pred, noise)
        
        return loss
    
    def interpolate(self,
                    x_0_start: torch.Tensor,
                    x_0_end: torch.Tensor,
                    physical_params: torch.Tensor,
                    num_interpolations: int = 10) -> torch.Tensor:
        """
        在潜空间中进行插值，生成平滑过渡的晶体结构
        
        Args:
            x_0_start: 起始结构
            x_0_end: 结束结构
            physical_params: 物理参数
            num_interpolations: 插值样本数
            
        Returns:
            interpolations: 插值生成的结构
        """
        # 编码到潜空间 (简化为恒等映射，可替换为 VAE 编码器)
        z_start = x_0_start
        z_end = x_0_end
        
        # 球面线性插值 (Slerp)
        interpolations = []
        for i in range(num_interpolations):
            alpha = i / (num_interpolations - 1)
            z_interp = self.slerp(z_start, z_end, alpha)
            interpolations.append(z_interp)
        
        return torch.stack(interpolations, dim=0)
    
    @staticmethod
    def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
        """
        球面线性插值 (Spherical Linear Interpolation)
        
        Args:
            v0: 起始向量
            v1: 结束向量
            t: 插值比例 [0, 1]
            
        Returns:
            v_interp: 插值结果
        """
        # 归一化向量
        v0_norm = v0 / torch.norm(v0, dim=-1, keepdim=True)
        v1_norm = v1 / torch.norm(v1, dim=-1, keepdim=True)
        
        # 计算夹角
        cos_theta = torch.sum(v0_norm * v1_norm, dim=-1, keepdim=True)
        theta = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
        
        # Slerp 公式
        sin_theta = torch.sin(theta)
        coeff0 = torch.sin((1 - t) * theta) / sin_theta
        coeff1 = torch.sin(t * theta) / sin_theta
        
        v_interp = coeff0 * v0_norm + coeff1 * v1_norm
        
        return v_interp
