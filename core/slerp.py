"""
Slerp 伪时间插值引擎 (Pseudo-temporal Interpolation)
对应论文 Eq 1, Fig 2F

核心功能：通过球面线性插值在潜空间中生成中间态
解决"小数据困境"，将数据从 N=12 扩展到 N=1500

公式 (1):
D_interp = sin((1-α)θ)/sin(θ) * D_700 + sin(αθ)/sin(θ) * D_750

物理意义：变量 α 与温度梯度直接挂钩，确保生成的中间态具有热力学意义
"""

import torch
import numpy as np
from typing import Tuple, List, Optional


class SlerpInterpolator:
    """
    球面线性插值引擎
    
    用于在两个晶体结构之间生成平滑的过渡态
    模拟晶体生长的连续演化过程
    """
    
    def __init__(self, latent_dim: int = 256):
        """
        Args:
            latent_dim: 潜空间维度
        """
        self.latent_dim = latent_dim
    
    def slerp(self, 
              v0: torch.Tensor, 
              v1: torch.Tensor, 
              alpha: float) -> torch.Tensor:
        """
        球面线性插值 (Spherical Linear Interpolation)
        
        Args:
            v0: 起始向量 D_700 [batch_size, latent_dim]
            v1: 结束向量 D_750 [batch_size, latent_dim]
            alpha: 插值系数，范围 [0, 1]
                  alpha = 0 -> 返回 v0
                  alpha = 1 -> 返回 v1
                  
        Returns:
            v_interp: 插值结果 D_interp
            
        对应论文 Eq 1:
        D_interp = sin((1-α)θ)/sin(θ) * D_700 + sin(αθ)/sin(θ) * D_750
        """
        # 归一化输入向量到单位球面
        v0_norm = v0 / (torch.norm(v0, dim=-1, keepdim=True) + 1e-8)
        v1_norm = v1 / (torch.norm(v1, dim=-1, keepdim=True) + 1e-8)
        
        # 计算两个向量之间的夹角 θ
        cos_theta = torch.sum(v0_norm * v1_norm, dim=-1, keepdim=True)
        # 限制 cos_theta 在 [-1, 1] 范围内避免数值不稳定
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-8, 1.0 - 1e-8)
        theta = torch.acos(cos_theta)
        
        # 处理特殊情况：当 theta 很小时，退化为线性插值
        sin_theta = torch.sin(theta)
        is_small_angle = sin_theta < 1e-6
        
        if is_small_angle.any():
            # 小角度情况：使用线性插值避免除零
            v_interp = (1 - alpha) * v0_norm + alpha * v1_norm
        else:
            # Slerp 公式
            coeff0 = torch.sin((1 - alpha) * theta) / sin_theta
            coeff1 = torch.sin(alpha * theta) / sin_theta
            
            v_interp = coeff0 * v0_norm + coeff1 * v1_norm
        
        return v_interp
    
    def interpolate_with_temperature_gradient(self,
                                              D_start: torch.Tensor,
                                              D_end: torch.Tensor,
                                              T_start: float,
                                              T_end: float,
                                              num_interpolations: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        基于温度梯度的伪时间插值
        
        Args:
            D_start: 起始温度的潜变量 D_Tstart (如 D_700) [1, latent_dim]
            D_end: 结束温度的潜变量 D_Tend (如 D_750) [1, latent_dim]
            T_start: 起始温度 (如 700°C)
            T_end: 结束温度 (如 750°C)
            num_interpolations: 插值样本数量
            
        Returns:
            D_interpolated: 插值生成的潜变量 [num_interpolations, latent_dim]
            temperatures: 对应的温度值 [num_interpolations]
            
        物理意义：
        - 变量 α 与温度梯度直接挂钩
        - 确保生成的中间态具有热力学意义
        """
        # 生成温度序列
        temperatures = torch.linspace(T_start, T_end, num_interpolations)
        
        # 计算每个温度对应的 α 值
        # α = (T - T_start) / (T_end - T_start)
        alphas = (temperatures - T_start) / (T_end - T_start + 1e-8)
        
        # 执行 Slerp 插值
        D_interpolated = []
        for i in range(num_interpolations):
            alpha = alphas[i].item()
            D_interp = self.slerp(D_start, D_end, alpha)
            D_interpolated.append(D_interp.squeeze(0))
        
        D_interpolated = torch.stack(D_interpolated, dim=0)
        
        return D_interpolated, temperatures
    
    def expand_dataset(self,
                       data_dict: dict,
                       target_size: int = 1500,
                       original_size: int = 12) -> dict:
        """
        扩展小数据集 (解决"小数据困境")
        
        Args:
            data_dict: 原始数据字典
                      {
                        'latent_vectors': torch.Tensor [N, latent_dim],
                        'temperatures': torch.Tensor [N],
                        'concentrations': torch.Tensor [N]
                      }
            target_size: 目标数据集大小 (如 1500)
            original_size: 原始数据集大小 (如 12)
            
        Returns:
            expanded_data: 扩展后的数据字典
        """
        latent_vectors = data_dict['latent_vectors']
        temperatures = data_dict['temperatures']
        concentrations = data_dict['concentrations']
        
        N = len(latent_vectors)
        
        # 对每对相邻样本进行插值
        expanded_latents = []
        expanded_temps = []
        expanded_concs = []
        
        # 计算需要的插值数量
        interpolations_per_pair = target_size // (N - 1)
        
        for i in range(N - 1):
            # 获取相邻样本
            D_i = latent_vectors[i:i+1]  # [1, latent_dim]
            D_j = latent_vectors[i+1:i+2]
            
            T_i = temperatures[i].item()
            T_j = temperatures[i+1].item()
            
            C_i = concentrations[i].item()
            C_j = concentrations[i+1].item()
            
            # 在温度和浓度之间进行插值
            D_interps, temps = self.interpolate_with_temperature_gradient(
                D_i, D_j, T_i, T_j, interpolations_per_pair
            )
            
            # 线性插值浓度
            concs = torch.linspace(C_i, C_j, interpolations_per_pair)
            
            expanded_latents.append(D_interps)
            expanded_temps.append(temps)
            expanded_concs.append(concs)
        
        # 合并所有扩展数据
        expanded_latents = torch.cat(expanded_latents, dim=0)
        expanded_temps = torch.cat(expanded_temps, dim=0)
        expanded_concs = torch.cat(expanded_concs, dim=0)
        
        expanded_data = {
            'latent_vectors': expanded_latents,
            'temperatures': expanded_temps,
            'concentrations': expanded_concs
        }
        
        print(f"数据集扩展完成：{original_size} -> {len(expanded_latents)} 样本")
        
        return expanded_data
    
    def multi_condition_interpolate(self,
                                     conditions_list: List[Tuple[torch.Tensor, float, float]],
                                     num_samples: int = 50) -> torch.Tensor:
        """
        多条件连续插值
        
        Args:
            conditions_list: 条件列表 [(D_1, T_1, C_1), (D_2, T_2, C_2), ...]
            num_samples: 每对条件间的插值样本数
            
        Returns:
            all_interpolations: 所有插值结果
        """
        all_interpolations = []
        
        for i in range(len(conditions_list) - 1):
            D_i, T_i, C_i = conditions_list[i]
            D_j, T_j, C_j = conditions_list[i+1]
            
            # 执行插值
            D_interps, temps = self.interpolate_with_temperature_gradient(
                D_i.unsqueeze(0), D_j.unsqueeze(0), T_i, T_j, num_samples
            )
            
            all_interpolations.append(D_interps)
        
        return torch.cat(all_interpolations, dim=0)
    
    def compute_interpolation_error(self,
                                    D_actual: torch.Tensor,
                                    D_predicted: torch.Tensor) -> float:
        """
        计算插值误差
        
        Args:
            D_actual: 实际观测到的潜变量
            D_predicted: 插值预测的潜变量
            
        Returns:
            error: MSE 误差
        """
        mse = torch.nn.functional.mse_loss(D_actual, D_predicted)
        return mse.item()


class PseudoTemporalGenerator:
    """
    伪时间生成器
    基于 Slerp 的完整数据增强管道
    """
    
    def __init__(self, latent_dim: int = 256):
        """
        Args:
            latent_dim: 潜空间维度
        """
        self.latent_dim = latent_dim
        self.interpolator = SlerpInterpolator(latent_dim)
    
    def generate_from_sparse_data(self,
                                   sparse_latents: torch.Tensor,
                                   sparse_temps: torch.Tensor,
                                   sparse_concs: torch.Tensor,
                                   target_density: int = 1500) -> dict:
        """
        从稀疏数据生成密集采样
        
        Args:
            sparse_latents: 稀疏潜变量 [N, latent_dim]
            sparse_temps: 稀疏温度 [N]
            sparse_concs: 稀疏浓度 [N]
            target_density: 目标样本密度
            
        Returns:
            dense_data: 密集采样的数据字典
        """
        # 准备数据
        data_dict = {
            'latent_vectors': sparse_latents,
            'temperatures': sparse_temps,
            'concentrations': sparse_concs
        }
        
        # 扩展数据集
        dense_data = self.interpolator.expand_dataset(
            data_dict,
            target_size=target_density,
            original_size=len(sparse_latents)
        )
        
        return dense_data
    
    def validate_physical_consistency(self,
                                       D_interp: torch.Tensor,
                                       D_700: torch.Tensor,
                                       D_750: torch.Tensor,
                                       alpha: float) -> bool:
        """
        验证插值的物理一致性
        
        Args:
            D_interp: 插值结果
            D_700: 700°C 的潜变量
            D_750: 750°C 的潜变量
            alpha: 插值系数
            
        Returns:
            is_consistent: 是否满足物理一致性
        """
        # 检查范数是否在合理范围内
        norm_interp = torch.norm(D_interp, dim=-1)
        norm_700 = torch.norm(D_700, dim=-1)
        norm_750 = torch.norm(D_750, dim=-1)
        
        # 插值结果的范数应该介于两者之间
        expected_norm = (1 - alpha) * norm_700 + alpha * norm_750
        relative_error = torch.abs(norm_interp - expected_norm) / (expected_norm + 1e-8)
        
        is_consistent = (relative_error < 0.1).all().item()
        
        return is_consistent
