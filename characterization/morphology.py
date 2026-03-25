"""
形态学表征模块 (Morphological Characterization)
对应论文 Eq 2, Fig 3B-D

计算关键指标:
- 长径比 AR = L / W
- 缺陷密度 ρ (复合指标)

公式 (2):
ρ = ω₁ * (P / P_hull - 1) + ω₂ * (σ_I² / μ_I)

其中:
- P: 实际周长
- P_hull: 凸包周长
- σ_I²: 灰度方差
- μ_I: 灰度均值
"""

import torch
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional


class MorphologyAnalyzer:
    """
    形态学分析器
    
    从分割掩码中提取晶体的几何和纹理特征
    """
    
    def __init__(self, 
                 pixel_to_um: float = 0.1,
                 min_length_um: float = 2.0):
        """
        Args:
            pixel_to_um: 像素到微米的转换系数
            min_length_um: 最小长度阈值 (μm) - 自动过滤小于此值的样本
        """
        self.pixel_to_um = pixel_to_um
        self.min_length_um = min_length_um
        self.min_length_pixels = int(min_length_um / pixel_to_um)
        
        # 缺陷密度权重 (默认值，可根据实验调整)
        self.omega_1 = 0.5  # 形状不规则性权重
        self.omega_2 = 0.5  # 灰度不均匀性权重
    
    def analyze_mask(self, 
                     mask: np.ndarray,
                     original_image: Optional[np.ndarray] = None) -> Dict:
        """
        分析单个掩码的形态学特征
        
        Args:
            mask: 二值掩码 [H, W]
            original_image: 原始灰度图像 (用于计算缺陷密度)
            
        Returns:
            features: 特征字典
                    {
                        'AR': 长径比,
                        'L': 长度 (μm),
                        'W': 宽度 (μm),
                        'area': 面积 (μm²),
                        'perimeter': 周长 (μm),
                        'rho': 缺陷密度,
                        'convexity': 凸度
                    }
        """
        # 确保掩码是二值的
        if len(mask.shape) > 2:
            mask = mask.squeeze()
        
        # 检查掩码是否有效
        if mask.sum() == 0:
            return None
        
        # 提取轮廓
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return None
        
        # 获取最大轮廓
        contour = max(contours, key=cv2.contourArea)
        
        # 计算基本几何特征
        area_pixels = cv2.contourArea(contour)
        perimeter_pixels = cv2.arcLength(contour, closed=True)
        
        # 转换到物理单位
        area_um2 = area_pixels * (self.pixel_to_um ** 2)
        perimeter_um = perimeter_pixels * self.pixel_to_um
        
        # 计算长径比 AR = L / W (使用最小外接矩形)
        rect = cv2.minAreaRect(contour)
        (center_x, center_y), (width, height), angle = rect
        
        # 确保 L >= W
        L_pixels = max(width, height)
        W_pixels = min(width, height)
        
        L_um = L_pixels * self.pixel_to_um
        W_um = W_pixels * self.pixel_to_um
        
        # 长径比
        AR = L_um / (W_um + 1e-8)
        
        # 检查是否满足最小长度要求 (自动过滤 < 2 μm 的样本)
        if L_um < self.min_length_um:
            return None
        
        # 计算凸包和凸度
        hull = cv2.convexHull(contour)
        hull_perimeter_pixels = cv2.arcLength(hull, closed=True)
        hull_perimeter_um = hull_perimeter_pixels * self.pixel_to_um
        
        # 凸度 = 凸包面积 / 实际面积
        hull_area_pixels = cv2.contourArea(hull)
        convexity = area_pixels / (hull_area_pixels + 1e-8)
        
        # 计算缺陷密度 ρ
        if original_image is not None:
            # 提取 ROI 区域的灰度统计
            roi_mask = mask > 0
            roi_pixels = original_image[roi_mask]
            
            if len(roi_pixels) > 0:
                mu_I = np.mean(roi_pixels)  # 灰度均值
                sigma_I_sq = np.var(roi_pixels)  # 灰度方差
                
                # 公式 (2): ρ = ω₁ * (P / P_hull - 1) + ω₂ * (σ_I² / μ_I)
                shape_irregularity = (perimeter_um / hull_perimeter_um) - 1
                intensity_inhomogeneity = sigma_I_sq / (mu_I + 1e-8)
                
                rho = (self.omega_1 * shape_irregularity + 
                       self.omega_2 * intensity_inhomogeneity)
            else:
                rho = 0.0
        else:
            # 如果没有原始图像，只使用形状项
            shape_irregularity = (perimeter_um / hull_perimeter_um) - 1
            rho = self.omega_1 * shape_irregularity
        
        features = {
            'AR': AR,
            'L': L_um,
            'W': W_um,
            'area': area_um2,
            'perimeter': perimeter_um,
            'rho': rho,
            'convexity': convexity,
            'angle': angle
        }
        
        return features
    
    def batch_analyze(self,
                      masks: List[np.ndarray],
                      images: Optional[List[np.ndarray]] = None) -> List[Dict]:
        """
        批量分析多个掩码
        
        Args:
            masks: 掩码列表
            images: 对应的原始图像列表
            
        Returns:
            all_features: 所有特征列表
        """
        all_features = []
        
        for i, mask in enumerate(masks):
            image = images[i] if images is not None else None
            features = self.analyze_mask(mask, image)
            
            if features is not None:
                all_features.append(features)
        
        return all_features
    
    def compute_statistics(self, features_list: List[Dict]) -> Dict:
        """
        计算群体统计信息
        
        Args:
            features_list: 特征列表
            
        Returns:
            stats: 统计信息字典
        """
        if len(features_list) == 0:
            return {}
        
        # 提取各个指标
        ARs = [f['AR'] for f in features_list]
        Ls = [f['L'] for f in features_list]
        Ws = [f['W'] for f in features_list]
        areas = [f['area'] for f in features_list]
        rhos = [f['rho'] for f in features_list]
        convexities = [f['convexity'] for f in features_list]
        
        stats = {
            'AR_mean': np.mean(ARs),
            'AR_std': np.std(ARs),
            'L_mean': np.mean(Ls),
            'L_std': np.std(Ls),
            'area_mean': np.mean(areas),
            'area_std': np.std(areas),
            'rho_mean': np.mean(rhos),
            'rho_std': np.std(rhos),
            'convexity_mean': np.mean(convexities),
            'convexity_std': np.std(convexities),
            'count': len(features_list)
        }
        
        return stats
    
    def filter_by_AR(self,
                     features_list: List[Dict],
                     AR_min: float = 1.0,
                     AR_max: float = 10.0) -> List[Dict]:
        """
        根据长径比过滤
        
        Args:
            features_list: 特征列表
            AR_min: 最小 AR
            AR_max: 最大 AR
            
        Returns:
            filtered: 过滤后的特征列表
        """
        filtered = [f for f in features_list if AR_min <= f['AR'] <= AR_max]
        return filtered
    
    def filter_by_rho(self,
                      features_list: List[Dict],
                      rho_max: float = 0.5) -> List[Dict]:
        """
        根据缺陷密度过滤（去除高缺陷样本）
        
        Args:
            features_list: 特征列表
            rho_max: 最大缺陷密度
            
        Returns:
            filtered: 过滤后的特征列表
        """
        filtered = [f for f in features_list if f['rho'] <= rho_max]
        return filtered


class DefectDensityCalculator:
    """
    缺陷密度计算器
    
    专门用于计算复合缺陷密度指标 ρ
    """
    
    def __init__(self, omega_1: float = 0.5, omega_2: float = 0.5):
        """
        Args:
            omega_1: 形状不规则性权重
            omega_2: 灰度不均匀性权重
        """
        self.omega_1 = omega_1
        self.omega_2 = omega_2
    
    def calculate(self,
                  mask: np.ndarray,
                  original_image: np.ndarray) -> Tuple[float, Dict]:
        """
        计算缺陷密度 ρ
        
        Args:
            mask: 二值掩码
            original_image: 原始灰度图像
            
        Returns:
            rho: 缺陷密度
            components: 各分量字典
        """
        # 提取轮廓
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return 0.0, {}
        
        contour = max(contours, key=cv2.contourArea)
        
        # 计算周长
        P = cv2.arcLength(contour, closed=True)
        
        # 计算凸包周长
        hull = cv2.convexHull(contour)
        P_hull = cv2.arcLength(hull, closed=True)
        
        # 形状不规则性
        shape_term = (P / (P_hull + 1e-8)) - 1
        
        # 提取 ROI 的灰度统计
        roi_mask = mask > 0
        roi_pixels = original_image[roi_mask]
        
        if len(roi_pixels) > 0:
            mu_I = np.mean(roi_pixels)
            sigma_I_sq = np.var(roi_pixels)
            
            # 灰度不均匀性
            intensity_term = sigma_I_sq / (mu_I + 1e-8)
        else:
            intensity_term = 0.0
        
        # 公式 (2): ρ = ω₁ * (P / P_hull - 1) + ω₂ * (σ_I² / μ_I)
        rho = self.omega_1 * shape_term + self.omega_2 * intensity_term
        
        components = {
            'shape_irregularity': shape_term,
            'intensity_inhomogeneity': intensity_term,
            'P': P,
            'P_hull': P_hull,
            'mu_I': mu_I if len(roi_pixels) > 0 else 0,
            'sigma_I_sq': sigma_I_sq if len(roi_pixels) > 0 else 0
        }
        
        return rho, components


def create_morphology_analyzer(pixel_scale: float = 0.1) -> MorphologyAnalyzer:
    """
    工厂函数：创建形态学分析器
    
    Args:
        pixel_scale: 像素尺度 (μm/pixel)
        
    Returns:
        analyzer: 形态学分析器
    """
    return MorphologyAnalyzer(pixel_to_um=pixel_scale)
