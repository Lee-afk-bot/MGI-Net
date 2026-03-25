"""
高斯过程代理模型 (Gaussian Process Surrogate Model)
对应论文 Fig 4A

使用 Matérn 5/2 核函数的高斯过程回归
用于建立工艺参数 (T, C) 到性能指标 (AR, ρ) 的映射
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


class Matern52Kernel:
    """
    Matérn 5/2 核函数
    
    相比 RBF 核，Matérn 5/2 更适合物理过程的建模
    具有更好的平滑性和局部适应性
    """
    
    def __init__(self, length_scale: float = 1.0, sigma_f: float = 1.0):
        """
        Args:
            length_scale: 长度尺度参数 l
            sigma_f: 信号方差 σ_f²
        """
        self.length_scale = length_scale
        self.sigma_f = sigma_f
    
    def __call__(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        计算核矩阵 K(X1, X2)
        
        Args:
            X1: 输入数据 1 [N1, D]
            X2: 输入数据 2 [N2, D]
            
        Returns:
            K: 核矩阵 [N1, N2]
        """
        # 计算归一化距离
        sq_dist = cdist(X1 / self.length_scale, X2 / self.length_scale, 'sqeuclidean')
        
        # Matérn 5/2 核公式
        # k(r) = σ_f² * (1 + √5r + 5r²/3) * exp(-√5r)
        sqrt5 = np.sqrt(5.0)
        K = self.sigma_f ** 2 * (1.0 + sqrt5 * np.sqrt(sq_dist) + 
                                  5.0 * sq_dist / 3.0) * np.exp(-sqrt5 * np.sqrt(sq_dist))
        
        return K
    
    def get_params(self) -> Dict:
        """获取核函数参数"""
        return {
            'length_scale': self.length_scale,
            'sigma_f': self.sigma_f
        }
    
    def set_params(self, params: Dict):
        """设置核函数参数"""
        if 'length_scale' in params:
            self.length_scale = params['length_scale']
        if 'sigma_f' in params:
            self.sigma_f = params['sigma_f']


class GPSurrogate:
    """
    高斯过程代理模型
    
    基于 Matérn 5/2 核的高斯过程回归
    用于预测工艺参数对应的性能指标
    
    对应论文 Fig 4A
    """
    
    def __init__(self, 
                 kernel: Optional[Matern52Kernel] = None,
                 sigma_n: float = 1e-6,
                 optimize_hyperparams: bool = True):
        """
        Args:
            kernel: 核函数 (默认使用 Matérn 5/2)
            sigma_n: 噪声方差 σ_n²
            optimize_hyperparams: 是否优化超参数
        """
        self.kernel = kernel or Matern52Kernel()
        self.sigma_n = sigma_n
        self.optimize_hyperparams = optimize_hyperparams
        
        # 训练数据
        self.X_train = None
        self.y_train = None
        
        # 训练后的参数
        self.alpha = None  # K^{-1} y
        self.L = None  # Cholesky 分解 K = LL^T
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GPSurrogate':
        """
        拟合高斯过程模型
        
        Args:
            X: 训练输入 [N, D]
            y: 训练输出 [N]
            
        Returns:
            self
        """
        self.X_train = X.copy()
        self.y_train = y.copy()
        
        # 优化超参数
        if self.optimize_hyperparams:
            self._optimize_hyperparameters()
        
        # 计算核矩阵和 Cholesky 分解
        K = self.kernel(X, X)
        K += self.sigma_n ** 2 * np.eye(len(X))
        
        # Cholesky 分解用于高效求解
        try:
            self.L = np.linalg.cholesky(K)
            self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y))
        except np.linalg.LinAlgError:
            # 如果不是正定矩阵，添加小的正则化项
            K += 1e-6 * np.eye(len(X))
            self.L = np.linalg.cholesky(K)
            self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y))
        
        return self
    
    def predict(self, X_test: np.ndarray, 
                return_std: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        预测均值和标准差
        
        Args:
            X_test: 测试输入 [N_test, D]
            return_std: 是否返回标准差
            
        Returns:
            mu: 预测均值 [N_test]
            sigma: 预测标准差 [N_test] (如果 return_std=True)
        """
        if self.X_train is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        # 计算测试点与训练点的核矩阵
        K_s = self.kernel(self.X_train, X_test)
        
        # 预测均值 μ* = K_s^T α
        mu = K_s.T @ self.alpha
        
        if return_std:
            # 预测方差 σ*² = K_ss - K_s^T K^{-1} K_s
            K_ss = self.kernel(X_test, X_test)
            
            # 使用 Cholesky 分解加速求解
            v = np.linalg.solve(self.L, K_s)
            sigma_sq = np.diag(K_ss) - np.sum(v ** 2, axis=0)
            
            # 确保非负
            sigma_sq = np.maximum(sigma_sq, 1e-10)
            sigma = np.sqrt(sigma_sq)
            
            return mu, sigma
        else:
            return mu
    
    def _optimize_hyperparameters(self):
        """优化核函数超参数"""
        
        def negative_log_likelihood(params):
            """负对数边缘似然"""
            # 更新核参数
            self.kernel.set_params({
                'length_scale': params[0],
                'sigma_f': params[1]
            })
            
            # 计算核矩阵
            K = self.kernel(self.X_train, self.X_train)
            K += self.sigma_n ** 2 * np.eye(len(self.X_train))
            
            try:
                # Cholesky 分解
                L = np.linalg.cholesky(K)
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.y_train))
                
                # 对数边缘似然
                log_likelihood = (
                    -0.5 * self.y_train.T @ alpha -
                    np.sum(np.log(np.diag(L))) -
                    0.5 * len(self.y_train) * np.log(2 * np.pi)
                )
                
                return -log_likelihood  # 最小化负对数似然
            
            except np.linalg.LinAlgError:
                return 1e10  # 返回大的值避免无效参数
        
        # 初始参数
        initial_params = [self.kernel.length_scale, self.kernel.sigma_f]
        
        # 参数边界
        bounds = [(1e-3, 1e3), (1e-3, 1e3)]
        
        # 优化
        result = minimize(
            negative_log_likelihood,
            initial_params,
            method='L-BFGS-B',
            bounds=bounds
        )
        
        # 更新核参数
        if result.success:
            self.kernel.set_params({
                'length_scale': result.x[0],
                'sigma_f': result.x[1]
            })
            print(f"超参数优化完成：length_scale={result.x[0]:.4f}, sigma_f={result.x[1]:.4f}")
    
    def sample_prior(self, 
                     X: np.ndarray, 
                     n_samples: int = 5) -> np.ndarray:
        """
        从先验分布采样
        
        Args:
            X: 输入点 [N, D]
            n_samples: 采样数量
            
        Returns:
            samples: 先验样本 [N, n_samples]
        """
        K = self.kernel(X, X)
        L = np.linalg.cholesky(K)
        
        samples = L @ np.random.randn(len(X), n_samples)
        
        return samples
    
    def sample_posterior(self, 
                         X: np.ndarray, 
                         n_samples: int = 5) -> np.ndarray:
        """
        从后验分布采样
        
        Args:
            X: 输入点 [N, D]
            n_samples: 采样数量
            
        Returns:
            samples: 后验样本 [N, n_samples]
        """
        mu, sigma = self.predict(X, return_std=True)
        
        samples = mu[:, None] + sigma[:, None] * np.random.randn(len(X), n_samples)
        
        return samples
    
    def get_uncertainty(self, X: np.ndarray) -> np.ndarray:
        """
        获取预测不确定性
        
        Args:
            X: 输入点
            
        Returns:
            uncertainty: 不确定性（标准差）
        """
        _, sigma = self.predict(X, return_std=True)
        return sigma
    
    def update(self, X_new: np.ndarray, y_new: np.ndarray):
        """
        在线更新模型（增量学习）
        
        Args:
            X_new: 新数据输入
            y_new: 新数据输出
        """
        if self.X_train is None:
            self.fit(X_new, y_new)
        else:
            # 合并新旧数据
            X_combined = np.vstack([self.X_train, X_new])
            y_combined = np.concatenate([self.y_train, y_new])
            
            # 重新拟合
            self.fit(X_combined, y_combined)


def create_gp_surrogate(kernel_type: str = 'matern52',
                        sigma_n: float = 1e-6) -> GPSurrogate:
    """
    工厂函数：创建 GP 代理模型
    
    Args:
        kernel_type: 核函数类型
        sigma_n: 噪声方差
        
    Returns:
        gp: GP 代理模型
    """
    if kernel_type == 'matern52':
        kernel = Matern52Kernel(length_scale=1.0, sigma_f=1.0)
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")
    
    return GPSurrogate(kernel=kernel, sigma_n=sigma_n)
