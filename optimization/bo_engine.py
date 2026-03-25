"""
贝叶斯优化引擎 (Bayesian Optimization Engine)
对应论文 Eq 3, Fig 4B

实现 Expected Improvement (EI) 采集函数
用于从性能目标到工艺参数的逆向映射

公式 (3):
EI(x) = (μ(x) - f(x⁺)) Φ(Z) + σ(x) φ(Z)

其中 Z = (μ(x) - f(x⁺)) / σ(x)
Φ 和 φ 分别是标准正态分布的 CDF 和 PDF
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize, differential_evolution
from typing import Tuple, Optional, List, Dict, Callable
from .gp_surrogate import GPSurrogate


class ExpectedImprovement:
    """
    Expected Improvement (EI) 采集函数
    
    平衡探索 (exploration) 和利用 (exploitation)
    
    对应论文 Eq 3
    """
    
    def __init__(self, gp_model: GPSurrogate, y_best: float, xi: float = 0.01):
        """
        Args:
            gp_model: 高斯过程代理模型
            y_best: 当前最佳观测值 f(x⁺)
            xi: 探索参数 (默认 0.01)
        """
        self.gp = gp_model
        self.y_best = y_best
        self.xi = xi
    
    def compute(self, X: np.ndarray) -> np.ndarray:
        """
        计算 Expected Improvement
        
        Args:
            X: 输入点 [N, D]
            
        Returns:
            EI: 期望提升值 [N]
            
        公式 (3):
        EI(x) = (μ(x) - f(x⁺) - ξ) Φ(Z) + σ(x) φ(Z)
        其中 Z = (μ(x) - f(x⁺) - ξ) / σ(x)
        """
        # 预测均值和标准差
        mu, sigma = self.gp.predict(X, return_std=True)
        
        # 计算 Z
        with np.errstate(divide='ignore'):
            Z = (mu - self.y_best - self.xi) / sigma
        
        # 计算 EI
        EI = (mu - self.y_best - self.xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
        
        # 处理标准差为 0 的情况
        EI[sigma == 0] = 0.0
        
        return np.maximum(EI, 0.0)  # EI 应该非负
    
    def compute_with_gradients(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算 EI 及其梯度（用于优化）
        
        Args:
            X: 输入点
            
        Returns:
            EI: 期望提升值
            grad_EI: EI 的梯度
        """
        ei = self.compute(X)
        
        # 数值梯度近似
        eps = 1e-5
        grad = np.zeros_like(X)
        
        for i in range(len(X)):
            for j in range(X.shape[1]):
                X_plus = X[i].copy()
                X_plus[j] += eps
                
                ei_plus = self.compute(X_plus.reshape(1, -1))[0]
                grad[i, j] = (ei_plus - ei[i]) / eps
        
        return ei, grad


class BayesianOptimizer:
    """
    贝叶斯优化器
    
    使用高斯过程代理模型和 EI 采集函数
    实现从性能目标到工艺参数 (T, C) 的逆向映射
    
    搜索范围：700-1000°C 和 0-10 wt%
    
    对应论文 Fig 4B
    """
    
    def __init__(self,
                 gp_model: GPSurrogate,
                 T_bounds: Tuple[float, float] = (700.0, 1000.0),
                 C_bounds: Tuple[float, float] = (0.0, 10.0),
                 xi: float = 0.01,
                 n_restarts: int = 5):
        """
        Args:
            gp_model: GP 代理模型
            T_bounds: 温度搜索范围 (默认 700-1000°C)
            C_bounds: 浓度搜索范围 (默认 0-10 wt%)
            xi: EI 的探索参数
            n_restarts: 优化重启次数
        """
        self.gp = gp_model
        self.T_bounds = T_bounds
        self.C_bounds = C_bounds
        self.xi = xi
        self.n_restarts = n_restarts
        
        # 历史数据
        self.X_history = []
        self.y_history = []
        
        # 当前最佳
        self.y_best = -np.inf
        self.x_best = None
        
        # 维度
        self.dim = 2  # (T, C)
    
    def suggest_next_point(self, 
                           method: str = 'global') -> Tuple[np.ndarray, float]:
        """
        建议下一个采样点
        
        Args:
            method: 优化方法 ('global' 或 'local')
            
        Returns:
            x_next: 下一个建议点 [T, C]
            ei_value: 对应的 EI 值
        """
        if len(self.X_history) == 0:
            # 如果没有历史数据，随机采样
            return self._random_sample(), 0.0
        
        # 创建 EI 采集函数
        ei_func = ExpectedImprovement(self.gp, self.y_best, self.xi)
        
        # 定义负 EI 函数（用于最小化）
        def neg_ei(x):
            x_array = np.array(x).reshape(1, -1)
            return -ei_func.compute(x_array)[0]
        
        # 全局优化
        if method == 'global':
            result = differential_evolution(
                neg_ei,
                bounds=[self.T_bounds, self.C_bounds],
                seed=42,
                maxiter=100,
                tol=1e-6
            )
            x_next = result.x
            ei_value = -result.fun
        else:
            # 局部优化（多起点）
            best_x = None
            best_ei = -np.inf
            
            for _ in range(self.n_restarts):
                x0 = self._random_sample()
                
                result = minimize(
                    neg_ei,
                    x0,
                    method='L-BFGS-B',
                    bounds=[self.T_bounds, self.C_bounds]
                )
                
                if -result.fun > best_ei:
                    best_ei = -result.fun
                    best_x = result.x
            
            x_next = best_x
            ei_value = best_ei
        
        return x_next, ei_value
    
    def _random_sample(self) -> np.ndarray:
        """随机采样一个点"""
        T = np.random.uniform(*self.T_bounds)
        C = np.random.uniform(*self.C_bounds)
        return np.array([T, C])
    
    def update(self, X_new: np.ndarray, y_new: float):
        """
        更新优化器状态
        
        Args:
            X_new: 新观测点 [T, C]
            y_new: 新观测的性能值
        """
        # 添加到历史
        self.X_history.append(X_new)
        self.y_history.append(y_new)
        
        # 更新最佳值
        if y_new > self.y_best:
            self.y_best = y_new
            self.x_best = X_new.copy()
        
        # 更新 GP 模型
        X_all = np.array(self.X_history)
        y_all = np.array(self.y_history)
        
        self.gp.update(X_new.reshape(1, -1), np.array([y_new]))
    
    def optimize(self,
                 objective: Callable[[float, float], float],
                 n_iterations: int = 20,
                 init_points: int = 3,
                 verbose: bool = True) -> Tuple[np.ndarray, float, List]:
        """
        执行完整的贝叶斯优化流程
        
        Args:
            objective: 目标函数 f(T, C) -> y
                      例如：objective(T, C) = AR 或 -ρ
            n_iterations: 优化迭代次数
            init_points: 初始随机采样点数
            verbose: 是否打印信息
            
        Returns:
            x_best: 最佳工艺参数 [T, C]
            y_best: 最佳性能值
            history: 优化历史记录
        """
        history = {
            'X': [],
            'y': [],
            'x_suggested': [],
            'ei_values': []
        }
        
        if verbose:
            print(f"开始贝叶斯优化，共 {n_iterations} 次迭代")
            print(f"搜索范围：T ∈ [{self.T_bounds[0]}, {self.T_bounds[1]}]°C, "
                  f"C ∈ [{self.C_bounds[0]}, {self.C_bounds[1]}] wt%")
        
        # 初始采样
        for i in range(init_points):
            x_init = self._random_sample()
            y_init = objective(x_init[0], x_init[1])
            
            self.update(x_init, y_init)
            history['X'].append(x_init)
            history['y'].append(y_init)
            
            if verbose:
                print(f"初始点 {i+1}: T={x_init[0]:.2f}, C={x_init[1]:.2f}, "
                      f"y={y_init:.4f}")
        
        # 贝叶斯优化循环
        for iteration in range(n_iterations):
            # 建议下一个点
            x_next, ei_val = self.suggest_next_point()
            
            # 评估目标函数
            y_next = objective(x_next[0], x_next[1])
            
            # 更新优化器
            self.update(x_next, y_next)
            
            # 记录历史
            history['X'].append(x_next)
            history['y'].append(y_next)
            history['x_suggested'].append(x_next)
            history['ei_values'].append(ei_val)
            
            if verbose:
                print(f"Iteration {iteration+1}/{n_iterations}: "
                      f"T={x_next[0]:.2f}, C={x_next[1]:.2f}, "
                      f"y={y_next:.4f}, EI={ei_val:.4f}")
        
        if verbose:
            print(f"\n优化完成！")
            print(f"最佳参数：T={self.x_best[0]:.2f}°C, C={self.x_best[1]:.2f} wt%")
            print(f"最佳性能：y={self.y_best:.4f}")
        
        return self.x_best, self.y_best, history
    
    def inverse_design(self,
                       target_property: float,
                       property_type: str = 'AR',
                       tolerance: float = 0.1) -> Tuple[np.ndarray, float]:
        """
        逆向设计：给定目标性能，寻找最优工艺参数
        
        Args:
            target_property: 目标性能值
            property_type: 性能类型 ('AR' 或 'rho')
            tolerance: 容差
            
        Returns:
            x_optimal: 最优工艺参数
            predicted_value: 预测的性能值
        """
        # 定义优化目标：最小化与目标值的差距
        def objective(T, C):
            x = np.array([[T, C]])
            pred, _ = self.gp.predict(x, return_std=True)
            return -(pred[0] - target_property) ** 2
        
        # 使用差分进化算法全局优化
        bounds = [self.T_bounds, self.C_bounds]
        
        result = differential_evolution(
            lambda x: -objective(x[0], x[1]),
            bounds=bounds,
            seed=42,
            maxiter=200,
            tol=1e-8
        )
        
        x_optimal = result.x
        predicted_value = -result.fun
        
        return x_optimal, predicted_value
    
    def plot_acquisition_function(self, 
                                  resolution: int = 100,
                                  show: bool = False):
        """
        绘制采集函数热图（需要 matplotlib）
        
        Args:
            resolution: 分辨率
            show: 是否显示图像
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib 未安装，跳过绘图")
            return
        
        # 生成网格
        T_grid = np.linspace(*self.T_bounds, resolution)
        C_grid = np.linspace(*self.C_bounds, resolution)
        T_mesh, C_mesh = np.meshgrid(T_grid, C_grid)
        
        # 计算每个点的 EI 值
        X_grid = np.column_stack([T_mesh.ravel(), C_mesh.ravel()])
        ei_func = ExpectedImprovement(self.gp, self.y_best, self.xi)
        EI_grid = ei_func.compute(X_grid).reshape(resolution, resolution)
        
        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8))
        contour = ax.contourf(T_mesh, C_mesh, EI_grid, levels=50, cmap='viridis')
        plt.colorbar(contour, ax=ax, label='Expected Improvement')
        
        # 标记历史采样点
        if len(self.X_history) > 0:
            X_hist = np.array(self.X_history)
            ax.scatter(X_hist[:, 0], X_hist[:, 1], c='red', s=50, 
                      marker='x', label='History points')
        
        # 标记当前最佳点
        if self.x_best is not None:
            ax.scatter(self.x_best[0], self.x_best[1], c='gold', s=200,
                      marker='*', label='Current best')
        
        ax.set_xlabel('Temperature (°C)')
        ax.set_ylabel('Concentration (wt%)')
        ax.set_title('Expected Improvement Acquisition Function')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if show:
            plt.show()
        
        return fig, ax


def create_bayesian_optimizer(gp_model: GPSurrogate,
                               T_range: Tuple[float, float] = (700.0, 1000.0),
                               C_range: Tuple[float, float] = (0.0, 10.0)) -> BayesianOptimizer:
    """
    工厂函数：创建贝叶斯优化器
    
    Args:
        gp_model: GP 代理模型
        T_range: 温度范围
        C_range: 浓度范围
        
    Returns:
        optimizer: 贝叶斯优化器
    """
    return BayesianOptimizer(
        gp_model=gp_model,
        T_bounds=T_range,
        C_bounds=C_range
    )
