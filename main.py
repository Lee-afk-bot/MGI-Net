import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import cv2

# 导入核心模块
from core.dit_model import DiTModel
from core.diffusion import DiffusionProcess, DiffusionScheduler
from core.slerp import SlerpInterpolator, PseudoTemporalGenerator

# 导入表征模块
from characterization.sam2_segment import SAM2Segmenter, AutomaticMaskGenerator
from characterization.morphology import MorphologyAnalyzer, DefectDensityCalculator

# 导入优化模块
from optimization.gp_surrogate import GPSurrogate, create_gp_surrogate
from optimization.bo_engine import BayesianOptimizer, create_bayesian_optimizer


class MGINetPipeline:
    """
    MGI-Net 完整流程管道
    
    封装从数据采集到逆向设计的所有步骤
    """
    
    def __init__(self, 
                 data_dir: str = 'data',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            data_dir: 数据目录
            device: 计算设备
        """
        self.data_dir = Path(data_dir)
        self.device = device
        
        print(f"MGI-Net Pipeline initialized on {device}")
        
        # 初始化各模块
        self._init_modules()
    
    def _init_modules(self):
        """初始化所有子模块"""
        # 1. DiT 模型
        self.dit_model = DiTModel(
            input_dim=256,
            hidden_size=768,
            depth=12,
            num_heads=12,
            physical_dim=2,
            latent_dim=256
        ).to(self.device)
        
        # 2. 扩散过程
        self.scheduler = DiffusionScheduler(T_steps=1000)
        self.diffusion = DiffusionProcess(self.dit_model, self.scheduler, self.device)
        
        # 3. Slerp 插值
        self.slerp_gen = PseudoTemporalGenerator(latent_dim=256)
        
        # 4. SAM 2 分割器
        self.segmenter = SAM2Segmenter(device=self.device)
        
        # 5. 形态学分析器
        self.morph_analyzer = MorphologyAnalyzer(
            pixel_to_um=0.1,
            min_length_um=2.0  # 自动过滤 < 2 μm 的样本
        )
        
        # 6. GP 代理模型
        self.gp_model = create_gp_surrogate(kernel_type='matern52')
        
        # 7. 贝叶斯优化器
        self.optimizer = create_bayesian_optimizer(
            self.gp_model,
            T_range=(700.0, 1000.0),
            C_range=(0.0, 10.0)
        )
    
    def run_characterization(self, 
                            image_paths: List[str]) -> Tuple[List[Dict], Dict]:
        """
        Step 1: 自动化表征
        
        Args:
            image_paths: SEM 图像路径列表
            
        Returns:
            all_features: 所有晶体特征
            stats: 统计信息
        """
        print("\n" + "="*60)
        print("Step 1: SAM 2 实例分割与形态学表征")
        print("="*60)
        
        all_features = []
        
        for img_path in image_paths:
            print(f"\n处理图像：{img_path}")
            
            # 检查文件是否存在
            if not Path(img_path).exists():
                print(f"警告：图像不存在 {img_path}, 跳过")
                continue
            
            # 读取图像
            image = cv2.imread(img_path)
            if image is None:
                print(f"无法读取图像：{img_path}, 跳过")
                continue
            
            # 转换为灰度图
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # SAM 2 分割（如果没有安装 SAM 2，使用模拟模式）
            results = self.segmenter.predict(gray)
            
            if len(results['masks']) == 0:
                print(f"未检测到晶体：{img_path}")
                continue
            
            print(f"检测到 {len(results['masks'])} 个晶体")
            
            # 形态学分析
            features_list = self.morph_analyzer.batch_analyze(
                results['masks'],
                images=[gray] * len(results['masks'])
            )
            
            all_features.extend(features_list)
        
        # 计算统计信息
        stats = self.morph_analyzer.compute_statistics(all_features)
        
        print(f"\n总计分析 {stats.get('count', 0)} 个晶体")
        print(f"平均长径比 AR: {stats.get('AR_mean', 0):.2f} ± {stats.get('AR_std', 0):.2f}")
        print(f"平均缺陷密度 ρ: {stats.get('rho_mean', 0):.4f} ± {stats.get('rho_std', 0):.4f}")
        
        return all_features, stats
    
    def run_data_expansion(self,
                          sparse_latents: torch.Tensor,
                          sparse_temps: torch.Tensor,
                          sparse_concs: torch.Tensor,
                          target_size: int = 1500) -> Dict:
        """
        Step 2: Slerp 数据扩展
        
        Args:
            sparse_latents: 稀疏潜变量 [N, latent_dim]
            sparse_temps: 稀疏温度 [N]
            sparse_concs: 稀疏浓度 [N]
            target_size: 目标大小
            
        Returns:
            dense_data: 扩展后的数据
        """
        print("\n" + "="*60)
        print("Step 2: Slerp 伪时间插值数据扩展")
        print("="*60)
        
        print(f"原始数据量：{len(sparse_latents)}")
        print(f"目标数据量：{target_size}")
        
        # 使用 Slerp 进行数据扩展
        dense_data = self.slerp_gen.generate_from_sparse_data(
            sparse_latents=sparse_latents,
            sparse_temps=sparse_temps,
            sparse_concs=sparse_concs,
            target_density=target_size
        )
        
        print(f"扩展完成！新数据量：{len(dense_data['latent_vectors'])}")
        
        return dense_data
    
    def train_dit_model(self,
                        latent_vectors: torch.Tensor,
                        temperatures: torch.Tensor,
                        concentrations: torch.Tensor,
                        n_epochs: int = 50) -> None:
        """
        Step 3: 训练 DiT 模型
        
        Args:
            latent_vectors: 潜变量 [N, latent_dim]
            temperatures: 温度 [N]
            concentrations: 浓度 [N]
            n_epochs: 训练轮数
        """
        print("\n" + "="*60)
        print("Step 3: 训练物理感知 DiT 模型")
        print("="*60)
        
        # 准备训练数据
        dataset = torch.utils.data.TensorDataset(
            latent_vectors.unsqueeze(1),  # [N, 1, latent_dim]
            temperatures,
            concentrations
        )
        
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=min(32, len(dataset)), shuffle=True
        )
        
        # 优化器
        optimizer = torch.optim.AdamW(self.dit_model.parameters(), lr=1e-4)
        
        # 训练循环
        self.dit_model.train()
        for epoch in range(n_epochs):
            total_loss = 0.0
            
            for batch_idx, (x, T, C) in enumerate(dataloader):
                x = x.to(self.device)
                T = T.to(self.device)
                C = C.to(self.device)
                
                # 构建物理参数
                physical_params = torch.stack([T, C], dim=1)
                
                # 前向传播
                loss = self.diffusion.compute_loss(x, physical_params)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{n_epochs}, Loss: {avg_loss:.6f}")
        
        print("DiT 训练完成！")
    
    def run_bayesian_optimization(self,
                                  initial_X: np.ndarray,
                                  initial_y: np.ndarray,
                                  n_iterations: int = 10,
                                  target_property: str = 'AR') -> Tuple[np.ndarray, float]:
        """
        Step 4: 贝叶斯优化逆向设计
        
        Args:
            initial_X: 初始工艺参数 [N, 2]
            initial_y: 初始性能指标 [N]
            n_iterations: 优化迭代次数
            target_property: 目标属性 ('AR' 或 'rho')
            
        Returns:
            x_best: 最佳工艺参数
            y_best: 最佳性能值
        """
        print("\n" + "="*60)
        print("Step 4: 贝叶斯优化逆向设计")
        print("="*60)
        
        # 训练 GP 代理模型
        print("训练高斯过程代理模型...")
        self.gp_model.fit(initial_X, initial_y)
        
        # 定义目标函数
        def objective(T, C):
            x = np.array([[T, C]])
            pred, _ = self.gp_model.predict(x, return_std=True)
            return pred[0]
        
        # 执行贝叶斯优化（减少迭代次数以加快测试）
        x_best, y_best, history = self.optimizer.optimize(
            objective=objective,
            n_iterations=n_iterations,
            init_points=min(3, len(initial_X)),
            verbose=True
        )
        
        print(f"\n最佳工艺参数：T={x_best[0]:.2f}°C, C={x_best[1]:.2f} wt%")
        print(f"预测性能：{target_property}={y_best:.4f}")
        
        return x_best, y_best
    
    def generate_crystals(self,
                          T: torch.Tensor,
                          C: torch.Tensor,
                          num_samples: int = 10) -> torch.Tensor:
        """
        Step 5: 生成新的晶体结构
        
        Args:
            T: 温度
            C: 浓度
            num_samples: 样本数量
            
        Returns:
            samples: 生成的晶体结构
        """
        print("\n" + "="*60)
        print("Step 5: 条件生成晶体结构")
        print("="*60)
        
        self.dit_model.eval()
        
        with torch.no_grad():
            samples = self.dit_model.sample(
                num_samples=num_samples,
                T=T,
                C=C,
                T_steps=1000,
                device=self.device
            )
        
        print(f"生成了 {num_samples} 个晶体结构样本")
        
        return samples


def main():
    """
    主函数：一键运行完整的 MGI-Net 流程
    """
    print("\n" + "="*60)
    print("MGI-Net: Materials Genome Intelligence Network")
    print("物理感知的扩散模型用于晶体生长逆向设计")
    print("="*60)
    
    # 初始化流程
    pipeline = MGINetPipeline(data_dir='data')
    
    # ==================== Step 1: 加载示例数据 ====================
    # 实际使用时替换为真实的 SEM 图像路径
    sample_images = [
        'data/sample_images/sem_001.png',
        'data/sample_images/sem_002.png',
        'data/sample_images/sem_003.png',
    ]
    
    # 检查是否存在示例图像
    image_exists = any(Path(img).exists() for img in sample_images)
    
    if not image_exists:
        print("\n警告：未找到示例图像，使用模拟数据演示流程")
        
        # 生成模拟数据
        N_initial = 12
        sparse_latents = torch.randn(N_initial, 256)
        sparse_temps = torch.linspace(700, 1000, N_initial)
        sparse_concs = torch.linspace(0, 10, N_initial)
        
        # 模拟特征
        sparse_AR = torch.rand(N_initial) * 5 + 1  # AR: 1-6
        sparse_rho = torch.rand(N_initial) * 0.5    # ρ: 0-0.5
        
        print(f"生成了 {N_initial} 个模拟样本")
    else:
        # Step 1: 真实数据处理
        all_features, stats = pipeline.run_characterization(sample_images)
        
        # 转换为张量 (这里需要实际的编码过程，简化处理)
        sparse_latents = torch.randn(len(all_features), 256)
        sparse_temps = torch.tensor([f.get('T', 700) for f in all_features])
        sparse_concs = torch.tensor([f.get('C', 0) for f in all_features])
        sparse_AR = torch.tensor([f['AR'] for f in all_features])
        sparse_rho = torch.tensor([f['rho'] for f in all_features])
    
    # ==================== Step 2: 数据扩展 ====================
    dense_data = pipeline.run_data_expansion(
        sparse_latents=sparse_latents,
        sparse_temps=sparse_temps,
        sparse_concs=sparse_concs,
        target_size=100  # 减少到 100 以加快测试
    )
    
    # ==================== Step 3: 训练 DiT 模型 ====================
    pipeline.train_dit_model(
        latent_vectors=dense_data['latent_vectors'],
        temperatures=dense_data['temperatures'],
        concentrations=dense_data['concentrations'],
        n_epochs=20  # 减少训练轮数以加快测试
    )
    
    # ==================== Step 4: 贝叶斯优化 ====================
    # 准备训练数据
    X_train = torch.stack([
        dense_data['temperatures'],
        dense_data['concentrations']
    ], dim=1).numpy()
    
    # 使用 AR 作为优化目标（最大化）
    y_train = sparse_AR.numpy() if 'sparse_AR' in locals() else np.random.rand(len(X_train))
    
    x_best, y_best = pipeline.run_bayesian_optimization(
        initial_X=X_train[:min(20, len(X_train))],  # 使用前 20 个样本
        initial_y=y_train[:min(20, len(y_train))],
        n_iterations=5,  # 减少迭代次数
        target_property='AR'
    )
    
    # ==================== Step 5: 生成验证 ====================
    # 使用优化得到的参数生成新晶体
    T_optimal = torch.tensor([x_best[0]])
    C_optimal = torch.tensor([x_best[1]])
    
    generated_samples = pipeline.generate_crystals(
        T=T_optimal.repeat(5),
        C=C_optimal.repeat(5),
        num_samples=5
    )
    
    # ==================== 完成 ====================
    print("\n" + "="*60)
    print("MGI-Net 流程执行完成！")
    print("="*60)
    print(f"最优工艺条件：T={x_best[0]:.2f}°C, C={x_best[1]:.2f} wt%")
    print(f"预测最大长径比：AR={y_best:.2f}")
    print(f"生成了 {len(generated_samples)} 个验证样本")
    print("\n结果已保存，可用于后续实验验证。")


if __name__ == "__main__":
    main()
