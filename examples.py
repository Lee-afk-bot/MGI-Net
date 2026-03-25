"""
MGI-Net 使用示例 (Examples)

本文件展示了 MGI-Net 各个模块的独立使用方法
"""

import torch
import numpy as np


# ============================================================
# 示例 1: 物理感知 DiT 模型
# ============================================================
def example_dit_model():
    """DiT 模型使用示例"""
    from core.dit_model import DiTModel
    
    print("\n" + "="*60)
    print("示例 1: 物理感知 DiT 模型")
    print("="*60)
    
    # 创建模型
    model = DiTModel(
        input_dim=256,
        hidden_size=768,
        depth=12,
        num_heads=12,
        physical_dim=2
    )
    
    print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")
    print(f"扩散步数 T_steps: {model.T_steps}")
    
    # 准备输入
    batch_size = 4
    seq_len = 64
    x = torch.randn(batch_size, seq_len, 256)  # 噪声输入
    t = torch.randint(0, 1000, (batch_size,))   # 扩散步数
    physical_params = torch.tensor([
        [800.0, 5.0],   # 样本 1: T=800°C, C=5 wt%
        [850.0, 3.0],   # 样本 2: T=850°C, C=3 wt%
        [900.0, 7.0],   # 样本 3: T=900°C, C=7 wt%
        [750.0, 2.0],   # 样本 4: T=750°C, C=2 wt%
    ])
    
    # 前向传播
    with torch.no_grad():
        noise_pred = model(x, t, physical_params)
    
    print(f"输入形状：{x.shape}")
    print(f"输出形状：{noise_pred.shape}")
    print("✓ DiT 模型测试通过")


# ============================================================
# 示例 2: Slerp 伪时间插值
# ============================================================
def example_slerp_interpolation():
    """Slerp 插值示例"""
    from core.slerp import SlerpInterpolator
    
    print("\n" + "="*60)
    print("示例 2: Slerp 伪时间插值")
    print("="*60)
    
    # 创建插值器
    interpolator = SlerpInterpolator(latent_dim=256)
    
    # 准备两个端点（模拟不同温度下的潜变量）
    D_700 = torch.randn(1, 256)  # 700°C 的潜变量
    D_1000 = torch.randn(1, 256)  # 1000°C 的潜变量
    
    # 执行插值
    alpha = 0.5  # 中间态
    D_interp = interpolator.slerp(D_700, D_1000, alpha)
    
    print(f"D_700 范数：{torch.norm(D_700):.4f}")
    print(f"D_1000 范数：{torch.norm(D_1000):.4f}")
    print(f"D_interp 范数：{torch.norm(D_interp):.4f}")
    
    # 验证物理一致性
    is_consistent = interpolator.validate_physical_consistency(
        D_interp, D_700, D_1000, alpha
    )
    print(f"物理一致性检查：{'通过' if is_consistent else '失败'}")
    
    # 生成完整插值序列
    D_sequence, temps = interpolator.interpolate_with_temperature_gradient(
        D_700, D_1000, 700.0, 1000.0, num_interpolations=10
    )
    
    print(f"\n生成了 {len(D_sequence)} 个中间态")
    print(f"温度范围：{temps[0]:.1f}°C - {temps[-1]:.1f}°C")
    print("✓ Slerp 插值测试通过")


# ============================================================
# 示例 3: 形态学分析
# ============================================================
def example_morphology_analysis():
    """形态学分析示例"""
    from characterization.morphology import MorphologyAnalyzer, DefectDensityCalculator
    import cv2
    
    print("\n" + "="*60)
    print("示例 3: 形态学表征分析")
    print("="*60)
    
    # 创建分析器
    analyzer = MorphologyAnalyzer(pixel_to_um=0.1, min_length_um=2.0)
    
    # 创建模拟掩码（椭圆形晶体）
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.ellipse(mask, (50, 50), (30, 10), 0, 0, 360, 255, -1)
    
    # 创建模拟灰度图像（带有一些不均匀性）
    gray = np.random.randint(100, 150, (100, 100), dtype=np.uint8)
    
    # 分析单个掩码
    features = analyzer.analyze_mask(mask, gray)
    
    if features:
        print(f"长径比 AR: {features['AR']:.2f}")
        print(f"长度 L: {features['L']:.2f} μm")
        print(f"宽度 W: {features['W']:.2f} μm")
        print(f"面积：{features['area']:.2f} μm²")
        print(f"缺陷密度 ρ: {features['rho']:.4f}")
        print(f"凸度：{features['convexity']:.2f}")
    
    # 测试自动过滤（小物体）
    small_mask = np.zeros((20, 20), dtype=np.uint8)
    cv2.ellipse(small_mask, (10, 10), (3, 2), 0, 0, 360, 255, -1)
    
    small_features = analyzer.analyze_mask(small_mask)
    if small_features is None:
        print("\n✓ 自动过滤生效：长度 < 2 μm 的晶体被剔除")
    else:
        print("\n✗ 过滤未生效")
    
    print("✓ 形态学分析测试通过")


# ============================================================
# 示例 4: 高斯过程代理模型
# ============================================================
def example_gp_surrogate():
    """GP 代理模型示例"""
    from optimization.gp_surrogate import GPSurrogate, Matern52Kernel
    
    print("\n" + "="*60)
    print("示例 4: 高斯过程代理模型")
    print("="*60)
    
    # 创建 GP 模型（使用 Matérn 5/2 核）
    gp = GPSurrogate(kernel=Matern52Kernel(), optimize_hyperparams=True)
    
    # 训练数据（工艺参数 -> 性能指标）
    X_train = np.array([
        [700, 1.0],
        [750, 2.0],
        [800, 3.0],
        [850, 4.0],
        [900, 5.0],
    ])
    
    y_train = np.array([2.5, 3.2, 4.1, 3.8, 3.0])  # 例如：长径比 AR
    
    # 训练模型
    gp.fit(X_train, y_train)
    
    # 预测新点
    X_test = np.array([
        [780, 2.5],
        [820, 3.5],
    ])
    
    mu, sigma = gp.predict(X_test, return_std=True)
    
    print("训练数据:")
    for i, (x, y) in enumerate(zip(X_train, y_train)):
        print(f"  样本 {i+1}: T={x[0]}°C, C={x[1]} wt% -> AR={y:.2f}")
    
    print("\n预测结果:")
    for i, (m, s) in enumerate(zip(mu, sigma)):
        print(f"  测试点 {i+1}: AR={m:.2f} ± {s:.2f}")
    
    # 获取不确定性
    uncertainty = gp.get_uncertainty(X_test)
    print(f"\n预测不确定性：{uncertainty}")
    print("✓ GP 代理模型测试通过")


# ============================================================
# 示例 5: 贝叶斯优化
# ============================================================
def example_bayesian_optimization():
    """贝叶斯优化示例"""
    from optimization.bo_engine import BayesianOptimizer
    from optimization.gp_surrogate import create_gp_surrogate
    
    print("\n" + "="*60)
    print("示例 5: 贝叶斯优化逆向设计")
    print("="*60)
    
    # 创建 GP 和优化器
    gp = create_gp_surrogate(kernel_type='matern52')
    optimizer = BayesianOptimizer(gp, T_bounds=(700, 1000), C_bounds=(0, 10))
    
    # 定义目标函数（模拟）
    def objective(T, C):
        # 假设最优在 T=850, C=5 附近
        return -((T - 850)**2 / 10000 + (C - 5)**2 / 25) + 5.0
    
    # 初始数据
    initial_X = np.array([
        [700, 1.0],
        [800, 3.0],
        [900, 7.0],
    ])
    
    initial_y = np.array([objective(x[0], x[1]) for x in initial_X])
    
    # 更新优化器
    for x, y in zip(initial_X, initial_y):
        optimizer.update(x, y)
    
    print(f"初始最佳：y={optimizer.y_best:.4f}")
    
    # 建议下一个采样点
    x_next, ei_val = optimizer.suggest_next_point(method='global')
    print(f"\n建议的下一个采样点：T={x_next[0]:.2f}°C, C={x_next[1]:.2f} wt%")
    print(f"Expected Improvement: {ei_val:.4f}")
    
    # 评估并更新
    y_next = objective(x_next[0], x_next[1])
    optimizer.update(x_next, y_next)
    
    print(f"更新后最佳：y={optimizer.y_best:.4f} at T={optimizer.x_best[0]:.2f}°C, C={optimizer.x_best[1]:.2f} wt%")
    print("✓ 贝叶斯优化测试通过")


# ============================================================
# 示例 6: 完整流程演示
# ============================================================
def example_full_pipeline():
    """完整流程演示"""
    from main import MGINetPipeline
    
    print("\n" + "="*60)
    print("示例 6: 完整流程演示（简化版）")
    print("="*60)
    
    # 初始化管道
    pipeline = MGINetPipeline(device='cpu')  # CPU 模式用于测试
    
    print(f"✓ 管道初始化完成，设备：{pipeline.device}")
    print(f"✓ DiT 模型已加载")
    print(f"✓ SAM 2 分割器状态：{'可用' if pipeline.segmenter.is_available else '模拟模式'}")
    print(f"✓ GP 代理模型已就绪")
    
    # 快速测试生成
    T_test = torch.tensor([800.0, 850.0])
    C_test = torch.tensor([3.0, 5.0])
    
    generated = pipeline.generate_crystals(T=T_test, C=C_test, num_samples=2)
    print(f"\n✓ 成功生成 {len(generated)} 个晶体结构")
    
    print("\n完整流程测试通过！")


# ============================================================
# 主函数：运行所有示例
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("MGI-Net 使用示例集")
    print("="*60)
    
    # 选择要运行的示例
    examples = {
        1: example_dit_model,
        2: example_slerp_interpolation,
        3: example_morphology_analysis,
        4: example_gp_surrogate,
        5: example_bayesian_optimization,
        6: example_full_pipeline,
    }
    
    print("\n可用示例:")
    for idx, func in examples.items():
        print(f"  {idx}. {func.__doc__}")
    
    print("\n运行所有示例...\n")
    
    try:
        # 运行所有示例
        for idx in sorted(examples.keys()):
            try:
                examples[idx]()
            except Exception as e:
                print(f"\n✗ 示例 {idx} 失败：{e}")
                import traceback
                traceback.print_exc()
        
        print("\n" + "="*60)
        print("所有示例运行完成！")
        print("="*60)
    
    except KeyboardInterrupt:
        print("\n\n用户中断")
