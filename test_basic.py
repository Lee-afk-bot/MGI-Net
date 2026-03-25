"""
MGI-Net 基础功能测试脚本
用于验证所有模块是否能正常运行
"""

import sys
import torch
import numpy as np


def test_imports():
    """测试所有模块导入"""
    print("\n" + "="*60)
    print("测试 1: 模块导入")
    print("="*60)
    
    try:
        from core.dit_model import DiTModel
        print("✓ core.dit_model 导入成功")
        
        from core.diffusion import DiffusionProcess, DiffusionScheduler
        print("✓ core.diffusion 导入成功")
        
        from core.slerp import SlerpInterpolator
        print("✓ core.slerp 导入成功")
        
        from characterization.sam2_segment import SAM2Segmenter
        print("✓ characterization.sam2_segment 导入成功")
        
        from characterization.morphology import MorphologyAnalyzer
        print("✓ characterization.morphology 导入成功")
        
        from optimization.gp_surrogate import GPSurrogate
        print("✓ optimization.gp_surrogate 导入成功")
        
        from optimization.bo_engine import BayesianOptimizer
        print("✓ optimization.bo_engine 导入成功")
        
        print("\n✅ 所有模块导入成功！")
        return True
        
    except Exception as e:
        print(f"\n❌ 模块导入失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def test_dit_model():
    """测试 DiT 模型"""
    print("\n" + "="*60)
    print("测试 2: DiT 模型前向传播")
    print("="*60)
    
    try:
        from core.dit_model import DiTModel
        
        # 创建模型
        model = DiTModel(
            input_dim=256,
            hidden_size=768,
            depth=4,  # 减少层数加快测试
            num_heads=12,
            physical_dim=2,
            latent_dim=256
        )
        
        print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")
        
        # 准备输入
        batch_size = 2
        seq_len = 16
        x = torch.randn(batch_size, seq_len, 256)
        t = torch.randint(0, 1000, (batch_size,))
        physical_params = torch.tensor([
            [800.0, 5.0],
            [850.0, 3.0]
        ])
        
        # 前向传播
        with torch.no_grad():
            output = model(x, t, physical_params)
        
        assert output.shape == x.shape, f"输出形状不匹配：{output.shape} != {x.shape}"
        print(f"✓ 输入形状：{x.shape}, 输出形状：{output.shape}")
        print("✅ DiT 模型测试通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ DiT 模型测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def test_diffusion():
    """测试扩散过程"""
    print("\n" + "="*60)
    print("测试 3: 扩散过程")
    print("="*60)
    
    try:
        from core.dit_model import DiTModel
        from core.diffusion import DiffusionProcess, DiffusionScheduler
        
        # 创建模型和调度器
        model = DiTModel(input_dim=256, hidden_size=768, depth=2)
        scheduler = DiffusionScheduler(T_steps=100)  # 减少步数加快测试
        
        diffusion = DiffusionProcess(model, scheduler, device='cpu')
        
        # 测试前向扩散
        x_0 = torch.randn(2, 16, 256)
        physical_params = torch.tensor([[800.0, 5.0], [850.0, 3.0]])
        
        x_t, noise, t = diffusion.forward_diffusion(x_0, physical_params)
        print(f"✓ 前向扩散：{x_0.shape} -> {x_t.shape}")
        
        # 测试损失计算
        loss = diffusion.compute_loss(x_0, physical_params)
        print(f"✓ 损失值：{loss.item():.6f}")
        
        print("✅ 扩散过程测试通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ 扩散过程测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def test_slerp():
    """测试 Slerp 插值"""
    print("\n" + "="*60)
    print("测试 4: Slerp 插值")
    print("="*60)
    
    try:
        from core.slerp import SlerpInterpolator
        
        interpolator = SlerpInterpolator(latent_dim=256)
        
        # 创建两个端点
        D_start = torch.randn(1, 256)
        D_end = torch.randn(1, 256)
        
        # 测试单点插值
        D_interp = interpolator.slerp(D_start, D_end, alpha=0.5)
        print(f"✓ 单点插值：{D_start.shape} -> {D_interp.shape}")
        
        # 测试连续插值
        D_sequence, temps = interpolator.interpolate_with_temperature_gradient(
            D_start, D_end, 700.0, 1000.0, num_interpolations=10
        )
        print(f"✓ 连续插值：生成了 {len(D_sequence)} 个样本")
        print(f"  温度范围：{temps[0]:.1f}°C - {temps[-1]:.1f}°C")
        
        print("✅ Slerp 插值测试通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ Slerp 插值测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def test_morphology():
    """测试形态学分析"""
    print("\n" + "="*60)
    print("测试 5: 形态学分析")
    print("="*60)
    
    try:
        from characterization.morphology import MorphologyAnalyzer
        import cv2
        
        analyzer = MorphologyAnalyzer(pixel_to_um=0.1, min_length_um=2.0)
        
        # 创建模拟掩码（椭圆形晶体）
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.ellipse(mask, (50, 50), (30, 10), 0, 0, 360, 255, -1)
        
        # 创建模拟灰度图像
        gray = np.random.randint(100, 150, (100, 100), dtype=np.uint8)
        
        # 分析
        features = analyzer.analyze_mask(mask, gray)
        
        if features:
            print(f"✓ 长径比 AR: {features['AR']:.2f}")
            print(f"✓ 长度 L: {features['L']:.2f} μm")
            print(f"✓ 缺陷密度 ρ: {features['rho']:.4f}")
            
            # 测试小物体过滤
            small_mask = np.zeros((20, 20), dtype=np.uint8)
            cv2.ellipse(small_mask, (10, 10), (3, 2), 0, 0, 360, 255, -1)
            
            small_features = analyzer.analyze_mask(small_mask)
            if small_features is None:
                print("✓ 自动过滤生效：L < 2 μm 的晶体被剔除")
            
            print("✅ 形态学分析测试通过！")
            return True
        else:
            print("❌ 形态学分析失败：无法提取特征")
            return False
        
    except Exception as e:
        print(f"\n❌ 形态学分析测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def test_gp():
    """测试高斯过程"""
    print("\n" + "="*60)
    print("测试 6: 高斯过程代理模型")
    print("="*60)
    
    try:
        from optimization.gp_surrogate import GPSurrogate, Matern52Kernel
        
        gp = GPSurrogate(kernel=Matern52Kernel(), optimize_hyperparams=False)
        
        # 训练数据
        X_train = np.array([
            [700, 1.0],
            [750, 2.0],
            [800, 3.0],
            [850, 4.0],
            [900, 5.0],
        ])
        
        y_train = np.array([2.5, 3.2, 4.1, 3.8, 3.0])
        
        # 训练
        gp.fit(X_train, y_train)
        print("✓ GP 模型训练完成")
        
        # 预测
        X_test = np.array([[780, 2.5]])
        mu, sigma = gp.predict(X_test, return_std=True)
        print(f"✓ 预测结果：AR={mu[0]:.2f} ± {sigma[0]:.2f}")
        
        print("✅ 高斯过程测试通过！")
        return True
        
    except Exception as e:
        print(f"\n❌ 高斯过程测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "="*60)
    print("MGI-Net 基础功能测试")
    print("="*60)
    
    tests = [
        ("模块导入", test_imports),
        ("DiT 模型", test_dit_model),
        ("扩散过程", test_diffusion),
        ("Slerp 插值", test_slerp),
        ("形态学分析", test_morphology),
        ("高斯过程", test_gp),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name} 测试异常：{e}")
            results.append((name, False))
    
    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{status} - {name}")
    
    print(f"\n总计：{passed}/{total} 个测试通过")
    
    if passed == total:
        print("\n🎉 所有测试通过！代码可以正常运行。")
        return 0
    else:
        print(f"\n⚠️  有 {total - passed} 个测试失败，请检查代码。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
