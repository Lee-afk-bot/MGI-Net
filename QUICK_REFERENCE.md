# MGI-Net 快速参考卡

## 🚀 一键运行

```bash
python main.py
```

## 📦 核心模块导入

```python
# DiT 模型
from core.dit_model import DiTModel
model = DiTModel(input_dim=256, hidden_size=768, depth=12)

# 扩散过程
from core.diffusion import DiffusionProcess, DiffusionScheduler
scheduler = DiffusionScheduler(T_steps=1000)

# Slerp 插值
from core.slerp import SlerpInterpolator
interpolator = SlerpInterpolator(latent_dim=256)

# SAM 2 分割
from characterization.sam2_segment import SAM2Segmenter
segmenter = SAM2Segmenter()

# 形态学分析
from characterization.morphology import MorphologyAnalyzer
analyzer = MorphologyAnalyzer(pixel_to_um=0.1)

# GP 代理
from optimization.gp_surrogate import create_gp_surrogate
gp = create_gp_surrogate(kernel_type='matern52')

# 贝叶斯优化
from optimization.bo_engine import create_bayesian_optimizer
optimizer = create_bayesian_optimizer(gp)
```

## 📐 关键公式速查

### Eq 1: Slerp
```python
D_interp = sin((1-α)θ)/sin(θ) * D_700 + sin(αθ)/sin(θ) * D_750
```

### Eq 2: 缺陷密度
```python
ρ = ω₁ * (P / P_hull - 1) + ω₂ * (σ_I² / μ_I)
```

### Eq 3: EI 采集函数
```python
EI(x) = (μ(x) - f(x⁺)) Φ(Z) + σ(x) φ(Z)
Z = (μ(x) - f(x⁺)) / σ(x)
```

## ⚙️ 默认参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| T_steps | 1000 | 扩散步数 |
| hidden_size | 768 | DiT 隐藏层维度 |
| latent_dim | 256 | 潜空间维度 |
| pixel_to_um | 0.1 | 像素尺度 (μm) |
| min_length_um | 2.0 | 最小晶体长度 |
| T_bounds | (700, 1000) | 温度搜索范围 |
| C_bounds | (0, 10) | 浓度搜索范围 |
| xi | 0.01 | EI 探索参数 |

## 🔍 常用命令

```bash
# 安装依赖
pip install -r requirements.txt

# 运行示例
python examples.py

# 查看版本
python -c "import version; print(version.__version__)"
```

## 📊 输出指标

```python
stats = {
    'AR_mean': ...,      # 平均长径比
    'AR_std': ...,       # 标准差
    'rho_mean': ...,     # 平均缺陷密度
    'count': ...         # 样本数量
}
```

## 🎯 优化目标

```python
# 最大化 AR
objective = lambda T, C: predict_AR(T, C)

# 或最小化 ρ
objective = lambda T, C: -predict_rho(T, C)
```

## 💡 调试技巧

```python
# CPU 模式（调试用）
pipeline = MGINetPipeline(device='cpu')

# GPU 模式（生产用）
pipeline = MGINetPipeline(device='cuda')

# 检查 SAM 2 状态
if segmenter.is_available:
    print("SAM 2 可用")
else:
    print("模拟模式")
```
