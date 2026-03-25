<<<<<<< HEAD
# MGI-Net: Materials Genome Intelligence Network

物理感知的扩散模型用于晶体生长逆向设计

## 📋 项目概述

本项目实现了基于 Diffusion Transformer (DiT) 的材料基因组智能网络，支持从 SEM 图像到工艺参数逆向设计的完整闭环流程。

### 核心功能

- ✅ **物理感知 DiT 架构**: 通过 AdaLN 将温度 T 和浓度 C 注入生成过程
- ✅ **Slerp 伪时间插值**: 解决小数据困境 (N=12 → N=1500)
- ✅ **SAM 2 自动化表征**: 实例分割与形态学分析
- ✅ **贝叶斯优化逆向设计**: 基于 EI 采集函数的工艺参数优化

## 🏗️ 项目结构

```
MGI-Net/
├── core/                          # 核心 AI 模块
│   ├── __init__.py
│   ├── dit_model.py              # 物理感知 DiT 架构 (对应 Fig 1B, 2A)
│   ├── diffusion.py              # 前向/反向扩散逻辑 (对应 Fig 2C-E)
│   └── slerp.py                  # 伪时间插值引擎 (对应 Eq 1, Fig 2F)
│
├── characterization/              # 表征分析模块
│   ├── __init__.py
│   ├── sam2_segment.py           # SAM 2 实例分割接口 (对应 Fig 3A)
│   └── morphology.py             # AR 和缺陷密度 ρ 计算 (对应 Eq 2, Fig 3B-D)
│
├── optimization/                  # 优化模块
│   ├── __init__.py
│   ├── gp_surrogate.py           # 高斯过程代理模型 (对应 Fig 4A)
│   └── bo_engine.py              # EI 采集函数与反向设计 (对应 Eq 3, Fig 4B)
│
├── data/
│   └── sample_images/            # 初始 N=12 的实验 SEM 示例
│
├── requirements.txt              # Python 依赖
└── main.py                       # 一键运行闭环优化的主脚本
```

## 🔧 安装说明

### 1. 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA 11.7+ (推荐 GPU 加速)

### 2. 安装依赖

```bash
# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt

# 可选：安装 SAM 2 (用于实例分割)
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

## 🚀 快速开始

### 基础使用

```bash
# 运行完整流程
python main.py
```

### 分步使用

```python
import torch
from main import MGINetPipeline

# 初始化流程
pipeline = MGINetPipeline(data_dir='data')

# Step 1: 表征分析
image_paths = ['data/sample_images/sem_001.png', ...]
features, stats = pipeline.run_characterization(image_paths)

# Step 2: 数据扩展
sparse_latents = torch.randn(12, 256)
sparse_temps = torch.linspace(700, 1000, 12)
sparse_concs = torch.linspace(0, 10, 12)

dense_data = pipeline.run_data_expansion(
    sparse_latents, sparse_temps, sparse_concs,
    target_size=1500
)

# Step 3: 训练 DiT
pipeline.train_dit_model(
    dense_data['latent_vectors'],
    dense_data['temperatures'],
    dense_data['concentrations'],
    n_epochs=100
)

# Step 4: 贝叶斯优化
X_train = torch.stack([dense_data['temperatures'], 
                       dense_data['concentrations']], dim=1).numpy()
y_train = np.array([f['AR'] for f in features])

x_best, y_best = pipeline.run_bayesian_optimization(
    initial_X=X_train[:20],
    initial_y=y_train[:20],
    n_iterations=20
)

# Step 5: 条件生成
generated = pipeline.generate_crystals(
    T=torch.tensor([x_best[0]]).repeat(10),
    C=torch.tensor([x_best[1]]).repeat(10),
    num_samples=10
)
```

## 📐 核心公式实现

### Eq 1: Slerp 伪时间插值

```python
# 在 core/slerp.py 中实现
D_interp = sin((1-α)θ)/sin(θ) * D_700 + sin(αθ)/sin(θ) * D_750
```

### Eq 2: 缺陷密度复合指标

```python
# 在 characterization/morphology.py 中实现
ρ = ω₁ * (P / P_hull - 1) + ω₂ * (σ_I² / μ_I)
```

### Eq 3: Expected Improvement 采集函数

```python
# 在 optimization/bo_engine.py 中实现
EI(x) = (μ(x) - f(x⁺)) Φ(Z) + σ(x) φ(Z)
其中 Z = (μ(x) - f(x⁺)) / σ(x)
```

## 🎯 关键特性

### 1. 物理感知 DiT (core/dit_model.py)

- 扩散步数：`T_steps = 1000`
- 物理变量通过 AdaLN 注入（不是简单拼接）
- 支持条件生成和采样

```python
model = DiTModel(
    input_dim=256,
    hidden_size=768,
    depth=12,
    num_heads=12,
    physical_dim=2  # (T, C)
)
```

### 2. 自动化过滤 (characterization/morphology.py)

- 自动剔除长度 < 2 μm 的样本
- 基于 cv2.minAreaRect 计算长径比 AR = L/W
- 批量处理和统计

### 3. 搜索范围 (optimization/bo_engine.py)

- 温度：700-1000°C
- 浓度：0-10 wt%
- 支持自定义边界

## 📊 输出指标

### 形态学统计

- `AR_mean`: 平均长径比
- `AR_std`: 长径比标准差
- `rho_mean`: 平均缺陷密度
- `convexity_mean`: 平均凸度
- `count`: 有效晶体数量

### 优化结果

- `x_best`: 最佳工艺参数 [T, C]
- `y_best`: 最佳性能指标
- `history`: 完整优化轨迹

## 💡 使用建议

### 1. 数据准备

将初始 N=12 的 SEM 图像放入 `data/sample_images/` 目录

### 2. 参数调优

- DiT 隐藏层维度：推荐 768 (可调整为 512 或 1024)
- GP 核函数：默认 Matérn 5/2 (已验证最优)
- EI 探索参数 ξ：默认 0.01

### 3. 性能优化

- 使用 GPU 加速 DiT 训练
- 批量处理 SEM 图像
- 增量更新 GP 模型

## ⚠️ 注意事项

1. **SAM 2 是可选的**: 如果未安装，代码会自动切换到模拟模式
2. **最小样本过滤**: 自动剔除 L < 2 μm 的晶体以保证统计稳健性
3. **物理一致性检查**: Slerp 插值会验证范数的热力学合理性


=======
# MGI-Net
Physics-aware generative framework MGI-Net for mullite whisker discovery under experimental data scarcity. Anchored to thermodynamics and kinetics.
>>>>>>> 19afd946e0f4ba6ca7c438ef9cbea02f760a78a2
