# MGI-Net 安装与运行指南

## 📋 系统要求

- **Python**: >= 3.8
- **操作系统**: Windows / Linux / macOS
- **GPU** (可选): NVIDIA GPU with CUDA 11.7+ (推荐)
- **内存**: >= 8GB RAM (推荐 16GB)

## 🔧 快速安装

### 1. 创建虚拟环境（推荐）

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 2. 安装 PyTorch

#### 方案 A: CPU 版本（基础功能）
```bash
pip install torch torchvision torchaudio
```

#### 方案 B: GPU 版本（推荐，支持 CUDA 加速）
```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4. 可选：安装 SAM 2（用于实例分割）

```bash
# 克隆 SAM 2 仓库
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2
pip install -e .
```

## ✅ 验证安装

### 运行基础测试

```bash
python test_basic.py
```

**预期输出**：
```
============================================================
MGI-Net 基础功能测试
============================================================

============================================================
测试 1: 模块导入
============================================================
✓ core.dit_model 导入成功
✓ core.diffusion 导入成功
...
✅ 所有模块导入成功！

============================================================
测试 2: DiT 模型前向传播
============================================================
模型参数量：52,953,088
✓ 输入形状：torch.Size([2, 16, 256]), 输出形状：torch.Size([2, 16, 256])
✅ DiT 模型测试通过！

...

总计：6/6 个测试通过
🎉 所有测试通过！代码可以正常运行。
```

## 🚀 运行示例

### 方式 1: 运行完整流程（简化版）

```bash
python main.py
```

**说明**：
- 会自动检测是否有示例图像
- 如果没有图像，会生成模拟数据演示
- 完整流程包括：数据扩展 → DiT 训练 → 贝叶斯优化 → 生成验证
- 默认配置已优化为快速测试（约 5-10 分钟完成）

### 方式 2: 分步运行示例

```bash
python examples.py
```

**包含的示例**：
1. DiT 模型使用示例
2. Slerp 插值示例
3. 形态学分析示例
4. 高斯过程代理模型示例
5. 贝叶斯优化示例
6. 完整流程演示

### 方式 3: 使用 Jupyter Notebook（交互模式）

```bash
# 安装 Jupyter
pip install jupyter

# 启动 Jupyter
jupyter notebook
```

然后创建新的 notebook，导入并使用各模块。

## 📊 使用真实数据

### 准备 SEM 图像

1. 将 SEM 图像放入 `data/sample_images/` 目录
2. 命名格式：`sem_001.png`, `sem_002.png`, ...
3. 建议分辨率：512x512 或更高

### 修改配置参数

编辑 `main.py` 中的参数：

```python
# 增加数据量（如果计算资源允许）
dense_data = pipeline.run_data_expansion(
    ...,
    target_size=1500  # 从 N=12 扩展到 N=1500
)

# 增加训练轮数
pipeline.train_dit_model(
    ...,
    n_epochs=100  # 增加训练轮数提高质量
)

# 增加贝叶斯优化迭代次数
x_best, y_best = pipeline.run_bayesian_optimization(
    ...,
    n_iterations=20  # 更多迭代找到更优解
)
```

## ⚙️ 性能调优

### GPU 加速

```python
# 在 main.py 中
pipeline = MGINetPipeline(device='cuda')  # 使用 GPU
# 或
pipeline = MGINetPipeline(device='cpu')   # 使用 CPU
```

### 减少显存占用

```python
# 修改 dit_model.py 中的参数
model = DiTModel(
    hidden_size=512,  # 从 768 减少到 512
    depth=6,          # 从 12 减少到 6
    num_heads=8       # 从 12 减少到 8
)
```

### 加快训练速度

```python
# 使用更大的 batch size
dataloader = torch.utils.data.DataLoader(
    dataset, 
    batch_size=64,  # 增加 batch size
    shuffle=True
)
```

## 🐛 常见问题

### Q1: "No module named 'torch'"

**解决方案**：
```bash
pip install torch torchvision torchaudio
```

### Q2: CUDA out of memory

**解决方案**：
1. 减少 batch size
2. 减少模型维度（hidden_size, depth）
3. 使用 CPU 模式
4. 减少序列长度 seq_len

### Q3: SAM 2 未安装

**说明**：SAM 2 是可选的，不安装会自动切换到模拟模式。

**如需安装**：
```bash
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

### Q4: 训练很慢

**解决方案**：
1. 使用 GPU 加速
2. 减少训练轮数 n_epochs
3. 减少数据扩展规模 target_size
4. 使用更小的模型

## 📈 预期运行时间

| 配置 | CPU (i7) | GPU (RTX 3080) |
|------|----------|----------------|
| 基础测试 | ~30 秒 | ~10 秒 |
| 简化流程 | ~10 分钟 | ~2 分钟 |
| 完整流程（target_size=1500, epochs=100） | ~2 小时 | ~20 分钟 |

## 🎯 下一步

1. **运行测试**：`python test_basic.py`
2. **查看示例**：`python examples.py`
3. **运行主流程**：`python main.py`
4. **使用真实数据**：放入 SEM 图像后再次运行

## 📞 获取帮助

如有问题，请检查：
1. Python 版本 >= 3.8
2. 所有依赖已正确安装
3. 查看错误日志的具体信息

常见错误和解决方案请参考本指南的"常见问题"部分。

---

**祝使用愉快！** 🎉
