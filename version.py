"""
MGI-Net 版本信息
"""

__version__ = "1.0.0"
__author__ = "MGI Research Group"
__email__ = "mgi-research@example.com"
__description__ = "物理感知的扩散模型用于晶体生长逆向设计"
__url__ = "https://github.com/yourusername/MGI-Net"
__license__ = "MIT"


# 论文对应关系
PAPER_REFERENCES = {
    'dit_model': {
        'figure': ['Fig 1B', 'Fig 2A'],
        'equation': [],
        'section': '3.1'
    },
    'diffusion': {
        'figure': ['Fig 2C', 'Fig 2D', 'Fig 2E'],
        'equation': [],
        'section': '3.2'
    },
    'slerp': {
        'figure': ['Fig 2F'],
        'equation': ['Eq 1'],
        'section': '3.3'
    },
    'sam2_segment': {
        'figure': ['Fig 3A'],
        'equation': [],
        'section': '4.1'
    },
    'morphology': {
        'figure': ['Fig 3B', 'Fig 3C', 'Fig 3D'],
        'equation': ['Eq 2'],
        'section': '4.2'
    },
    'gp_surrogate': {
        'figure': ['Fig 4A'],
        'equation': [],
        'section': '5.1'
    },
    'bo_engine': {
        'figure': ['Fig 4B'],
        'equation': ['Eq 3'],
        'section': '5.2'
    }
}


# 默认配置参数
DEFAULT_CONFIG = {
    # DiT 模型参数
    'dit': {
        'input_dim': 256,
        'hidden_size': 768,
        'depth': 12,
        'num_heads': 12,
        'physical_dim': 2,
        'latent_dim': 256,
        'T_steps': 1000,
    },
    
    # Slerp 插值参数
    'slerp': {
        'target_size': 1500,
        'original_size': 12,
    },
    
    # 形态学分析参数
    'morphology': {
        'pixel_to_um': 0.1,
        'min_length_um': 2.0,  # 自动过滤 < 2 μm
        'omega_1': 0.5,  # 形状不规则性权重
        'omega_2': 0.5,  # 灰度不均匀性权重
    },
    
    # GP 代理模型参数
    'gp': {
        'kernel_type': 'matern52',
        'sigma_n': 1e-6,
        'length_scale': 1.0,
        'sigma_f': 1.0,
    },
    
    # 贝叶斯优化参数
    'bo': {
        'T_bounds': (700.0, 1000.0),
        'C_bounds': (0.0, 10.0),
        'xi': 0.01,  # EI 探索参数
        'n_restarts': 5,
    }
}
