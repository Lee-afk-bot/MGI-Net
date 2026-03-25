"""
SAM 2 实例分割接口 (Segment Anything Model 2)
对应论文 Fig 3A

将非结构化图像转化为定量指标的关键步骤
使用 Meta 的 SAM 2 模型进行晶体实例分割
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import cv2


class SAM2Segmenter:
    """
    SAM 2 实例分割器
    
    用于 SEM 图像的自动化晶体分割
    输出每个晶体的掩码和边界框
    """
    
    def __init__(self, 
                 model_checkpoint: str = 'sam2_hiera_large.pt',
                 device: str = 'cuda'):
        """
        Args:
            model_checkpoint: SAM 2 模型检查点路径
            device: 计算设备
        """
        self.device = device
        self.model_checkpoint = model_checkpoint
        
        # 加载 SAM 2 模型 (需要安装 sam2 库)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            
            # 构建 SAM 2 模型
            self.model = build_sam2(model_checkpoint)
            self.predictor = SAM2ImagePredictor(self.model)
            self.is_available = True
            print(f"SAM 2 模型已加载：{model_checkpoint}")
        except ImportError:
            print("警告：SAM 2 未安装，使用模拟模式")
            self.model = None
            self.predictor = None
            self.is_available = False
    
    def predict(self, 
                image: np.ndarray,
                input_boxes: Optional[np.ndarray] = None,
                input_points: Optional[np.ndarray] = None,
                input_labels: Optional[np.ndarray] = None) -> Dict:
        """
        执行实例分割预测
        
        Args:
            image: 输入图像 (H, W, C)
            input_boxes: 可选的输入边界框 [N, 4]
            input_points: 可选的输入点 [N, 2]
            input_labels: 点的标签 [N] (1=前景，0=背景)
            
        Returns:
            results: 分割结果字典
                    {
                        'masks': 掩码数组 [N, H, W],
                        'boxes': 边界框 [N, 4],
                        'scores': 置信度分数 [N]
                    }
        """
        if not self.is_available:
            # 模拟模式：返回空结果
            return {
                'masks': np.zeros((0, image.shape[0], image.shape[1]), dtype=np.uint8),
                'boxes': np.zeros((0, 4)),
                'scores': np.zeros(0)
            }
        
        # 设置图像
        self.predictor.set_image(image)
        
        # 如果有提示（框或点），使用提示进行预测
        if input_boxes is not None:
            masks, scores, logits = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False
            )
        elif input_points is not None:
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=None,
                multimask_output=False
            )
        else:
            # 自动模式：对整个图像进行分割
            masks, scores, logits = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=None,
                multimask_output=True
            )
        
        # 处理结果
        if len(masks.shape) == 2:
            masks = masks[None, ...]
        
        results = {
            'masks': masks.astype(np.uint8),
            'boxes': self._masks_to_boxes(masks),
            'scores': scores if isinstance(scores, np.ndarray) else np.array([scores])
        }
        
        return results
    
    @staticmethod
    def _masks_to_boxes(masks: np.ndarray) -> np.ndarray:
        """
        从掩码提取边界框
        
        Args:
            masks: 掩码数组 [N, H, W]
            
        Returns:
            boxes: 边界框 [N, 4] (x_min, y_min, x_max, y_max)
        """
        N = masks.shape[0]
        boxes = np.zeros((N, 4))
        
        for i in range(N):
            mask = masks[i]
            coords = np.column_stack(np.where(mask > 0))
            
            if len(coords) > 0:
                y_min, x_min = coords.min(axis=0)
                y_max, x_max = coords.max(axis=0)
                boxes[i] = [x_min, y_min, x_max, y_max]
        
        return boxes
    
    def batch_predict(self,
                      images: List[np.ndarray],
                      filter_small_objects: bool = True,
                      min_area: float = 2.0) -> List[Dict]:
        """
        批量预测
        
        Args:
            images: 图像列表
            filter_small_objects: 是否过滤小物体
            min_area: 最小面积阈值 (μm²)
            
        Returns:
            all_results: 所有图像的分割结果
        """
        all_results = []
        
        for img in images:
            results = self.predict(img)
            
            # 过滤小物体
            if filter_small_objects:
                valid_indices = self._filter_by_area(results['masks'], min_area)
                results['masks'] = results['masks'][valid_indices]
                results['boxes'] = results['boxes'][valid_indices]
                results['scores'] = results['scores'][valid_indices]
            
            all_results.append(results)
        
        return all_results
    
    def _filter_by_area(self, 
                        masks: np.ndarray, 
                        min_area: float,
                        pixel_to_um: float = 0.1) -> np.ndarray:
        """
        根据面积过滤掩码
        
        Args:
            masks: 掩码数组 [N, H, W]
            min_area: 最小面积 (μm²)
            pixel_to_um: 像素到微米的转换系数
            
        Returns:
            valid_indices: 有效掩码的索引
        """
        N = masks.shape[0]
        valid_indices = []
        
        for i in range(N):
            area_pixels = masks[i].sum()
            area_um2 = area_pixels * (pixel_to_um ** 2)
            
            if area_um2 >= min_area:
                valid_indices.append(i)
        
        return np.array(valid_indices, dtype=np.int64)
    
    def extract_crystal_regions(self,
                                 image: np.ndarray,
                                 results: Dict) -> List[np.ndarray]:
        """
        提取单个晶体区域
        
        Args:
            image: 原始图像
            results: 分割结果
            
        Returns:
            crystal_images: 单个晶体的图像列表
        """
        crystal_images = []
        
        for i in range(len(results['masks'])):
            mask = results['masks'][i]
            x_min, y_min, x_max, y_max = results['boxes'][i].astype(int)
            
            # 提取 ROI
            roi = image[y_min:y_max, x_min:x_max]
            masked_roi = roi * mask[y_min:y_max, x_min:x_max, None]
            
            crystal_images.append(masked_roi)
        
        return crystal_images


class AutomaticMaskGenerator:
    """
    自动掩码生成器
    基于 SAM 2 的全自动分割流程
    """
    
    def __init__(self, segmenter: SAM2Segmenter):
        """
        Args:
            segmenter: SAM 2 分割器
        """
        self.segmenter = segmenter
    
    def generate(self,
                 image: np.ndarray,
                 points_per_side: int = 32,
                 pred_iou_thresh: float = 0.88,
                 stability_score_thresh: float = 0.95) -> List[Dict]:
        """
        自动生成掩码
        
        Args:
            image: 输入图像
            points_per_side: 每边的采样点数
            pred_iou_thresh: IoU 阈值
            stability_score_thresh: 稳定性分数阈值
            
        Returns:
            annotations: 注释列表
        """
        if not self.segmenter.is_available:
            return []
        
        # 使用 SAM 2 的自动掩码生成功能
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            
            mask_generator = SAM2AutomaticMaskGenerator(
                model=self.segmenter.model,
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
            )
            
            annotations = mask_generator.generate(image)
            return annotations
        
        except Exception as e:
            print(f"自动掩码生成失败：{e}")
            return []


def create_segmenter(model_path: Optional[str] = None) -> SAM2Segmenter:
    """
    工厂函数：创建分割器实例
    
    Args:
        model_path: 模型路径
        
    Returns:
        segmenter: SAM 2 分割器
    """
    if model_path is None:
        model_path = 'sam2_hiera_large.pt'
    
    return SAM2Segmenter(model_checkpoint=model_path)
