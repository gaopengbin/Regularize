# -*- coding: utf-8 -*-
"""
建筑物提取与规整化 Pipeline
YOLO 检测 → 掩膜规整化

用法:
    python pipeline.py --input <image_path> --output <output_dir>
    python pipeline.py --input ./input/test.tif --output ./output
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from skimage import io, measure
from tqdm import tqdm

# 添加子项目路径
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT / "projectRegularization"))
sys.path.insert(0, str(PROJECT_ROOT / "GIS-AI-YOLO"))

# 导入规整化模块
import torch
from models import GeneratorResNet, Encoder


class BuildingPipeline:
    """建筑物提取与规整化流水线"""
    
    def __init__(self, 
                 yolo_model_path=None,
                 reg_encoder_path=None,
                 reg_generator_path=None,
                 confidence=0.35,
                 device=None):
        """
        初始化流水线
        
        Args:
            yolo_model_path: YOLO模型路径，None则自动下载
            reg_encoder_path: 规整化Encoder模型路径
            reg_generator_path: 规整化Generator模型路径
            confidence: YOLO置信度阈值
            device: 计算设备 (cuda/cpu)
        """
        self.confidence = confidence
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 默认模型路径
        if reg_encoder_path is None:
            reg_encoder_path = PROJECT_ROOT / "projectRegularization/saved_models_gan/E140000_e1"
        if reg_generator_path is None:
            reg_generator_path = PROJECT_ROOT / "projectRegularization/saved_models_gan/E140000_net"
        
        self.reg_encoder_path = Path(reg_encoder_path)
        self.reg_generator_path = Path(reg_generator_path)
        self.yolo_model_path = yolo_model_path
        
        # 延迟加载模型
        self.yolo_model = None
        self.reg_encoder = None
        self.reg_generator = None
    
    def _load_yolo_model(self):
        """加载YOLO模型"""
        if self.yolo_model is not None:
            return
        
        from ultralytics import YOLO
        
        if self.yolo_model_path and Path(self.yolo_model_path).exists():
            model_path = self.yolo_model_path
        else:
            # 搜索本地模型
            models_dir = PROJECT_ROOT / "GIS-AI-YOLO/models"
            pt_files = list(models_dir.rglob("*.pt")) if models_dir.exists() else []
            
            if pt_files:
                model_path = str(pt_files[0])
                print(f"[YOLO] 使用本地模型: {model_path}")
            else:
                # 从 HuggingFace 下载
                print("[YOLO] 正在从 HuggingFace 下载模型...")
                model_path = "keremberke/yolov8n-building-segmentation"
        
        self.yolo_model = YOLO(model_path)
        print(f"[YOLO] 模型加载完成")
    
    def _load_regularization_model(self):
        """加载规整化模型"""
        if self.reg_encoder is not None:
            return
        
        print(f"[Regularization] 加载模型...")
        
        self.reg_encoder = Encoder()
        self.reg_generator = GeneratorResNet()
        
        self.reg_generator.load_state_dict(
            torch.load(self.reg_generator_path, map_location=self.device)
        )
        self.reg_encoder.load_state_dict(
            torch.load(self.reg_encoder_path, map_location=self.device)
        )
        
        self.reg_encoder = self.reg_encoder.to(self.device)
        self.reg_generator = self.reg_generator.to(self.device)
        self.reg_encoder.eval()
        self.reg_generator.eval()
        
        print(f"[Regularization] 模型加载完成 (device: {self.device})")
    
    def extract_buildings_yolo(self, image_path):
        """
        使用YOLO提取建筑物掩膜
        
        Args:
            image_path: 输入图像路径
            
        Returns:
            rgb: RGB图像数组
            mask: 二值掩膜数组 (0/255)
        """
        self._load_yolo_model()
        
        # 读取图像
        rgb = io.imread(str(image_path))
        if len(rgb.shape) == 3 and rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]  # RGBA -> RGB
        
        # 保存临时RGB图像供YOLO使用
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
        io.imsave(tmp_path, rgb)
        
        print(f"[YOLO] 正在检测建筑物...")
        
        # YOLO推理
        results = self.yolo_model.predict(
            source=tmp_path,
            conf=self.confidence,
            retina_masks=True,
            verbose=False
        )
        
        # 删除临时文件
        os.remove(tmp_path)
        
        # 合并所有建筑物掩膜
        h, w = rgb.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        if results and len(results) > 0:
            result = results[0]
            if result.masks is not None:
                num_buildings = len(result.masks)
                print(f"[YOLO] 检测到 {num_buildings} 个建筑物")
                
                for mask in result.masks.data:
                    mask_np = mask.cpu().numpy()
                    # 调整掩膜大小到原图尺寸
                    mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
                    combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8) * 255)
            else:
                print("[YOLO] 未检测到建筑物")
        
        return rgb, combined_mask
    
    def regularize_mask(self, rgb, mask, min_size=10):
        """
        对分割掩膜进行规整化
        
        Args:
            rgb: RGB图像数组
            mask: 分割掩膜 (0/255)
            min_size: 最小建筑物像素数
            
        Returns:
            regularized_mask: 规整化后的掩膜
        """
        self._load_regularization_model()
        
        # 转换为实例分割
        ins_segmentation = np.uint16(measure.label(mask, background=0))
        max_instance = np.amax(ins_segmentation)
        
        if max_instance == 0:
            print("[Regularization] 没有检测到建筑物实例")
            return mask
        
        print(f"[Regularization] 正在规整化 {max_instance} 个建筑物...")
        
        border = 256
        ins_segmentation = np.uint16(cv2.copyMakeBorder(
            ins_segmentation, border, border, border, border, 
            cv2.BORDER_CONSTANT, value=0
        ))
        rgb_padded = np.uint8(cv2.copyMakeBorder(
            rgb, border, border, border, border, 
            cv2.BORDER_CONSTANT, value=(0, 0, 0)
        ))
        
        regularization = np.zeros(ins_segmentation.shape, dtype=np.uint16)
        
        for ins in tqdm(range(1, max_instance + 1), desc="Regularization"):
            indices = np.argwhere(ins_segmentation == ins)
            building_size = indices.shape[0]
            
            if building_size > min_size:
                i_min, i_max = np.amin(indices[:, 0]), np.amax(indices[:, 0])
                j_min, j_max = np.amin(indices[:, 1]), np.amax(indices[:, 1])
                
                i_min, i_max, j_min, j_max = self._fix_limits(i_min, i_max, j_min, j_max)
                
                building_mask = np.copy(ins_segmentation[i_min:i_max, j_min:j_max] == ins)
                rgb_crop = np.copy(rgb_padded[i_min:i_max, j_min:j_max, :])
                
                # 处理大建筑物
                max_building_size = 1024
                rescaled = False
                scale_factor = 1.0
                
                if building_mask.shape[0] > max_building_size or building_mask.shape[1] > max_building_size:
                    scale_factor = max_building_size / max(building_mask.shape[0], building_mask.shape[1])
                    building_mask = cv2.resize(building_mask.astype(np.float32), None, 
                                               fx=scale_factor, fy=scale_factor, 
                                               interpolation=cv2.INTER_NEAREST)
                    rgb_crop = cv2.resize(rgb_crop, None, 
                                          fx=scale_factor, fy=scale_factor, 
                                          interpolation=cv2.INTER_LINEAR)
                    rescaled = True
                
                # 预测规整化掩膜
                pred = self._predict_building(rgb_crop, building_mask)
                
                if rescaled:
                    pred = cv2.resize(pred.astype(np.float32), 
                                      (j_max - j_min, i_max - i_min),
                                      interpolation=cv2.INTER_NEAREST)
                
                pred_indices = np.argwhere(pred != 0)
                if pred_indices.shape[0] > 0:
                    pred_indices[:, 0] += i_min
                    pred_indices[:, 1] += j_min
                    x, y = zip(*pred_indices)
                    regularization[x, y] = ins
        
        result = regularization[border:-border, border:-border]
        # 转换为语义掩膜
        result = (result > 0).astype(np.uint8) * 255
        
        return result
    
    def _fix_limits(self, i_min, i_max, j_min, j_max, min_image_size=256):
        """调整边界使其适合模型输入"""
        def closest_divisible_size(size, factor=4):
            while size % factor:
                size += 1
            return size
        
        height = i_max - i_min
        width = j_max - j_min
        
        if height < min_image_size:
            diff = min_image_size - height
        else:
            diff = closest_divisible_size(height) - height + 16
        i_min -= (diff // 2)
        i_max += (diff // 2 + diff % 2)
        
        if width < min_image_size:
            diff = min_image_size - width
        else:
            diff = closest_divisible_size(width) - width + 16
        j_min -= (diff // 2)
        j_max += (diff // 2 + diff % 2)
        
        return i_min, i_max, j_min, j_max
    
    def _to_categorical(self, y, num_classes=2):
        """转换为one-hot编码"""
        y = np.array(y, dtype='int')
        input_shape = y.shape
        y = y.ravel()
        n = y.shape[0]
        categorical = np.zeros((n, num_classes), dtype='float32')
        categorical[np.arange(n), y] = 1
        categorical = np.reshape(categorical, input_shape + (num_classes,))
        return categorical
    
    def _predict_building(self, rgb, mask):
        """使用规整化模型预测"""
        Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
        
        mask_cat = self._to_categorical(mask, 2)
        rgb = rgb[np.newaxis, :, :, :]
        mask_cat = mask_cat[np.newaxis, :, :, :]
        
        rgb_tensor = Tensor(rgb).permute(0, 3, 1, 2) / 255.0
        mask_tensor = Tensor(mask_cat).permute(0, 3, 1, 2)
        
        with torch.no_grad():
            pred = self.reg_generator(self.reg_encoder([rgb_tensor, mask_tensor]))
        
        pred = pred.permute(0, 2, 3, 1).cpu().numpy()
        pred = np.argmax(pred[0, :, :, :], axis=-1)
        
        return pred
    
    def process(self, image_path, output_dir=None, save_intermediate=True):
        """
        完整流水线处理
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            save_intermediate: 是否保存中间结果
            
        Returns:
            dict: 包含所有结果的字典
        """
        image_path = Path(image_path)
        
        if output_dir is None:
            output_dir = PROJECT_ROOT / "output"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = image_path.stem
        
        print(f"\n{'='*60}")
        print(f"  建筑物提取与规整化 Pipeline")
        print(f"  输入: {image_path}")
        print(f"{'='*60}\n")
        
        # Step 1: YOLO 检测
        print("[Step 1/2] YOLO 建筑物检测")
        rgb, yolo_mask = self.extract_buildings_yolo(image_path)
        
        if save_intermediate:
            yolo_output = output_dir / f"{base_name}_yolo_mask.png"
            io.imsave(str(yolo_output), yolo_mask)
            print(f"  保存YOLO掩膜: {yolo_output}")
        
        # Step 2: 规整化
        print("\n[Step 2/2] 掩膜规整化")
        regularized_mask = self.regularize_mask(rgb, yolo_mask)
        
        # 保存结果
        final_output = output_dir / f"{base_name}_regularized.png"
        io.imsave(str(final_output), regularized_mask)
        print(f"\n  保存规整化结果: {final_output}")
        
        # 生成对比图
        comparison = self._create_comparison(rgb, yolo_mask, regularized_mask)
        comparison_output = output_dir / f"{base_name}_comparison.png"
        io.imsave(str(comparison_output), comparison)
        print(f"  保存对比图: {comparison_output}")
        
        print(f"\n{'='*60}")
        print(f"  处理完成!")
        print(f"  输出目录: {output_dir}")
        print(f"{'='*60}\n")
        
        return {
            'rgb': rgb,
            'yolo_mask': yolo_mask,
            'regularized_mask': regularized_mask,
            'output_dir': output_dir
        }
    
    def _create_comparison(self, rgb, yolo_mask, regularized_mask):
        """创建对比图"""
        from skimage.segmentation import mark_boundaries
        
        # 确保RGB是3通道
        if len(rgb.shape) == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        
        # YOLO结果叠加
        yolo_overlay = mark_boundaries(rgb, yolo_mask > 0, color=(1, 0, 0), mode='thick')
        yolo_overlay = np.uint8(yolo_overlay * 255)
        
        # 规整化结果叠加
        reg_overlay = mark_boundaries(rgb, regularized_mask > 0, color=(0, 1, 0), mode='thick')
        reg_overlay = np.uint8(reg_overlay * 255)
        
        # 添加标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(yolo_overlay, "YOLO Detection", (10, 30), font, 1, (255, 0, 0), 2)
        cv2.putText(reg_overlay, "Regularized", (10, 30), font, 1, (0, 255, 0), 2)
        
        # 水平拼接
        comparison = np.concatenate([yolo_overlay, reg_overlay], axis=1)
        
        return comparison


def main():
    parser = argparse.ArgumentParser(description='建筑物提取与规整化 Pipeline')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='输入图像路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录 (默认: ./output)')
    parser.add_argument('--confidence', '-c', type=float, default=0.35,
                        help='YOLO置信度阈值 (默认: 0.35)')
    parser.add_argument('--no-intermediate', action='store_true',
                        help='不保存中间结果')
    
    args = parser.parse_args()
    
    pipeline = BuildingPipeline(confidence=args.confidence)
    pipeline.process(
        args.input, 
        output_dir=args.output,
        save_intermediate=not args.no_intermediate
    )


if __name__ == "__main__":
    main()
