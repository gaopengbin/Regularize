# -*- coding: utf-8 -*-
"""
建筑物提取与规整化 - Flask Web 应用
YOLO 检测 + 掩膜规整化
"""

import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify, render_template
import numpy as np
import cv2
import time
import io
import base64
import tempfile

# 项目路径
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT / "projectRegularization"))

import torch
from skimage import io as skio, measure

app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))

# ============ 全局配置 ============
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# 模型缓存
_yolo_model = None
_reg_encoder = None
_reg_generator = None

# 进度状态
progress_state = {"progress": 0, "message": "就绪", "done": False}


def update_progress(progress, message):
    global progress_state
    progress_state = {"progress": progress, "message": message, "done": progress >= 100}


# ============ 模型加载 ============
def load_yolo_model():
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model
    
    from ultralytics import YOLO
    
    models_dir = PROJECT_ROOT / "GIS-AI-YOLO/models"
    pt_files = list(models_dir.rglob("*.pt")) if models_dir.exists() else []
    
    if pt_files:
        model_path = str(pt_files[0])
        print(f"[YOLO] 使用本地模型: {model_path}")
    else:
        model_path = "keremberke/yolov8n-building-segmentation"
        print(f"[YOLO] 从 HuggingFace 下载模型...")
    
    _yolo_model = YOLO(model_path)
    print("[YOLO] 模型加载完成")
    return _yolo_model


def load_regularization_model():
    global _reg_encoder, _reg_generator
    if _reg_encoder is not None:
        return _reg_encoder, _reg_generator
    
    from models import GeneratorResNet, Encoder
    
    encoder_path = PROJECT_ROOT / "projectRegularization/saved_models_gan/E140000_e1"
    generator_path = PROJECT_ROOT / "projectRegularization/saved_models_gan/E140000_net"
    
    _reg_encoder = Encoder()
    _reg_generator = GeneratorResNet()
    
    _reg_generator.load_state_dict(torch.load(generator_path, map_location=DEVICE))
    _reg_encoder.load_state_dict(torch.load(encoder_path, map_location=DEVICE))
    
    _reg_encoder = _reg_encoder.to(DEVICE).eval()
    _reg_generator = _reg_generator.to(DEVICE).eval()
    
    print(f"[Regularization] 模型加载完成 (device: {DEVICE})")
    return _reg_encoder, _reg_generator


# ============ 图像处理函数 ============
def to_categorical(y, num_classes=2):
    y = np.array(y, dtype='int')
    input_shape = y.shape
    y = y.ravel()
    n = y.shape[0]
    categorical = np.zeros((n, num_classes), dtype='float32')
    categorical[np.arange(n), y] = 1
    return np.reshape(categorical, input_shape + (num_classes,))


def fix_limits(i_min, i_max, j_min, j_max, min_image_size=256):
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


def predict_building(rgb, mask, encoder, generator):
    Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    
    mask_cat = to_categorical(mask, 2)
    rgb = rgb[np.newaxis, :, :, :]
    mask_cat = mask_cat[np.newaxis, :, :, :]
    
    rgb_tensor = Tensor(rgb).permute(0, 3, 1, 2) / 255.0
    mask_tensor = Tensor(mask_cat).permute(0, 3, 1, 2)
    
    with torch.no_grad():
        pred = generator(encoder([rgb_tensor, mask_tensor]))
    
    pred = pred.permute(0, 2, 3, 1).cpu().numpy()
    return np.argmax(pred[0, :, :, :], axis=-1)


def extract_yolo_mask(rgb, confidence=0.35, use_sahi=False, slice_size=1024, overlap_ratio=0.15):
    """YOLO 提取建筑物掩膜"""
    model = load_yolo_model()
    
    h, w = rgb.shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    num_buildings = 0
    
    if use_sahi:
        # ============ SAHI 切片推理模式 ============
        stride = int(slice_size * (1 - overlap_ratio))
        
        # 计算切片
        tiles = []
        coords = []
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                x2 = min(x + slice_size, w)
                y2 = min(y + slice_size, h)
                tile = rgb[y:y2, x:x2]
                
                # 填充到 slice_size
                if tile.shape[0] < slice_size or tile.shape[1] < slice_size:
                    padded = np.zeros((slice_size, slice_size, 3), dtype=np.uint8)
                    padded[:tile.shape[0], :tile.shape[1]] = tile
                    tile = padded
                
                tiles.append(tile)
                coords.append((x, y, x2, y2))
        
        total_tiles = len(tiles)
        print(f"[SAHI] slice_size={slice_size}, overlap={overlap_ratio}, tiles={total_tiles}")
        
        # 批量推理
        batch_size = 8
        for i in range(0, total_tiles, batch_size):
            batch = tiles[i:i+batch_size]
            batch_coords = coords[i:i+batch_size]
            
            results = model.predict(
                source=batch,
                conf=confidence,
                iou=0.7,
                imgsz=slice_size,
                device=DEVICE,
                verbose=False,
                max_det=100,
                retina_masks=True
            )
            
            for r, (ox, oy, ox2, oy2) in zip(results, batch_coords):
                if r.masks is not None:
                    for mask in r.masks.data:
                        mask_np = mask.cpu().numpy()
                        mh, mw = mask_np.shape
                        
                        dst_y2 = min(oy + mh, h)
                        dst_x2 = min(ox + mw, w)
                        src_h = dst_y2 - oy
                        src_w = dst_x2 - ox
                        
                        mask_crop = (mask_np[:src_h, :src_w] > 0.5).astype(np.uint8) * 255
                        combined_mask[oy:dst_y2, ox:dst_x2] = np.maximum(
                            combined_mask[oy:dst_y2, ox:dst_x2], mask_crop
                        )
                        num_buildings += 1
        
        print(f"[SAHI] 检测到 {num_buildings} 个建筑物")
    else:
        # ============ 普通模式 ============
        # 保存临时文件
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        
        results = model.predict(
            source=tmp_path,
            conf=confidence,
            retina_masks=True,
            verbose=False
        )
        
        os.remove(tmp_path)
        
        if results and len(results) > 0:
            result = results[0]
            if result.masks is not None:
                num_buildings = len(result.masks)
                for mask in result.masks.data:
                    mask_np = mask.cpu().numpy()
                    mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
                    combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8) * 255)
    
    return combined_mask, num_buildings


def regularize_mask(rgb, mask, progress_callback=None):
    """规整化掩膜"""
    encoder, generator = load_regularization_model()
    
    ins_segmentation = np.uint16(measure.label(mask, background=0))
    max_instance = np.amax(ins_segmentation)
    
    if max_instance == 0:
        return mask, 0
    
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
    
    for ins in range(1, max_instance + 1):
        if progress_callback:
            progress_callback(ins, max_instance)
        
        indices = np.argwhere(ins_segmentation == ins)
        building_size = indices.shape[0]
        
        if building_size > 10:
            i_min, i_max = np.amin(indices[:, 0]), np.amax(indices[:, 0])
            j_min, j_max = np.amin(indices[:, 1]), np.amax(indices[:, 1])
            
            i_min, i_max, j_min, j_max = fix_limits(i_min, i_max, j_min, j_max)
            
            building_mask = np.copy(ins_segmentation[i_min:i_max, j_min:j_max] == ins)
            rgb_crop = np.copy(rgb_padded[i_min:i_max, j_min:j_max, :])
            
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
            
            pred = predict_building(rgb_crop, building_mask, encoder, generator)
            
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
    result = (result > 0).astype(np.uint8) * 255
    
    num_reg = len(np.unique(measure.label(result, background=0))) - 1
    return result, num_reg


def mask_to_polygons(mask):
    """将掩膜转换为多边形"""
    polygons = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        if len(contour) >= 3:
            epsilon = 0.002 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            points = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]
            if len(points) >= 3:
                polygons.append({'points': points})
    
    return polygons


# ============ Flask 路由 ============
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/progress')
def get_progress():
    return jsonify(progress_state)


@app.route('/detect', methods=['POST'])
def detect():
    global progress_state
    progress_state = {"progress": 0, "message": "开始处理...", "done": False}
    
    start_time = time.time()
    
    try:
        # 读取参数
        file = request.files.get('file')
        if not file:
            return jsonify({'success': False, 'error': '请上传图像文件'})
        
        confidence = float(request.form.get('confidence', 0.35))
        run_yolo = request.form.get('run_yolo', 'true') == 'true'
        run_reg = request.form.get('run_reg', 'false') == 'true'
        use_sahi = request.form.get('use_sahi', 'false') == 'true'
        slice_size = int(request.form.get('slice_size', 1024))
        overlap_ratio = float(request.form.get('overlap', 0.15))
        
        update_progress(5, "读取图像...")
        
        # 读取图像
        filename = file.filename.lower()
        if filename.endswith(('.tif', '.tiff')):
            with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
                tmp_path = tmp.name
                file.save(tmp_path)
            rgb = skio.imread(tmp_path)
            os.remove(tmp_path)
        else:
            from PIL import Image
            rgb = np.array(Image.open(file).convert('RGB'))
        
        # 处理 RGBA
        if len(rgb.shape) == 3 and rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        
        # 归一化
        if rgb.dtype != np.uint8:
            rgb = ((rgb.astype(np.float32) - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
        
        h, w = rgb.shape[:2]
        print(f"[Process] 图像尺寸: {w}x{h}")
        
        yolo_polygons = []
        reg_polygons = []
        yolo_mask = None
        yolo_count = 0
        reg_count = 0
        
        # Step 1: YOLO 检测
        if run_yolo:
            mode_str = "SAHI" if use_sahi else "普通"
            update_progress(15, f"YOLO 检测中 ({mode_str}模式)...")
            yolo_mask, yolo_count = extract_yolo_mask(
                rgb, confidence, 
                use_sahi=use_sahi, 
                slice_size=slice_size, 
                overlap_ratio=overlap_ratio
            )
            yolo_polygons = mask_to_polygons(yolo_mask)
            update_progress(50, f"YOLO 检测完成: {yolo_count} 个建筑物")
            print(f"[YOLO] ({mode_str}模式) 检测到 {yolo_count} 个建筑物")
        
        # Step 2: 规整化
        if run_reg and yolo_mask is not None:
            update_progress(55, "规整化处理中...")
            
            def reg_progress(current, total):
                pct = 55 + int(40 * current / total)
                update_progress(pct, f"规整化建筑物 {current}/{total}")
            
            reg_mask, reg_count = regularize_mask(rgb, yolo_mask, reg_progress)
            reg_polygons = mask_to_polygons(reg_mask)
            update_progress(95, f"规整化完成: {reg_count} 个建筑物")
            print(f"[Reg] 规整化 {reg_count} 个建筑物")
        
        # 编码图像
        update_progress(98, "生成结果...")
        
        from PIL import Image as PILImage
        max_output = 4000
        out_img = rgb
        img_scale = 1.0
        
        if max(h, w) > max_output:
            img_scale = max_output / max(h, w)
            out_img = cv2.resize(rgb, (int(w * img_scale), int(h * img_scale)))
        
        pil_img = PILImage.fromarray(out_img)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # 缩放多边形
        def scale_polygons(polygons, scale):
            return [{'points': [[int(p[0] * scale), int(p[1] * scale)] for p in poly['points']]} for poly in polygons]
        
        yolo_polygons = scale_polygons(yolo_polygons, img_scale)
        reg_polygons = scale_polygons(reg_polygons, img_scale)
        
        elapsed = time.time() - start_time
        update_progress(100, "完成!")
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'imageWidth': out_img.shape[1],
            'imageHeight': out_img.shape[0],
            'yoloPolygons': yolo_polygons,
            'regPolygons': reg_polygons,
            'yoloCount': yolo_count,
            'regCount': reg_count,
            'time': f'{elapsed:.2f}'
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        update_progress(0, f"错误: {str(e)}")
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    # 确保模板目录存在
    templates_dir = PROJECT_ROOT / "templates"
    templates_dir.mkdir(exist_ok=True)
    
    print("=" * 50)
    print("  建筑物提取与规整化 - Web 界面")
    print("  http://127.0.0.1:7860")
    print("=" * 50)
    
    app.run(host='127.0.0.1', port=7860, debug=False, threaded=True)
