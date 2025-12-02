# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify, send_file, Response, render_template
from pathlib import Path
import numpy as np
import time
import io
import base64
import cv2
import json

PROJECT_ROOT = Path(__file__).parent.resolve()
MODELS_DIR = PROJECT_ROOT / "models"
INPUT_DIR = PROJECT_ROOT / "input"

app = Flask(__name__)

# 模型配置
AVAILABLE_MODELS = {
    'yolov8n': {
        'name': 'YOLOv8n (Fast)',
        'ms_id': 'keremberke/yolov8n-building-segmentation',
        'path': MODELS_DIR / 'keremberke' / 'yolov8n-building-segmentation' / 'yolov8n-building-segmentation.pt'
    },
    'yolov8m': {
        'name': 'YOLOv8m (Balanced)',
        'ms_id': 'keremberke/yolov8m-building-segmentation',
        'path': MODELS_DIR / 'keremberke' / 'yolov8m-building-segmentation' / 'yolov8m-building-segmentation.pt'
    }
}

# 缓存已加载的模型
_loaded_models = {}
_current_model_id = 'yolov8n'  # 默认模型

# 设备配置
import torch
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# 全局进度状态
progress_state = {"progress": 0, "message": "Ready", "done": False}

def download_model(model_id):
    """从 ModelScope 下载模型"""
    model_info = AVAILABLE_MODELS.get(model_id)
    if not model_info:
        raise ValueError(f"Unknown model: {model_id}")
    
    # 检查本地是否已有模型
    # 优先检查配置的路径
    if model_info['path'].exists():
        return model_info['path']
    
    # 检查目录下是否有 best.pt (兼容旧版)
    old_path = model_info['path'].parent / 'best.pt'
    if old_path.exists():
        return old_path

    print(f"Downloading {model_info['ms_id']} from ModelScope...")
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("Installing modelscope...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "modelscope"])
        from modelscope import snapshot_download
    
    model_info['path'].parent.mkdir(parents=True, exist_ok=True)
    
    # 下载模型
    model_dir = snapshot_download(
        model_info['ms_id'],
        cache_dir=str(MODELS_DIR)
    )
    print(f"Downloaded to {model_dir}")
    
    # 查找 .pt 文件
    model_dir_path = Path(model_dir)
    pt_files = list(model_dir_path.glob("*.pt"))
    
    if pt_files:
        return pt_files[0]
        
    return model_info['path']

def get_model(model_id=None):
    global _loaded_models, _current_model_id
    
    if model_id is None:
        model_id = _current_model_id
    
    if model_id not in _loaded_models:
        from ultralytics import YOLO
        import torch
        
        model_path = download_model(model_id)
        print(f"Loading {model_id} from {model_path}...")
        
        _loaded_models[model_id] = YOLO(str(model_path))
        
        if DEVICE == 0:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            for _ in range(3):
                _loaded_models[model_id].predict(dummy, device=DEVICE, half=True, verbose=False)
            print(f"[OK] {model_id} GPU ready")
    
    _current_model_id = model_id
    return _loaded_models[model_id]

@app.route('/models')
def list_models():
    """返回可用模型列表"""
    models = []
    for model_id, info in AVAILABLE_MODELS.items():
        models.append({
            'id': model_id,
            'name': info['name'],
            'available': info['path'].exists(),
            'current': model_id == _current_model_id
        })
    return jsonify(models)

@app.route('/progress')
def progress():
    """轮询获取进度"""
    return jsonify(progress_state)

def update_progress(progress, message):
    global progress_state
    progress_state = {"progress": progress, "message": message, "done": False}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    global progress_state
    progress_state = {"progress": 0, "message": "Starting...", "done": False}
    
    start = time.time()
    try:
        update_progress(5, "读取图像...")
        file = request.files['file']
        conf = float(request.form.get('conf', 0.5))
        use_sahi = request.form.get('use_sahi') == 'true'
        model_id = request.form.get('model', 'yolov8n')
        slice_size = int(request.form.get('slice_size', 1024))
        overlap_ratio = float(request.form.get('overlap', 0.15))
        
        # 读取图片
        filename = file.filename.lower()
        
        if filename.endswith(('.tif', '.tiff')):
            # 保存临时文件用于 rasterio 读取（支持流式）
            import tempfile
            import rasterio
            
            update_progress(8, "加载 TIF 文件...")
            with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
                tmp_path = tmp.name
                file.save(tmp_path)
            
            with rasterio.open(tmp_path) as src:
                h, w = src.height, src.width
                print(f"[detect] TIF size: {w}x{h}, bands: {src.count}, dtype: {src.dtypes[0]}")
                update_progress(10, f"图像尺寸: {w}x{h}")
                
                # 读取 RGB (rasterio 是 CHW 格式)
                if src.count >= 3:
                    img = np.stack([src.read(i+1) for i in range(3)], axis=-1)  # HWC
                else:
                    band = src.read(1)
                    img = np.stack([band] * 3, axis=-1)
            
            # 删除临时文件
            import os
            os.unlink(tmp_path)
        else:
            from PIL import Image
            img = np.array(Image.open(file).convert('RGB'))
            h, w = img.shape[:2]
        
        print(f"[detect] 图像加载: {w}x{h}, shape: {img.shape}, dtype: {img.dtype}")
        
        # 归一化到 uint8
        if img.dtype != np.uint8:
            update_progress(12, "归一化...")
            img = ((img.astype(np.float32) - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        
        t1 = time.time()
        polygons = []  # 存储所有检测到的多边形轮廓
        
        if use_sahi:
            # ============ 高性能 SAHI 推理 ============
            from ultralytics import YOLO
            update_progress(15, f"加载模型 {model_id}...")
            model = get_model(model_id)
            
            # 使用用户设置的切片参数
            stride = int(slice_size * (1 - overlap_ratio))
            
            # 计算切片
            tiles = []
            coords = []
            for y in range(0, h, stride):
                for x in range(0, w, stride):
                    x2 = min(x + slice_size, w)
                    y2 = min(y + slice_size, h)
                    tile = img[y:y2, x:x2]
                    
                    # 填充到 slice_size
                    if tile.shape[0] < slice_size or tile.shape[1] < slice_size:
                        padded = np.zeros((slice_size, slice_size, 3), dtype=np.uint8)
                        padded[:tile.shape[0], :tile.shape[1]] = tile
                        tile = padded
                    
                    tiles.append(tile)
                    coords.append((x, y, x2, y2))
            
            total_tiles = len(tiles)
            n_cols = (w + stride - 1) // stride
            n_rows = (h + stride - 1) // stride
            update_progress(20, f"处理 {total_tiles} 个分块 ({n_cols}x{n_rows})...")
            print(f"[SAHI] slice_size={slice_size}, overlap={overlap_ratio}, tiles={total_tiles}, batch处理...")
            
            # ========== BATCH 推理（GPU 满载）==========
            batch_size = 16  # RTX 5090 可以开更大
            all_results = []
            
            for i in range(0, total_tiles, batch_size):
                batch = tiles[i:i+batch_size]
                batch_coords = coords[i:i+batch_size]
                
                pct = 20 + int(70 * (i + len(batch)) / total_tiles)
                update_progress(pct, f"批次 {i//batch_size + 1}/{(total_tiles + batch_size - 1)//batch_size}...")
                
                # 批量推理
                results = model.predict(
                    source=batch,
                    conf=conf,
                    iou=0.7,
                    imgsz=slice_size,
                    device=DEVICE,
                    half=(DEVICE==0),
                    verbose=False,
                    max_det=100,
                    retina_masks=True  # 开启全分辨率 mask
                )
                
                for r, (x, y, x2, y2) in zip(results, batch_coords):
                    if r.boxes is not None and len(r.boxes):
                        all_results.append((r, x, y))
            
            update_progress(92, "提取多边形...")
            print(f"[SAHI] 推理完成, {len(all_results)} 个分块有检测结果")
            
            # 提取多边形轮廓（用于 SVG 矢量显示）
            count = 0
            for r, ox, oy in all_results:
                if r.masks is not None:
                    masks = r.masks.data.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else [1.0] * len(masks)
                    
                    for mask, conf_val in zip(masks, confs):
                        mh, mw = mask.shape
                        dst_y2 = min(oy + mh, h)
                        dst_x2 = min(ox + mw, w)
                        src_h = dst_y2 - oy
                        src_w = dst_x2 - ox
                        
                        mask_crop = (mask[:src_h, :src_w] > 0.5).astype(np.uint8) * 255
                        
                        if mask_crop.any():
                            # 提取轮廓
                            contours, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            for contour in contours:
                                if len(contour) >= 3:
                                    # 简化轮廓减少点数（epsilon 越小越精确）
                                    epsilon = 0 * cv2.arcLength(contour, True)
                                    approx = cv2.approxPolyDP(contour, epsilon, True)
                                    
                                    # 转换为原图坐标
                                    points = []
                                    for pt in approx:
                                        px, py = pt[0]
                                        points.append([int(px + ox), int(py + oy)])
                                    
                                    if len(points) >= 3:
                                        polygons.append({
                                            'points': points,
                                            'conf': float(conf_val)
                                        })
                                        count += 1
                
                # 如果没有 masks，用 boxes
                elif r.boxes is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    for box, conf_val in zip(boxes, confs):
                        x1, y1, x2, y2 = box.astype(int)
                        x1, y1, x2, y2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy
                        polygons.append({
                            'points': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                            'conf': float(conf_val)
                        })
                        count += 1
            
            update_progress(98, f"完成! 检测到 {count} 个建筑物")
            
        else:
            # ============ 普通模式 ============
            update_progress(30, f"加载模型 {model_id}...")
            model = get_model(model_id)
            update_progress(40, "执行 YOLO 推理...")
            
            # 根据图像大小选择合适的推理尺寸
            infer_size = 1024 if max(h, w) > 1000 else 640
            
            results = model.predict(
                source=img,
                conf=conf,  # 使用用户设置的置信度
                iou=0.7,
                imgsz=infer_size,
                max_det=300,
                device=DEVICE,
                half=(DEVICE==0),
                verbose=False,
                retina_masks=True  # 开启全分辨率 mask
            )
            
            update_progress(90, "提取多边形...")
            count = 0
            
            print(f"[Normal] 图像: {w}x{h}, infer_size={infer_size}")
            print(f"[Normal] 结果: boxes={results[0].boxes is not None}, masks={results[0].masks is not None}")
            if results[0].boxes is not None:
                print(f"[Normal] 检测到 {len(results[0].boxes)} 个目标")
            
            if results and results[0].masks is not None:
                masks = results[0].masks.data.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                
                # mask 尺寸可能和原图不同，需要计算缩放比例
                mask_h, mask_w = masks[0].shape
                scale_x = w / mask_w
                scale_y = h / mask_h
                print(f"[Normal] Mask shape: {mask_w}x{mask_h}, scale: {scale_x:.2f}x{scale_y:.2f}")
                
                for mask, conf_val in zip(masks, confs):
                    mask_uint8 = (mask > 0.5).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    for contour in contours:
                        if len(contour) >= 3:
                            # 直接使用轮廓点，不简化
                            points = [[int(pt[0][0] * scale_x), int(pt[0][1] * scale_y)] for pt in contour]
                            
                            if len(points) >= 3:
                                polygons.append({
                                    'points': points,
                                    'conf': float(conf_val)
                                })
                                count += 1
                                
            elif results and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                for box, conf_val in zip(boxes, confs):
                    x1, y1, x2, y2 = box.astype(int)
                    polygons.append({
                        'points': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        'conf': float(conf_val)
                    })
                    count += 1
            
            update_progress(98, f"完成! 检测到 {count} 个建筑物")
        
        t2 = time.time()
        
        update_progress(95, "编码图像...")
        
        # 转 base64（原图，不画标注）
        from PIL import Image as PILImage
        
        # 计算缩放比例
        max_output = 4000
        out_img = img  # 使用原图
        oh, ow = out_img.shape[:2]
        img_scale = 1.0
        if max(oh, ow) > max_output:
            img_scale = max_output / max(oh, ow)
            out_img = cv2.resize(out_img, (int(ow * img_scale), int(oh * img_scale)))
        
        pil_img = PILImage.fromarray(out_img)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # 缩放多边形坐标以匹配输出图像
        scaled_polygons = []
        for poly in polygons:
            scaled_points = [[int(p[0] * img_scale), int(p[1] * img_scale)] for p in poly['points']]
            scaled_polygons.append({
                'points': scaled_points,
                'conf': poly['conf']
            })
        
        elapsed = time.time() - start
        print(f"[detect] 推理={t2-t1:.2f}s 总计={elapsed:.2f}s count={count} polygons={len(scaled_polygons)}")
        
        progress_state = {"progress": 100, "message": "完成!", "done": True}
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'polygons': scaled_polygons,
            'imageWidth': out_img.shape[1],
            'imageHeight': out_img.shape[0],
            'count': count,
            'time': f'{elapsed:.2f}'
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        progress_state = {"progress": 0, "message": f"错误: {str(e)}", "done": True}
        return jsonify({'success': False, 'error': str(e), 'trace': traceback.format_exc()})

if __name__ == '__main__':
    print("正在加载模型...")
    get_model()
    print("服务已启动: http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
