# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path
import gradio as gr
from PIL import Image
import numpy as np
import time
import shutil

PROJECT_ROOT = Path(__file__).parent.resolve()
MODELS_DIR = PROJECT_ROOT / "models"
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
_model = None

import torch
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        pt_files = list(MODELS_DIR.rglob("*.pt"))
        if not pt_files:
            raise FileNotFoundError("no model")
        _model = YOLO(str(pt_files[0]))
        if DEVICE == 0:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            for _ in range(3):
                _model.predict(dummy, device=DEVICE, half=True, verbose=False)
            print("[OK] GPU ready")
    return _model

def detect(input_image, confidence):
    if input_image is None:
        return None, "upload image"
    start = time.time()
    try:
        model = get_model()
        if isinstance(input_image, np.ndarray):
            img = input_image.copy()
        else:
            img = np.array(input_image)
        
        # 确保 3 通道 uint8
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]  # RGBA -> RGB
        elif len(img.shape) == 3 and img.shape[2] > 4:
            img = img[:, :, :3]  # 多光谱取前3通道
        
        if img.dtype != np.uint8:
            img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        
        t1 = time.time()
        # 优化参数：提高 conf 和 iou，限制检测数量
        results = model.predict(
            source=img, 
            conf=max(confidence, 0.4),  # 至少 0.4
            iou=0.7,      # 高 IoU 减少 NMS 计算
            imgsz=640, 
            max_det=100,  # 限制最大检测数
            device=DEVICE, 
            half=(DEVICE==0), 
            verbose=False
        )
        t2 = time.time()
        
        count = 0
        if results and results[0].masks is not None:
            count = len(results[0].masks)
            out_img = results[0].plot()[:, :, ::-1]
        else:
            out_img = img
        
        elapsed = time.time() - start
        print(f"[predict] {t2-t1:.2f}s [total] {elapsed:.2f}s count={count}")
        return out_img, f"### Result\n- Buildings: {count}\n- Time: {elapsed:.2f}s"
    except Exception as e:
        import traceback
        return None, f"Error: {e}\n{traceback.format_exc()}"

def load_tif(file):
    if file is None:
        return None
    try:
        file_path = file.name if hasattr(file, 'name') else str(file)
        file_name = Path(file_path).name
        local_path = INPUT_DIR / file_name
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, local_path)
        suffix = local_path.suffix.lower()
        if suffix in ['.tif', '.tiff']:
            import tifffile
            img = tifffile.imread(str(local_path))
            if len(img.shape) == 3 and img.shape[0] in [3, 4]:
                img = np.transpose(img, (1, 2, 0))
            if len(img.shape) == 3 and img.shape[2] >= 4:
                img = img[:, :, :3]
            if img.dtype != np.uint8:
                img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
            return img
        else:
            return np.array(Image.open(str(local_path)).convert('RGB'))
    except Exception as e:
        print(f"load error: {e}")
        return None

def open_input():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.startfile(str(INPUT_DIR))

def open_output():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.startfile(str(OUTPUT_DIR))

with gr.Blocks(title="GIS") as demo:
    gr.Markdown("# GIS Building Detection")
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Image", type="numpy", height=350)
            confidence = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence")
            detect_btn = gr.Button("Detect", variant="primary")
            gr.Markdown("---\n**For TIF files:**")
            tif_file = gr.File(label="Upload TIF", file_types=[".tif", ".tiff"])
            load_btn = gr.Button("Load TIF")
        with gr.Column():
            output_img = gr.Image(label="Result", height=400)
            result_info = gr.Markdown()
    with gr.Row():
        gr.Button("Input Folder").click(open_input)
        gr.Button("Output Folder").click(open_output)
    detect_btn.click(detect, inputs=[input_img, confidence], outputs=[output_img, result_info])
    load_btn.click(load_tif, inputs=[tif_file], outputs=[input_img])

if __name__ == "__main__":
    print("Loading model...")
    get_model()
    print("Starting...")
    import logging
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
