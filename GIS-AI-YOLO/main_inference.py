# -*- coding: utf-8 -*-
"""
GIS 建筑物识别验证工具 - 主推理脚本
基于 YOLOv8 的建筑物分割模型
"""

import os
import sys
from pathlib import Path
from datetime import datetime

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.resolve()

# 配置路径
MODELS_DIR = PROJECT_ROOT / "models"
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"

# 模型配置
MODEL_NAME = "yolov8n-building-segmentation.pt"
MODELSCOPE_MODEL_ID = "keremberke/yolov8n-building-segmentation"

# 推理配置
CONFIDENCE_THRESHOLD = 0.35  # 置信度阈值
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def print_banner():
    """打印启动横幅"""
    print("=" * 60)
    print("   GIS 建筑物识别验证工具 v1.0")
    print("   基于 YOLOv8 建筑物分割模型")
    print("=" * 60)
    print()


def check_dependencies():
    """检查依赖库是否已安装"""
    missing = []
    
    try:
        import ultralytics
    except ImportError:
        missing.append("ultralytics")
    
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    
    try:
        from PIL import Image
    except ImportError:
        missing.append("pillow")
    
    if missing:
        print("[错误] 缺少以下依赖库:")
        for lib in missing:
            print(f"  - {lib}")
        print("\n请先运行 setup_environment.bat 初始化环境")
        return False
    
    return True


def download_model_from_modelscope():
    """
    从魔塔社区 (ModelScope) 下载模型
    """
    try:
        from modelscope import snapshot_download
        
        print(f"    正在从魔塔社区下载模型...")
        print(f"    模型 ID: {MODELSCOPE_MODEL_ID}")
        
        # 下载模型到 models 目录
        model_dir = snapshot_download(
            MODELSCOPE_MODEL_ID,
            cache_dir=str(MODELS_DIR),
        )
        
        # 查找下载的 .pt 文件
        model_path = Path(model_dir)
        pt_files = list(model_path.glob("*.pt"))
        if pt_files:
            return str(pt_files[0])
        
        # 如果没找到 .pt，返回目录让 YOLO 自己处理
        return model_dir
        
    except ImportError:
        print("[!] 未安装 modelscope，正在安装...")
        import subprocess
        subprocess.run([
            sys.executable, "-m", "pip", "install", 
            "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
            "modelscope"
        ], check=True)
        # 重新导入并下载
        from modelscope import snapshot_download
        model_dir = snapshot_download(
            MODELSCOPE_MODEL_ID,
            cache_dir=str(MODELS_DIR),
        )
        model_path = Path(model_dir)
        pt_files = list(model_path.glob("*.pt"))
        if pt_files:
            return str(pt_files[0])
        return model_dir


def get_model_path():
    """
    获取模型路径
    优先使用本地模型，如果不存在则从魔塔社区下载
    """
    local_model_path = MODELS_DIR / MODEL_NAME
    
    # 检查本地模型
    if local_model_path.exists():
        print(f"[√] 找到本地模型: {local_model_path}")
        return str(local_model_path)
    
    # 检查 models 目录下是否有其他 .pt 文件
    pt_files = list(MODELS_DIR.glob("*.pt"))
    if pt_files:
        print(f"[√] 使用本地模型: {pt_files[0]}")
        return str(pt_files[0])
    
    # 递归搜索 models 目录下所有 .pt 文件
    pt_files = list(MODELS_DIR.rglob("*.pt"))
    if pt_files:
        print(f"[√] 使用本地模型: {pt_files[0]}")
        return str(pt_files[0])
    
    # 从魔塔社区下载
    print(f"[!] 本地未找到模型，将从魔塔社区 (ModelScope) 下载...")
    return download_model_from_modelscope()


def scan_input_images():
    """扫描输入目录中的图片"""
    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[!] 已创建输入目录: {INPUT_DIR}")
        return []
    
    images = []
    for file in INPUT_DIR.iterdir():
        if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS:
            images.append(file)
    
    return images


def run_inference(model, image_path, output_subdir):
    """
    对单张图片执行推理
    
    Args:
        model: YOLO 模型实例
        image_path: 输入图片路径
        output_subdir: 输出子目录
    
    Returns:
        检测到的建筑物数量
    """
    print(f"\n  处理: {image_path.name}")
    
    # 执行推理
    results = model.predict(
        source=str(image_path),
        conf=CONFIDENCE_THRESHOLD,
        save=True,
        project=str(output_subdir),
        name="",
        exist_ok=True,
        retina_masks=True,  # 高质量掩膜
    )
    
    # 统计检测结果
    if results and len(results) > 0:
        result = results[0]
        if result.masks is not None:
            num_buildings = len(result.masks)
            print(f"    → 检测到 {num_buildings} 个建筑物")
            return num_buildings
    
    print("    → 未检测到建筑物")
    return 0


def open_output_folder(path):
    """打开输出文件夹"""
    import subprocess
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            subprocess.run(["xdg-open", str(path)])
    except Exception as e:
        print(f"[!] 无法自动打开文件夹: {e}")


def main():
    """主函数"""
    print_banner()
    
    # 1. 检查依赖
    print("[1/5] 检查依赖库...")
    if not check_dependencies():
        return 1
    print("    依赖检查通过\n")
    
    # 导入依赖（在检查通过后导入）
    from ultralytics import YOLO
    
    # 2. 加载模型
    print("[2/5] 加载模型...")
    model_path = get_model_path()
    try:
        model = YOLO(model_path)
        print("    模型加载成功\n")
    except Exception as e:
        print(f"[错误] 模型加载失败: {e}")
        return 1
    
    # 3. 扫描输入图片
    print("[3/5] 扫描输入图片...")
    images = scan_input_images()
    if not images:
        print(f"[!] 输入目录为空: {INPUT_DIR}")
        print("    请将待识别的遥感影像放入 input 文件夹后重新运行")
        return 1
    print(f"    找到 {len(images)} 张图片\n")
    
    # 4. 执行推理
    print("[4/5] 开始推理...")
    
    # 创建带时间戳的输出子目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_subdir = OUTPUT_DIR / f"run_{timestamp}"
    output_subdir.mkdir(parents=True, exist_ok=True)
    
    total_buildings = 0
    for image_path in images:
        count = run_inference(model, image_path, output_subdir)
        total_buildings += count
    
    # 5. 输出统计
    print("\n[5/5] 推理完成!")
    print("-" * 40)
    print(f"  处理图片数: {len(images)}")
    print(f"  检测建筑物总数: {total_buildings}")
    print(f"  结果保存至: {output_subdir}")
    print("-" * 40)
    
    # 尝试打开输出文件夹
    print("\n正在打开结果文件夹...")
    open_output_folder(output_subdir)
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\n\n[!] 用户中断操作")
        exit_code = 1
    except Exception as e:
        print(f"\n[错误] 发生未知错误: {e}")
        import traceback
        traceback.print_exc()
        exit_code = 1
    
    print("\n按任意键退出...")
    input()
    sys.exit(exit_code)
