# GIS-AI-YOLO 🏘️

基于 YOLOv8 的遥感影像建筑物检测工具，支持 Web 界面和命令行两种使用方式。

![Python](https://img.shields.io/badge/Python-3.11-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Segmentation-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ 功能特性

- 🎯 **高精度检测** - 基于 YOLOv8 分割模型，支持建筑物多边形轮廓提取
- 🗺️ **大图支持** - SAHI 切片推理，支持超大遥感影像（10000x10000+）
- 🖥️ **Web 界面** - 现代化 Web UI，支持拖拽上传、实时预览、矢量叠加显示
- ⚡ **GPU 加速** - 支持 CUDA，批量推理充分利用 GPU 算力
- 📦 **免安装部署** - 嵌入式 Python 环境，双击即可运行
- 🇨🇳 **国内友好** - 清华镜像源加速，HuggingFace 模型自动下载

## 📸 界面预览

Web 界面支持：
- 拖拽/点击上传图像
- 调整置信度阈值、切片大小、重叠率
- 切换不同模型 (YOLOv8n / YOLOv8m)
- 矢量多边形叠加显示
- 导出 GeoJSON 格式结果

## 🚀 快速开始

### 方式一：一键部署（推荐）

```bash
# 1. 克隆仓库
git clone https://github.com/gaopengbin/GIS-AI-YOLO.git
cd GIS-AI-YOLO

# 2. 初始化环境（自动下载 Python 和依赖）
# Windows 用户双击运行：
setup_environment.bat

# 3. 启动 Web 服务
# Windows 用户双击运行：
start.bat
```

打开浏览器访问 http://127.0.0.1:5000

### 方式二：使用现有 Python 环境

```bash
# 1. 克隆仓库
git clone https://github.com/gaopengbin/GIS-AI-YOLO.git
cd GIS-AI-YOLO

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动服务
python app.py
```

## 📁 项目结构

```
GIS-AI-YOLO/
├── app.py                 # Flask Web 服务 (主程序)
├── main_inference.py      # 命令行推理脚本
├── gui_app.py             # Gradio GUI (可选)
├── templates/
│   └── index.html         # Web 前端界面
├── models/                # 模型文件目录
│   └── keremberke/        # HuggingFace 模型
├── input/                 # 输入图像目录
├── output/                # 输出结果目录
├── environment/           # 嵌入式 Python (自动生成)
├── setup_environment.bat  # 环境初始化脚本
├── install_deps.bat       # 依赖安装脚本
├── start.bat              # 启动 Web 服务
└── start_verify.bat       # 启动命令行推理
```

## 🎮 使用说明

### Web 界面

1. 启动服务后访问 http://127.0.0.1:5000
2. 拖拽或点击上传遥感影像
3. 调整参数：
   - **置信度**: 0.1-0.9，越高越严格
   - **SAHI 模式**: 大图必选，切片推理
   - **切片大小**: 512-2048，影响精度和速度
   - **重叠率**: 0.1-0.3，防止边缘漏检
4. 点击"开始检测"
5. 结果以矢量多边形叠加显示

### 命令行推理

```bash
# 使用嵌入式 Python
environment\python.exe main_inference.py

# 或使用系统 Python
python main_inference.py
```

将图像放入 `input/` 文件夹，结果输出到 `output/`

## 🔧 配置参数

### 模型选择

| 模型 | 速度 | 精度 | 适用场景 |
|------|------|------|----------|
| YOLOv8n | ⚡ 快 | 中等 | 快速预览、实时检测 |
| YOLOv8m | 中等 | 较高 | 精细分析、成果输出 |

### SAHI 切片参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| slice_size | 切片尺寸 | 1024 (大图) / 640 (小图) |
| overlap | 重叠率 | 0.15-0.2 |

## 📋 依赖清单

核心依赖：
- `ultralytics` - YOLOv8 推理框架
- `flask` - Web 服务框架
- `numpy` - 数值计算
- `pillow` - 图像处理
- `opencv-python` - 图像处理、轮廓提取
- `rasterio` - GeoTIFF 读取
- `huggingface_hub` - 模型下载

## ❓ 常见问题

### Q: 提示"缺少依赖库"
A: 请先运行 `setup_environment.bat` 初始化环境，或运行 `install_deps.bat` 安装依赖

### Q: 下载很慢或失败
A: 脚本已配置清华镜像源，如仍有问题请检查网络连接

### Q: 识别效果不理想
A: 可尝试：调低置信度阈值、开启 SAHI 模式、使用 YOLOv8m 模型

### Q: 大图处理很慢
A: 开启 SAHI 模式进行切片推理，推荐使用 GPU 加速

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [keremberke/yolov8-building-segmentation](https://huggingface.co/keremberke/yolov8n-building-segmentation)
