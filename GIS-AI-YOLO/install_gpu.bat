@echo off
chcp 65001 >nul
title GIS 建筑物识别 - 安装 GPU 支持

:: 获取脚本所在目录
cd /d "%~dp0"

set PYTHON_EXE=environment\python.exe

if not exist "%PYTHON_EXE%" (
    echo.
    echo [错误] 未找到 Python 环境，请先运行 setup_environment.bat
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   GIS 建筑物识别 - GPU 支持安装脚本
echo ============================================================
echo.
echo   检测到当前安装的是 CPU 版 PyTorch，无法使用显卡加速。
echo   本脚本将卸载 CPU 版本并安装支持 CUDA 的 GPU 版本。
echo.
echo   注意:
echo   1. 请确保您的电脑拥有 NVIDIA 显卡
echo   2. 请确保已安装最新的显卡驱动
echo   3. 下载文件较大 (约 2.5GB)，请保持网络通畅
echo.
pause

echo.
echo [1/3] 正在卸载旧版 PyTorch...
"%PYTHON_EXE%" -m pip uninstall -y torch torchvision torchaudio ultralytics

echo.
echo [2/3] 正在安装 GPU 版 PyTorch (CUDA 12.1)...
echo       这可能需要几分钟到几十分钟...
"%PYTHON_EXE%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo [3/3] 重新安装 Ultralytics...
"%PYTHON_EXE%" -m pip install ultralytics

echo.
echo ============================================================
echo   验证 GPU 状态
echo ============================================================
echo.
"%PYTHON_EXE%" -c "import torch; print('PyTorch 版本:', torch.__version__); print('CUDA 是否可用:', torch.cuda.is_available()); print('显卡型号:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未检测到')"

echo.
if errorlevel 1 (
    echo [!] 验证失败，请检查上述错误信息
) else (
    echo [√] 安装完成！现在您可以重新运行 start.bat 使用 GPU 加速了。
)
echo.
pause
