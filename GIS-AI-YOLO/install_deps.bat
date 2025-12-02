@echo off
chcp 65001 >nul
title GIS 建筑物识别 - 安装依赖

:: 获取脚本所在目录
cd /d "%~dp0"

echo.
echo ============================================================
echo   GIS 建筑物识别 - 安装依赖
echo ============================================================
echo.

set PYTHON_DIR=environment
set MIRROR_URL=https://pypi.tuna.tsinghua.edu.cn/simple

:: 检查 Python 环境
if not exist "%PYTHON_DIR%\python.exe" (
    echo [错误] 未找到 Python 环境，请先运行 setup_environment.bat
    goto :error
)

echo [1/3] 升级 pip...
"%PYTHON_DIR%\python.exe" -m pip install -i %MIRROR_URL% --upgrade pip

echo.
echo [2/3] 安装核心依赖...
"%PYTHON_DIR%\python.exe" -m pip install -i %MIRROR_URL% ^
    ultralytics ^
    numpy ^
    pillow ^
    flask ^
    rasterio ^
    opencv-python

echo.
echo [3/3] 安装可选依赖 (ModelScope 模型下载)...
"%PYTHON_DIR%\python.exe" -m pip install -i %MIRROR_URL% ^
    modelscope

if errorlevel 1 (
    echo.
    echo [警告] 部分依赖安装失败，但核心功能应该可用
)

echo.
echo ============================================================
echo   [√] 依赖安装完成!
echo ============================================================
echo.
echo   已安装:
echo   - ultralytics (YOLO 推理)
echo   - numpy (数值计算)
echo   - pillow (图像处理)
echo   - flask (Web 服务)
echo   - rasterio (TIF 文件支持)
echo   - opencv-python (图像处理)
echo   - modelscope (模型下载)
echo.
pause
exit /b 0

:error
echo.
echo ============================================================
echo   [×] 安装失败，请检查错误信息
echo ============================================================
echo.
pause
exit /b 1
