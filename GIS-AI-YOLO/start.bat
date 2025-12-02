@echo off
chcp 65001 >nul
title GIS 建筑物识别验证工具 - Web GUI

:: 获取脚本所在目录
cd /d "%~dp0"

:: 设置 Python 路径
set PYTHON_EXE=environment\python.exe

:: 检查嵌入式 Python 是否存在
if not exist "%PYTHON_EXE%" (
    echo.
    echo ========================================
    echo   [错误] 未找到嵌入式 Python 环境
    echo ========================================
    echo.
    echo   请先运行 setup_environment.bat 初始化环境
    echo   或确保 environment 文件夹中包含 Python
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   GIS 建筑物识别验证工具 - Web GUI
echo ============================================================
echo.
echo   启动后将自动打开浏览器
echo   如未自动打开，请手动访问: http://127.0.0.1:7860
echo.
echo   按 Ctrl+C 可停止服务
echo.

:: 运行 GUI 程序
"%PYTHON_EXE%" app.py

pause
