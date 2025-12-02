@echo off
chcp 65001 >nul
title GIS 建筑物识别验证工具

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

:: 运行主推理脚本
echo.
echo 正在启动 GIS 建筑物识别验证工具...
echo.
"%PYTHON_EXE%" main_inference.py

:: 如果出错，暂停显示错误信息
if errorlevel 1 (
    echo.
    echo [!] 程序执行出现问题，请检查上述错误信息
    pause
)
