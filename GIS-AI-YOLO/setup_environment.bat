@echo off
chcp 65001 >nul
title GIS 建筑物识别 - 环境初始化

:: 获取脚本所在目录
cd /d "%~dp0"

echo.
echo ============================================================
echo   GIS 建筑物识别验证工具 - 环境初始化脚本
echo ============================================================
echo.

:: 配置变量
set PYTHON_VERSION=3.11.9
set PYTHON_EMBED_URL=https://www.python.org/ftp/python/%PYTHON_VERSION%/python-%PYTHON_VERSION%-embed-amd64.zip
set PYTHON_DIR=environment
set GET_PIP_URL=https://bootstrap.pypa.io/get-pip.py
set MIRROR_URL=https://pypi.tuna.tsinghua.edu.cn/simple

:: 检查是否已初始化
if exist "%PYTHON_DIR%\python.exe" (
    if exist "%PYTHON_DIR%\Scripts\pip.exe" (
        echo [√] 环境已初始化，检查依赖...
        goto :install_deps
    )
)

:: ============================================
:: 第一步：下载嵌入式 Python
:: ============================================
echo [1/4] 下载嵌入式 Python %PYTHON_VERSION%...
echo       来源: %PYTHON_EMBED_URL%
echo.

:: 创建环境目录
if not exist "%PYTHON_DIR%" mkdir "%PYTHON_DIR%"

:: 下载 Python 嵌入式包
set PYTHON_ZIP=%PYTHON_DIR%\python-embed.zip
if not exist "%PYTHON_ZIP%" (
    echo       正在下载...
    powershell -Command "& {[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%PYTHON_EMBED_URL%' -OutFile '%PYTHON_ZIP%'}"
    if errorlevel 1 (
        echo [错误] 下载 Python 失败，请检查网络连接
        goto :error
    )
)
echo       [√] 下载完成

:: 解压 Python
echo       正在解压...
powershell -Command "Expand-Archive -Path '%PYTHON_ZIP%' -DestinationPath '%PYTHON_DIR%' -Force"
if errorlevel 1 (
    echo [错误] 解压失败
    goto :error
)
echo       [√] 解压完成
echo.

:: ============================================
:: 第二步：修改 python._pth 以支持 pip
:: ============================================
echo [2/4] 配置 Python 路径...

:: 找到 _pth 文件并修改
for %%f in (%PYTHON_DIR%\python*._pth) do (
    echo       修改: %%f
    :: 添加 import site 支持
    powershell -Command "(Get-Content '%%f') -replace '#import site', 'import site' | Set-Content '%%f'"
    :: 添加 Lib\site-packages 路径
    echo Lib\site-packages>> "%%f"
)
echo       [√] 路径配置完成
echo.

:: ============================================
:: 第三步：安装 pip
:: ============================================
echo [3/4] 安装 pip 包管理器...

:: 创建 Lib\site-packages 目录
if not exist "%PYTHON_DIR%\Lib\site-packages" mkdir "%PYTHON_DIR%\Lib\site-packages"

:: 下载 get-pip.py
set GET_PIP_FILE=%PYTHON_DIR%\get-pip.py
if not exist "%GET_PIP_FILE%" (
    echo       下载 get-pip.py...
    powershell -Command "& {[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%GET_PIP_URL%' -OutFile '%GET_PIP_FILE%'}"
    if errorlevel 1 (
        echo [错误] 下载 get-pip.py 失败
        goto :error
    )
)

:: 执行 get-pip.py
echo       安装 pip...
"%PYTHON_DIR%\python.exe" "%GET_PIP_FILE%" -i %MIRROR_URL%
if errorlevel 1 (
    echo [错误] pip 安装失败
    goto :error
)
echo       [√] pip 安装完成
echo.

:: ============================================
:: 第四步：安装项目依赖
:: ============================================
:install_deps
echo [4/4] 安装项目依赖 (使用清华镜像源)...
echo       镜像源: %MIRROR_URL%
echo.

:: 安装依赖
"%PYTHON_DIR%\python.exe" -m pip install -i %MIRROR_URL% --upgrade pip
"%PYTHON_DIR%\python.exe" -m pip install -i %MIRROR_URL% ultralytics numpy pillow

if errorlevel 1 (
    echo.
    echo [错误] 依赖安装失败
    goto :error
)

echo.
echo ============================================================
echo   [√] 环境初始化完成!
echo ============================================================
echo.
echo   现在您可以:
echo   1. 将待识别的遥感影像放入 input 文件夹
echo   2. 双击 start_verify.bat 运行识别
echo.
echo   首次运行时会自动下载模型文件 (约 6MB)
echo   也可以手动下载模型放入 models 文件夹
echo.
pause
exit /b 0

:error
echo.
echo ============================================================
echo   [×] 初始化失败，请检查错误信息
echo ============================================================
echo.
pause
exit /b 1
