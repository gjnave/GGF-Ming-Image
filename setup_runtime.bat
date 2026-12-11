@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "UV_CACHE_DIR=%~dp0..\runtime\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0..\runtime\python"
set "UV=%~dp0..\runtime\uv-0.11.8.data\scripts\uv.exe"
set "PY=.venv\Scripts\python.exe"
if exist "%UV%" goto python
curl.exe -fLsS --retry 3 -o "..\runtime\uv.whl" "https://files.pythonhosted.org/packages/f9/9b/a91a9c60dcae0e1e3da06377d38f32118a523697d461fe41bc9f117ecf59/uv-0.11.8-py3-none-win_amd64.whl" || exit /b 1
certutil -hashfile "..\runtime\uv.whl" SHA256 | findstr /i "306c624c68d95dd7ea3647675323d72c1abc25f91c3e92ae4cd6f0f11b508726" >nul || exit /b 1
tar.exe -xf "..\runtime\uv.whl" -C "..\runtime" "uv-0.11.8.data/scripts/uv.exe" || exit /b 1
:python
if not exist "%PY%" (
    "%UV%" venv --managed-python --python 3.12 ".venv" || exit /b 1
)
"%UV%" pip install --python "%PY%" torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
"%UV%" pip install --python "%PY%" -r requirements.txt || exit /b 1
set "OFFICIAL_COMMIT=578e21e081a7cd385b6c79e36df7e419155681b1"
if exist "vendor\Ming-Image\diffusion\transformer.py" goto upstream_ready
set "SRCZIP=..\runtime\ming-upstream-%OFFICIAL_COMMIT%.zip"
if /i "%GGF_SOURCE_MIRROR%"=="codeberg" goto upstream_codeberg
call :fetch_source "https://codeload.github.com/inclusionAI/Ming-Image/zip/%OFFICIAL_COMMIT%" "45a8ddacb1dfb43b851c121c4f77a2875810fc2a5a2bb5ca7112791817e91fa0"
if not errorlevel 1 goto upstream_extract
:upstream_codeberg
call :fetch_source "https://codeberg.org/Cognibuild/Ming-Image-upstream/archive/%OFFICIAL_COMMIT%.zip" "82cb35e592f150966c8381abb24ad7f4d73432d79e5d05db3dd2e3016a6add5c"
if errorlevel 1 exit /b 1
:upstream_extract
if not exist "vendor\Ming-Image" mkdir "vendor\Ming-Image" || exit /b 1
tar.exe -xf "%SRCZIP%" --strip-components 1 -C "vendor\Ming-Image"
if errorlevel 1 exit /b 1
if not exist "vendor\Ming-Image\diffusion\transformer.py" exit /b 1
:upstream_ready
"%PY%" -c "import gradio, torch"
exit /b %errorlevel%

:fetch_source
if exist "%SRCZIP%" (
    certutil -hashfile "%SRCZIP%" SHA256 2>nul | findstr /i /c:"%~2" >nul
    if not errorlevel 1 exit /b 0
)
echo Getting application source from %~1
curl.exe -fLsS --retry 2 --connect-timeout 12 --output "%SRCZIP%.part" "%~1" || exit /b 1
certutil -hashfile "%SRCZIP%.part" SHA256 | findstr /i /c:"%~2" >nul || exit /b 1
move /y "%SRCZIP%.part" "%SRCZIP%" >nul || exit /b 1
exit /b 0
