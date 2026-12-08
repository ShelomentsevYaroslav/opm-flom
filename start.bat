@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   SynthFlowGen — Запуск
echo ==================================================

python --version >nul 2>&1
if errorlevel 1 (
    echo [Ошибка] Python не найден. Установите Python 3.10+ и добавьте его в PATH.
    pause
    exit /b 1
)

python -c "import fastapi, uvicorn, numpy, scipy, pydantic, multipart" >nul 2>&1
if errorlevel 1 (
    echo Устанавливаю недостающие зависимости из requirements.txt...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Ошибка] Не удалось установить зависимости.
        pause
        exit /b 1
    )
)

echo Запуск веб-сервера SynthFlowGen...
python run.py
pause
