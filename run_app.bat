@echo off
rem 雙擊這個檔案就會啟動分析頁面（第一次會自動建環境 + 裝套件）
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [X] 找不到 Python。先安裝 Python 3.10 以上，安裝時記得勾 "Add python.exe to PATH"。
    pause
    exit /b 1
)

if not exist .venv (
    echo [1/3] 建立虛擬環境 .venv ...
    python -m venv .venv || (echo [X] 建不起來，請確認 Python 版本; pause; exit /b 1)
    echo [2/3] 安裝套件（第一次會花 1-3 分鐘）...
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    .venv\Scripts\python.exe -m pip install -r requirements.txt -q
)

echo [3/3] 啟動中... 瀏覽器會自動打開 http://localhost:8501
echo        要關掉就按 Ctrl+C 或直接關這個視窗。
.venv\Scripts\python.exe -m streamlit run app.py
pause
