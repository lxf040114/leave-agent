@echo off
setlocal
set PROJECT_DIR=E:\AGI\WorkBuddy\2026-08-14-19-00-09\leave_agent
set PORT=8502

cd /d "%PROJECT_DIR%" || (
    echo [错误] 找不到项目目录：%PROJECT_DIR%
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo [错误] 未检测到虚拟环境 .venv，请先执行：
    echo   python -m venv .venv
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

REM 若端口已被占用，先杀掉旧进程再启动（避免打开坏的旧页面）
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr :%PORT% ^| findstr LISTEN') do (
    echo 检测到 %PORT% 已被占用，正在结束旧进程 PID=%%a ...
    taskkill /PID %%a /F >nul 2>&1
)
timeout /t 2 /nobreak >nul

call .venv\Scripts\activate.bat
echo 正在启动智能请假审批 Agent ...
start "LeaveAgent-Streamlit" streamlit run app.py --server.headless true --browser.gatherUsageStats false --server.port %PORT%

echo 等待服务启动（约 6 秒）...
timeout /t 6 /nobreak >nul
start http://localhost:%PORT%

echo 完成。若浏览器没自动弹出，请手动访问 http://localhost:%PORT%
echo 关闭时直接关掉名为 "LeaveAgent-Streamlit" 的窗口即可。
pause
endlocal
