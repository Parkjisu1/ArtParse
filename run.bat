@echo off
echo.
echo  ==========================================
echo    ArtParse AI - Launcher
echo  ==========================================
echo.
echo   1. CLI 도구 실행
echo   2. API 서버 시작
echo   3. 패키지 설치
echo   0. 종료
echo.
set /p choice=  선택:

if "%choice%"=="1" (
    python tools\artparse_cli.py
) else if "%choice%"=="2" (
    echo.
    echo  서버 시작 중... http://localhost:8000
    echo  API 문서: http://localhost:8000/docs
    echo.
    python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
) else if "%choice%"=="3" (
    echo.
    echo  패키지 설치 중...
    pip install -r requirements.txt
    echo  완료!
    pause
) else if "%choice%"=="0" (
    exit /b
) else (
    echo  잘못된 선택
    pause
)
