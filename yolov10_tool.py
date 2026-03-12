#!/usr/bin/env python3
"""
YOLOv10 환경 설치 및 관리 도구
ArtParse AI의 YOLOv10 의존성을 설치/관리하는 유틸리티

사용법: python yolov10_tool.py
"""
import os
import sys
import platform
import subprocess
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / "yolov10_env"
YOLO_DIR = BASE_DIR / "yolov10"
REPO_URL = "https://github.com/THU-MIG/yolov10.git"


def clear():
    os.system("cls" if platform.system() == "Windows" else "clear")


def banner(title: str):
    w = 50
    print()
    print("=" * w)
    print(f"  {title}".center(w))
    print("=" * w)
    print()


def pause():
    input("\n[Enter] 키를 눌러 계속...")


def ask(prompt: str, default: str = "") -> str:
    if default:
        val = input(f"{prompt} (기본값: {default}): ").strip()
        return val if val else default
    return input(f"{prompt}: ").strip()


def venv_python() -> str:
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "python.exe")
    return str(VENV_DIR / "bin" / "python")


def venv_pip() -> str:
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "pip.exe")
    return str(VENV_DIR / "bin" / "pip")


def run(cmd: list | str, cwd=None, check=True):
    if isinstance(cmd, str):
        cmd = cmd.split()
    print(f"  > {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, check=check)


def check_command(name: str) -> bool:
    return shutil.which(name) is not None


# ============================================================
#  1. YOLOv10 + ArtParse 전체 설치
# ============================================================
def do_install():
    banner("ArtParse AI 전체 설치")

    print(f"[1/6] Python 확인... {sys.version.split()[0]}")

    if not check_command("git"):
        print("[오류] Git이 설치되어 있지 않습니다!")
        pause()
        return
    print("[2/6] Git 확인 완료")

    # 가상환경
    if VENV_DIR.exists():
        print(f"[3/6] 가상환경 이미 존재")
    else:
        print("[3/6] 가상환경 생성 중...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    # YOLOv10 클론
    if YOLO_DIR.exists():
        print(f"[4/6] YOLOv10 폴더 이미 존재")
    else:
        print("[4/6] YOLOv10 다운로드 중...")
        run(["git", "clone", REPO_URL, str(YOLO_DIR)])

    # YOLOv10 패키지 설치
    print("[5/6] YOLOv10 패키지 설치 중...")
    run([venv_pip(), "install", "--upgrade", "pip"])
    req = YOLO_DIR / "requirements.txt"
    if req.exists():
        run([venv_pip(), "install", "-r", str(req)])
    run([venv_pip(), "install", "-e", str(YOLO_DIR)])

    # ArtParse 의존성 설치
    print("[6/6] ArtParse 의존성 설치 중...")
    artparse_req = BASE_DIR / "requirements.txt"
    if artparse_req.exists():
        run([venv_pip(), "install", "-r", str(artparse_req)])

    banner("설치 완료!")
    print("시작 방법:")
    print("  CLI 도구 : python tools/artparse_cli.py")
    print("  API 서버 : python -m uvicorn api.main:app --reload")
    print("  런처     : run.bat")
    pause()


# ============================================================
#  2. ArtParse 의존성만 설치
# ============================================================
def do_install_artparse():
    banner("ArtParse 의존성 설치")
    pip_cmd = venv_pip() if VENV_DIR.exists() else "pip"
    req = BASE_DIR / "requirements.txt"
    if req.exists():
        run([pip_cmd, "install", "-r", str(req)])
    banner("설치 완료!")
    pause()


# ============================================================
#  3. 모델 다운로드
# ============================================================
def do_download_model():
    banner("모델 다운로드")

    MODELS = {
        "1": "yolov10n", "2": "yolov10s", "3": "yolov10m",
        "4": "yolov10b", "5": "yolov10l", "6": "yolov10x",
    }
    print("다운로드할 모델:")
    for k, v in MODELS.items():
        print(f"  {k}. {v}")
    choice = ask("선택", "3")
    model_name = MODELS.get(choice)
    if not model_name:
        print("[오류] 잘못된 선택")
        pause()
        return

    print(f"\n{model_name} 다운로드 중...")
    try:
        py = venv_python() if VENV_DIR.exists() else sys.executable
        run([py, "-c", f"""
from ultralytics import YOLO
model = YOLO('jameslahm/{model_name}')
print('다운로드 완료: {model_name}')
"""])
    except Exception as e:
        print(f"[오류] {e}")
    pause()


# ============================================================
#  4. ArtParse CLI 실행
# ============================================================
def do_artparse_cli():
    py = venv_python() if VENV_DIR.exists() else sys.executable
    cli_path = BASE_DIR / "tools" / "artparse_cli.py"
    if cli_path.exists():
        run([py, str(cli_path)])
    else:
        print("[오류] artparse_cli.py를 찾을 수 없습니다.")
        pause()


# ============================================================
#  5. API 서버 실행
# ============================================================
def do_server():
    banner("ArtParse API 서버")
    py = venv_python() if VENV_DIR.exists() else sys.executable
    print(f"  http://localhost:8000")
    print(f"  http://localhost:8000/docs")
    print(f"  종료: Ctrl+C\n")
    try:
        run([py, "-m", "uvicorn", "api.main:app",
             "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        print("\n서버 종료")
    pause()


# ============================================================
#  메인 메뉴
# ============================================================
MENU = {
    "1": ("전체 설치 (YOLOv10 + ArtParse)", do_install),
    "2": ("ArtParse 의존성만 설치", do_install_artparse),
    "3": ("모델 다운로드", do_download_model),
    "4": ("ArtParse CLI 실행", do_artparse_cli),
    "5": ("API 서버 실행", do_server),
    "0": ("종료", None),
}


def main():
    while True:
        clear()
        banner("ArtParse AI - 설치 및 관리")
        print(f"  OS      : {platform.system()} {platform.release()}")
        print(f"  Python  : {sys.version.split()[0]}")
        installed_yolo = YOLO_DIR.exists()
        installed_venv = VENV_DIR.exists()
        print(f"  YOLOv10 : {'설치됨' if installed_yolo else '미설치'}")
        print(f"  가상환경: {'설치됨' if installed_venv else '미설치'}")
        print()
        print("-" * 40)
        for k, (label, _) in MENU.items():
            print(f"  {k}. {label}")
        print("-" * 40)
        print()

        choice = ask("선택")
        if choice == "0":
            print("\n종료합니다.")
            break
        elif choice in MENU and MENU[choice][1]:
            try:
                MENU[choice][1]()
            except KeyboardInterrupt:
                print("\n\n작업이 취소되었습니다.")
                pause()
        else:
            print("[오류] 잘못된 선택입니다.")
            pause()


if __name__ == "__main__":
    main()
