#!/usr/bin/env python3
"""
ArtParse AI - CLI 도구
사용법: python tools/artparse_cli.py
"""
import os
import sys
import platform
from pathlib import Path

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from artparse.config import (
    ArtParseConfig, DetectionConfig, ExtractionConfig,
    CHARACTER_CLASSES, UI_CLASSES, BACKGROUND_CLASSES, UNIFIED_CLASSES,
    OUTPUTS_DIR,
)


def clear():
    os.system("cls" if platform.system() == "Windows" else "clear")


def banner(title: str):
    w = 56
    print()
    print("=" * w)
    print(f"  {title}".center(w))
    print("=" * w)
    print()


def pause():
    input("\n[Enter] 키를 눌러 계속...")


def ask(prompt: str, default: str = "") -> str:
    if default:
        val = input(f"  {prompt} (기본값: {default}): ").strip()
        return val if val else default
    return input(f"  {prompt}: ").strip()


# ============================================================
#  1. 단일 이미지 분석
# ============================================================
def do_analyze():
    banner("이미지 분석")

    path = ask("이미지 경로")
    if not path or not Path(path).exists():
        print("  [오류] 파일을 찾을 수 없습니다.")
        pause()
        return

    print()
    print("  도메인 선택:")
    print("    1. 전체 (캐릭터 + UI + 배경)")
    print("    2. 캐릭터만")
    print("    3. UI만")
    print("    4. 배경만")
    choice = ask("선택", "1")
    domain_map = {"1": None, "2": "character", "3": "ui", "4": "background"}
    domain = domain_map.get(choice)

    conf = float(ask("신뢰도 임계값", "0.35"))

    print()
    print("  모델 스케일:")
    print("    n = 초고속    s = 빠름    m = 균형(추천)")
    print("    b = 높은정확  l = 매우높음  x = 최고")
    scale = ask("스케일", "m")

    config = ArtParseConfig()
    config.detection.model_scale = scale
    config.detection.confidence_threshold = conf

    from artparse.pipeline import ArtParsePipeline

    print()
    banner("파이프라인 실행")

    pipe = ArtParsePipeline(config)
    pipe.initialize(skip_embedding=True)

    result = pipe.run(path, domain=domain)

    print()
    if result["status"] == "success":
        meta = result["metadata"]
        print(f"  결과 저장 위치: {OUTPUTS_DIR / meta['job_id']}")
        print(f"  탐지 객체: {result['stages']['detection']['count']}개")
        print(f"  추출 에셋: {meta['total_assets']}개")
        print()
        print("  도메인별:")
        for d, cnt in meta["summary"].get("by_domain", {}).items():
            print(f"    {d}: {cnt}개")
        print()
        print("  클래스별:")
        for c, cnt in meta["summary"].get("by_class", {}).items():
            print(f"    {c}: {cnt}개")
    else:
        print(f"  결과: {result['status']}")

    pause()


# ============================================================
#  2. 배치 분석
# ============================================================
def do_batch():
    banner("배치 분석")

    folder = ask("이미지 폴더 경로")
    if not folder or not Path(folder).is_dir():
        print("  [오류] 폴더를 찾을 수 없습니다.")
        pause()
        return

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    images = [f for f in Path(folder).iterdir() if f.suffix.lower() in exts]

    if not images:
        print("  [오류] 이미지 파일이 없습니다.")
        pause()
        return

    print(f"  발견된 이미지: {len(images)}개")

    domain_choice = ask("도메인 (all/character/ui/background)", "all")
    domain = None if domain_choice == "all" else domain_choice

    config = ArtParseConfig()
    config.detection.model_scale = ask("모델 스케일", "m")

    from artparse.pipeline import ArtParsePipeline

    pipe = ArtParsePipeline(config)
    pipe.initialize(skip_embedding=True)

    results = pipe.run_batch(images, domain=domain)

    print()
    banner("배치 완료")
    success = sum(1 for r in results if r.get("result", {}).get("status") == "success")
    print(f"  성공: {success}/{len(results)}")
    pause()


# ============================================================
#  3. 에셋 검색
# ============================================================
def do_search():
    banner("에셋 검색")

    from artparse.database import AssetDatabase
    db = AssetDatabase()

    print("  검색 조건:")
    domain = ask("도메인 (비워두면 전체)", "")
    class_name = ask("클래스명 검색어 (비워두면 전체)", "")
    min_conf = float(ask("최소 신뢰도", "0.0"))

    results = db.search_assets(
        domain=domain or None,
        class_name=class_name or None,
        min_confidence=min_conf,
    )

    print()
    if results:
        print(f"  검색 결과: {len(results)}개")
        print()
        for i, a in enumerate(results[:20]):
            print(f"    [{i+1}] {a['class_name']} | conf={a['confidence']:.3f} | {a.get('filename','')}")
    else:
        print("  검색 결과 없음")

    pause()


# ============================================================
#  4. 통계
# ============================================================
def do_stats():
    banner("시스템 통계")

    from artparse.database import AssetDatabase
    db = AssetDatabase()
    stats = db.get_stats()

    print(f"  총 작업 수: {stats['total_jobs']}")
    print(f"  총 에셋 수: {stats['total_assets']}")
    print()

    if stats["by_domain"]:
        print("  도메인별:")
        for d, cnt in stats["by_domain"].items():
            print(f"    {d}: {cnt}")

    if stats["by_class"]:
        print()
        print("  클래스별 (상위 15):")
        sorted_cls = sorted(stats["by_class"].items(), key=lambda x: x[1], reverse=True)
        for c, cnt in sorted_cls[:15]:
            print(f"    {c}: {cnt}")

    pause()


# ============================================================
#  5. 클래스 목록
# ============================================================
def do_classes():
    banner("클래스 정의")

    print("  [캐릭터 파츠] 20 classes")
    for cid, name in CHARACTER_CLASSES.items():
        print(f"    {cid:3d}: {name}")

    print()
    print("  [UI 요소] 15 classes")
    for cid, name in UI_CLASSES.items():
        print(f"    {cid:3d}: {name}")

    print()
    print("  [배경 요소] 14 classes")
    for cid, name in BACKGROUND_CLASSES.items():
        print(f"    {cid:3d}: {name}")

    print()
    print(f"  통합 클래스 수: {len(UNIFIED_CLASSES)}")

    pause()


# ============================================================
#  6. 학습
# ============================================================
def do_train():
    banner("커스텀 모델 학습")

    print("  데이터셋 선택:")
    print("    1. 캐릭터 파츠 (artparse_character.yaml)")
    print("    2. UI 분석 (artparse_ui.yaml)")
    print("    3. 배경 분석 (artparse_background.yaml)")
    print("    4. 통합 (artparse_unified.yaml)")
    print("    5. 커스텀 경로 직접 입력")
    choice = ask("선택", "4")

    ds_map = {
        "1": ROOT / "datasets" / "artparse_character.yaml",
        "2": ROOT / "datasets" / "artparse_ui.yaml",
        "3": ROOT / "datasets" / "artparse_background.yaml",
        "4": ROOT / "datasets" / "artparse_unified.yaml",
    }

    if choice in ds_map:
        data_yaml = str(ds_map[choice])
    elif choice == "5":
        data_yaml = ask("데이터셋 YAML 경로")
    else:
        print("  [오류] 잘못된 선택")
        pause()
        return

    scale = ask("모델 스케일 (n/s/m/b/l/x)", "m")
    epochs = ask("에폭 수", "100")
    batch = ask("배치 사이즈", "16")
    imgsz = ask("이미지 크기", "640")
    device = ask("디바이스 (0/0,1/cpu)", "0")

    print()
    banner("학습 시작")
    print(f"  데이터셋: {data_yaml}")
    print(f"  모델: yolov10{scale}")
    print(f"  에폭: {epochs}, 배치: {batch}, 이미지: {imgsz}")
    print()

    confirm = ask("시작하시겠습니까? (y/n)", "y")
    if confirm.lower() != "y":
        return

    try:
        try:
            from ultralytics import YOLOv10 as YOLO
        except ImportError:
            from ultralytics import YOLO

        model = YOLO(f"yolov10{scale}.yaml")
        model.train(
            data=data_yaml,
            epochs=int(epochs),
            batch=int(batch),
            imgsz=int(imgsz),
            device=device,
            project=str(ROOT / "runs"),
            name=f"artparse_{scale}",
        )
        banner("학습 완료!")
        print(f"  결과: {ROOT / 'runs' / f'artparse_{scale}'}")
    except Exception as e:
        print(f"\n  [오류] 학습 실패: {e}")

    pause()


# ============================================================
#  7. API 서버 시작
# ============================================================
def do_server():
    banner("API 서버 시작")

    host = ask("호스트", "0.0.0.0")
    port = ask("포트", "8000")

    print()
    print(f"  서버 주소: http://localhost:{port}")
    print(f"  API 문서: http://localhost:{port}/docs")
    print(f"  웹 UI:    http://localhost:{port}/")
    print()
    print("  종료: Ctrl+C")
    print()

    import subprocess
    venv_py = ROOT / "yolov10_env" / ("Scripts" if platform.system() == "Windows" else "bin") / "python"
    if not venv_py.exists():
        venv_py = sys.executable

    try:
        subprocess.run([
            str(venv_py), "-m", "uvicorn",
            "api.main:app",
            "--host", host,
            "--port", port,
            "--reload",
        ], cwd=str(ROOT))
    except KeyboardInterrupt:
        print("\n  서버 종료")
    except FileNotFoundError:
        print("  [오류] uvicorn이 설치되어 있지 않습니다.")
        print("  pip install uvicorn")
    pause()


# ============================================================
#  메인 메뉴
# ============================================================
MENU = {
    "1": ("이미지 분석 (단일)", do_analyze),
    "2": ("배치 분석 (폴더)", do_batch),
    "3": ("에셋 검색", do_search),
    "4": ("시스템 통계", do_stats),
    "5": ("클래스 목록", do_classes),
    "6": ("커스텀 모델 학습", do_train),
    "7": ("API 서버 시작", do_server),
    "0": ("종료", None),
}


def main():
    while True:
        clear()
        banner("ArtParse AI - 아트워크 분석 엔진")
        print(f"  버전    : 0.1.0 (Phase 1 MVP)")
        print(f"  플랫폼  : {platform.system()} {platform.release()}")
        print(f"  Python  : {sys.version.split()[0]}")
        print(f"  출력경로: {OUTPUTS_DIR}")
        print()
        print("-" * 44)
        for k, (label, _) in MENU.items():
            print(f"  {k}. {label}")
        print("-" * 44)
        print()

        choice = ask("선택")

        if choice == "0":
            print("\n  종료합니다.")
            break
        elif choice in MENU:
            try:
                MENU[choice][1]()
            except KeyboardInterrupt:
                print("\n\n  작업이 취소되었습니다.")
                pause()
        else:
            print("  [오류] 잘못된 선택입니다.")
            pause()


if __name__ == "__main__":
    main()
