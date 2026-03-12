"""
ArtParse AI - FastAPI 서버
"""
import sys
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from artparse.config import ArtParseConfig, OUTPUTS_DIR
from artparse.pipeline import ArtParsePipeline
from api.schemas import DetectRequest, DetectResponse, SearchRequest, StatsResponse

app = FastAPI(
    title="ArtParse AI",
    description="캐릭터·배경·UI 아트워크 분석 및 파츠 추출 API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 서빙 (출력 에셋)
OUTPUTS_DIR.mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

# 웹 UI
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

# 파이프라인 (지연 초기화)
pipeline: ArtParsePipeline = None


def get_pipeline() -> ArtParsePipeline:
    global pipeline
    if pipeline is None:
        config = ArtParseConfig()
        pipeline = ArtParsePipeline(config)
        pipeline.initialize(skip_embedding=True)
    return pipeline


# ============================================================
#  웹 UI
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def web_ui():
    index_path = WEB_DIR / "templates" / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return HTMLResponse("<h1>ArtParse AI</h1><p>웹 UI를 찾을 수 없습니다.</p>")


# ============================================================
#  API 엔드포인트
# ============================================================
@app.post("/api/detect", response_model=DetectResponse)
async def detect_image(
    file: UploadFile = File(...),
    domain: str = Form(None),
    confidence: float = Form(0.35),
    save_assets: bool = Form(True),
):
    """이미지 업로드 후 탐지 및 파츠 추출"""
    pipe = get_pipeline()

    # confidence 업데이트
    pipe.config.detection.confidence_threshold = confidence

    # 임시 파일로 저장
    suffix = Path(file.filename).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = pipe.run(
            tmp_path,
            domain=domain if domain else None,
            save_to_db=save_assets,
        )

        metadata = result.get("metadata", {})
        return DetectResponse(
            status=result["status"],
            job_id=metadata.get("job_id", ""),
            total_detections=result["stages"]["detection"]["count"],
            total_assets=metadata.get("total_assets", 0),
            summary=metadata.get("summary", {}),
            elapsed=result["total_elapsed"],
            output_dir=metadata.get("job_id", ""),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.get("/api/jobs")
async def list_jobs():
    """작업 목록 조회"""
    pipe = get_pipeline()
    return pipe.db.get_all_jobs()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """작업 상세 조회"""
    pipe = get_pipeline()
    assets = pipe.db.get_job_assets(job_id)
    if not assets:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "assets": assets}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """작업 삭제"""
    pipe = get_pipeline()
    if pipe.db.delete_job(job_id):
        return {"status": "deleted", "job_id": job_id}
    raise HTTPException(status_code=404, detail="Job not found")


@app.post("/api/search")
async def search_assets(req: SearchRequest):
    """에셋 검색"""
    pipe = get_pipeline()
    results = pipe.db.search_assets(
        domain=req.domain,
        class_name=req.class_name,
        min_confidence=req.min_confidence,
        limit=req.limit,
    )
    return {"total": len(results), "assets": results}


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """시스템 통계"""
    pipe = get_pipeline()
    stats = pipe.get_stats()
    db = stats["db_stats"]
    return StatsResponse(
        total_jobs=db["total_jobs"],
        total_assets=db["total_assets"],
        by_domain=db.get("by_domain", {}),
        by_class=db.get("by_class", {}),
        model_info=stats["model_info"],
    )


@app.get("/api/classes")
async def get_classes():
    """클래스 정의 조회"""
    from artparse.config import CHARACTER_CLASSES, UI_CLASSES, BACKGROUND_CLASSES, UNIFIED_CLASSES
    return {
        "character": CHARACTER_CLASSES,
        "ui": UI_CLASSES,
        "background": BACKGROUND_CLASSES,
        "unified": UNIFIED_CLASSES,
    }
