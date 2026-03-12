"""
ArtParse AI - API 스키마
"""
from pydantic import BaseModel, Field
from typing import Optional


class DetectRequest(BaseModel):
    domain: Optional[str] = Field(None, description="character / ui / background / None=all")
    confidence: float = Field(0.35, ge=0.0, le=1.0)
    save_assets: bool = Field(True)


class DetectResponse(BaseModel):
    status: str
    job_id: str = ""
    total_detections: int = 0
    total_assets: int = 0
    summary: dict = {}
    elapsed: float = 0.0
    output_dir: str = ""


class SearchRequest(BaseModel):
    domain: Optional[str] = None
    class_name: Optional[str] = None
    min_confidence: float = 0.0
    limit: int = 50


class StatsResponse(BaseModel):
    total_jobs: int = 0
    total_assets: int = 0
    by_domain: dict = {}
    by_class: dict = {}
    model_info: dict = {}
