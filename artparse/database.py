"""
ArtParse AI - 에셋 데이터베이스 모듈
Phase 1: JSON 파일 기반 간이 DB
Phase 2+: PostgreSQL + pgvector 전환 예정
"""
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional

from .config import OUTPUTS_DIR


class AssetDatabase:
    """파츠 에셋 데이터베이스"""

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or (OUTPUTS_DIR / "asset_db.json")
        self._data = self._load()

    def _load(self) -> dict:
        if self.db_path.exists():
            with open(self.db_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "jobs": [],
            "assets": [],
            "stats": {"total_jobs": 0, "total_assets": 0},
        }

    def _save(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def register_job(self, metadata: dict):
        """추출 작업 결과를 DB에 등록"""
        job_record = {
            "job_id": metadata["job_id"],
            "source": metadata["source"],
            "source_size": metadata["source_size"],
            "timestamp": metadata["timestamp"],
            "total_assets": metadata["total_assets"],
            "summary": metadata["summary"],
        }
        self._data["jobs"].append(job_record)

        for asset in metadata.get("assets", []):
            asset_record = {
                **asset,
                "job_id": metadata["job_id"],
                "source": metadata["source"],
                "registered_at": datetime.now().isoformat(),
            }
            self._data["assets"].append(asset_record)

        self._data["stats"]["total_jobs"] = len(self._data["jobs"])
        self._data["stats"]["total_assets"] = len(self._data["assets"])
        self._save()

    def search_assets(
        self,
        domain: Optional[str] = None,
        class_name: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 50,
    ) -> list:
        """에셋 검색"""
        results = []
        for asset in self._data["assets"]:
            if domain and asset.get("domain") != domain:
                continue
            if class_name and class_name not in asset.get("class_name", ""):
                continue
            if asset.get("confidence", 0) < min_confidence:
                continue
            results.append(asset)
            if len(results) >= limit:
                break
        return results

    def get_stats(self) -> dict:
        """통계 조회"""
        stats = {
            "total_jobs": len(self._data["jobs"]),
            "total_assets": len(self._data["assets"]),
            "by_domain": {},
            "by_class": {},
            "recent_jobs": self._data["jobs"][-5:] if self._data["jobs"] else [],
        }
        for asset in self._data["assets"]:
            d = asset.get("domain", "unknown")
            c = asset.get("class_name", "unknown")
            stats["by_domain"][d] = stats["by_domain"].get(d, 0) + 1
            stats["by_class"][c] = stats["by_class"].get(c, 0) + 1
        return stats

    def get_all_jobs(self) -> list:
        return self._data["jobs"]

    def get_job_assets(self, job_id: str) -> list:
        return [a for a in self._data["assets"] if a.get("job_id") == job_id]

    def delete_job(self, job_id: str) -> bool:
        """작업 및 관련 에셋 삭제"""
        before_jobs = len(self._data["jobs"])
        self._data["jobs"] = [j for j in self._data["jobs"] if j["job_id"] != job_id]
        self._data["assets"] = [a for a in self._data["assets"] if a.get("job_id") != job_id]

        if len(self._data["jobs"]) < before_jobs:
            # 출력 디렉토리 삭제
            job_dir = OUTPUTS_DIR / job_id
            if job_dir.exists():
                shutil.rmtree(job_dir)
            self._data["stats"]["total_jobs"] = len(self._data["jobs"])
            self._data["stats"]["total_assets"] = len(self._data["assets"])
            self._save()
            return True
        return False
