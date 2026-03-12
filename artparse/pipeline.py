"""
ArtParse AI - 메인 파이프라인
Image → Detection → Extraction → Embedding → DB
"""
import time
from pathlib import Path

from .config import ArtParseConfig
from .detector import ArtDetector
from .extractor import AssetExtractor
from .embedder import StyleEmbedder
from .database import AssetDatabase


class ArtParsePipeline:
    """
    ArtParse 통합 파이프라인

    사용법:
        pipeline = ArtParsePipeline()
        pipeline.initialize()
        result = pipeline.run("my_character.png", domain="character")
    """

    def __init__(self, config: ArtParseConfig = None):
        self.config = config or ArtParseConfig()
        self.detector = ArtDetector(self.config)
        self.extractor = AssetExtractor(self.config)
        self.embedder = StyleEmbedder(self.config)
        self.db = AssetDatabase()
        self._initialized = False

    def initialize(self, model_path: str = None, skip_embedding: bool = False):
        """파이프라인 초기화: 모델 로드"""
        print("=" * 50)
        print("  ArtParse AI 파이프라인 초기화")
        print("=" * 50)

        # 탐지 모델
        self.detector.load_model(model_path)

        # 세그멘테이션 (선택)
        self.extractor.load_segmentor()

        # 임베딩 (선택)
        if not skip_embedding:
            self.embedder.load_model()

        self._initialized = True
        print("\n[Pipeline] 초기화 완료\n")
        return self

    def run(
        self,
        image_input,
        domain: str = None,
        output_dir: Path = None,
        job_id: str = None,
        save_to_db: bool = True,
    ) -> dict:
        """
        전체 파이프라인 실행

        Args:
            image_input: 이미지 경로, PIL.Image, numpy array
            domain: character / ui / background / None(all)
            output_dir: 출력 경로 (None이면 자동)
            job_id: 작업 ID (None이면 자동)
            save_to_db: DB 저장 여부

        Returns:
            파이프라인 결과 dict
        """
        if not self._initialized:
            raise RuntimeError("initialize()를 먼저 호출하세요.")

        t_start = time.time()
        result = {"stages": {}}

        # Stage 1: Detection
        t0 = time.time()
        detections = self.detector.detect(image_input, domain=domain)
        result["stages"]["detection"] = {
            "count": len(detections),
            "elapsed": round(time.time() - t0, 3),
        }
        print(f"  [1/3] 탐지 완료: {len(detections)}개 객체 ({result['stages']['detection']['elapsed']}s)")

        if not detections:
            result["status"] = "no_detections"
            result["total_elapsed"] = round(time.time() - t_start, 3)
            return result

        # Stage 2: Extraction
        t0 = time.time()
        metadata = self.extractor.extract(
            image_input, detections,
            output_dir=output_dir, job_id=job_id,
        )
        result["stages"]["extraction"] = {
            "count": metadata["total_assets"],
            "elapsed": round(time.time() - t0, 3),
        }
        result["metadata"] = metadata
        print(f"  [2/3] 추출 완료: {metadata['total_assets']}개 에셋 ({result['stages']['extraction']['elapsed']}s)")

        # Stage 3: Embedding (선택)
        if self.embedder.is_ready and metadata["total_assets"] > 0:
            t0 = time.time()
            asset_dir = Path(self.config.output_dir) / metadata["job_id"]
            embedded = 0
            for asset in metadata["assets"]:
                asset_path = asset_dir / asset["filename"]
                if asset_path.exists():
                    vec = self.embedder.embed_image(str(asset_path))
                    if vec is not None:
                        asset["embedding_norm"] = float(vec.sum())
                        embedded += 1
            result["stages"]["embedding"] = {
                "count": embedded,
                "elapsed": round(time.time() - t0, 3),
            }
            print(f"  [3/3] 임베딩 완료: {embedded}개 ({result['stages']['embedding']['elapsed']}s)")
        else:
            result["stages"]["embedding"] = {"count": 0, "elapsed": 0, "skipped": True}
            print(f"  [3/3] 임베딩 건너뜀")

        # DB 저장
        if save_to_db:
            self.db.register_job(metadata)
            print(f"  [DB] 작업 등록 완료: {metadata['job_id']}")

        result["status"] = "success"
        result["total_elapsed"] = round(time.time() - t_start, 3)
        result["summary"] = metadata.get("summary", {})

        print(f"\n  총 소요시간: {result['total_elapsed']}s")
        return result

    def run_batch(self, image_paths: list, domain: str = None) -> list:
        """배치 처리"""
        results = []
        for i, path in enumerate(image_paths):
            print(f"\n--- [{i+1}/{len(image_paths)}] {Path(path).name} ---")
            try:
                r = self.run(path, domain=domain)
                results.append({"path": str(path), "result": r})
            except Exception as e:
                results.append({"path": str(path), "error": str(e)})
        return results

    def search_similar(self, query, top_k: int = 10) -> list:
        """유사 에셋 검색"""
        if not self.embedder.is_ready:
            return []
        # query가 텍스트면 텍스트 임베딩, 이미지면 이미지 임베딩
        if isinstance(query, str) and not Path(query).exists():
            vec = self.embedder.embed_text(query)
        else:
            vec = self.embedder.embed_image(query)
        if vec is None:
            return []
        # 현재는 간이 구현 - Phase 3에서 벡터 DB로 전환
        return []

    def get_stats(self) -> dict:
        """시스템 통계"""
        return {
            "model_info": self.detector.get_model_info(),
            "embedding_ready": self.embedder.is_ready,
            "db_stats": self.db.get_stats(),
        }
