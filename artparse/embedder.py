"""
ArtParse AI - 스타일 임베딩 모듈 (Phase 3 준비)
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ArtParseConfig, EmbeddingConfig


class StyleEmbedder:
    """CLIP/DINOv2 기반 스타일 임베딩 생성기"""

    def __init__(self, config: ArtParseConfig = None):
        self.config = config or ArtParseConfig()
        self.emb_config = self.config.embedding
        self.model = None
        self.preprocess = None
        self._device = "cpu"
        self._ready = False

    def load_model(self):
        """CLIP 모델 로드"""
        try:
            import torch
            import clip

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model, self.preprocess = clip.load(
                self.emb_config.model_name, device=self._device
            )
            self._ready = True
            print(f"[StyleEmbedder] CLIP 로드 완료: {self.emb_config.model_name} on {self._device}")
        except ImportError:
            print("[StyleEmbedder] clip 미설치 - 임베딩 기능 비활성화")
            print("  설치: pip install git+https://github.com/openai/CLIP.git")
            self._ready = False

        return self

    @property
    def is_ready(self) -> bool:
        return self._ready

    def embed_image(self, image_input) -> np.ndarray | None:
        """이미지 임베딩 벡터 생성"""
        if not self._ready:
            return None

        import torch

        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input).convert("RGB")
        else:
            img = image_input.convert("RGB")

        processed = self.preprocess(img).unsqueeze(0).to(self._device)

        with torch.no_grad():
            features = self.model.encode_image(processed)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten()

    def embed_text(self, text: str) -> np.ndarray | None:
        """텍스트 임베딩 벡터 생성 (검색용)"""
        if not self._ready:
            return None

        import torch
        import clip

        tokens = clip.tokenize([text]).to(self._device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten()

    def embed_batch(self, image_paths: list) -> dict:
        """배치 임베딩"""
        results = {}
        for path in image_paths:
            vec = self.embed_image(path)
            if vec is not None:
                results[str(path)] = vec
        return results

    def similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """코사인 유사도"""
        return float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))

    def search(self, query_vec: np.ndarray, db_vectors: dict, top_k: int = 10) -> list:
        """유사도 기반 검색"""
        scores = []
        for key, vec in db_vectors.items():
            sim = self.similarity(query_vec, vec)
            scores.append({"key": key, "similarity": round(sim, 4)})
        scores.sort(key=lambda x: x["similarity"], reverse=True)
        return scores[:top_k]
