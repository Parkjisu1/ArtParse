"""
ArtParse AI - YOLOv10 기반 객체 탐지 모듈
"""
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image

from .config import (
    ArtParseConfig, DetectionConfig, MODELS_DIR,
    UNIFIED_CLASSES, CHARACTER_RANGE, UI_RANGE, BG_RANGE,
)


@dataclass
class Detection:
    class_id: int
    class_name: str
    domain: str          # character / ui / background
    confidence: float
    bbox: list           # [x1, y1, x2, y2] absolute pixels
    bbox_norm: list      # [x1, y1, x2, y2] normalized 0~1
    area_ratio: float    # bbox area / image area

    def to_dict(self):
        return asdict(self)


class ArtDetector:
    """YOLOv10 기반 아트워크 객체 탐지기"""

    def __init__(self, config: ArtParseConfig = None):
        self.config = config or ArtParseConfig()
        self.det_config = self.config.detection
        self.model = None
        self._model_path = None

    def load_model(self, model_path: str = None):
        """
        모델 로드.
        - model_path가 .pt 파일이면 직접 로드
        - 없으면 pretrained yolov10{scale} 로드
        """
        try:
            from ultralytics import YOLOv10
        except ImportError:
            from ultralytics import YOLO as YOLOv10

        if model_path and Path(model_path).exists():
            self._model_path = model_path
            self.model = YOLOv10(model_path)
        else:
            scale = self.det_config.model_scale
            model_name = f"yolov10{scale}"
            # 로컬 캐시 확인
            local_pt = MODELS_DIR / f"{model_name}.pt"
            if local_pt.exists():
                self.model = YOLOv10(str(local_pt))
            else:
                self.model = YOLOv10(f"jameslahm/{model_name}")
            self._model_path = model_name

        if self.det_config.device != "auto":
            self.model.to(self.det_config.device)

        print(f"[ArtDetector] 모델 로드 완료: {self._model_path}")
        return self

    def detect(self, image_input, domain: str = None) -> list[Detection]:
        """
        이미지에서 객체 탐지 수행.

        Args:
            image_input: 이미지 경로(str/Path), PIL.Image, 또는 numpy array
            domain: 필터링할 도메인 (character/ui/background/None=all)

        Returns:
            Detection 리스트
        """
        if self.model is None:
            raise RuntimeError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")

        # 이미지 크기 확인
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input)
        else:
            img = image_input

        img_w, img_h = img.size
        img_area = img_w * img_h

        # 추론
        results = self.model.predict(
            source=image_input,
            conf=self.det_config.confidence_threshold,
            iou=self.det_config.iou_threshold,
            imgsz=self.det_config.image_size,
            max_det=self.det_config.max_detections,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # 클래스 매핑
                cls_name = UNIFIED_CLASSES.get(cls_id, f"unknown_{cls_id}")

                # 도메인 판별
                det_domain = self._get_domain(cls_id)

                # 도메인 필터
                if domain and det_domain != domain:
                    continue

                # 면적 비율
                bbox_area = (x2 - x1) * (y2 - y1)
                area_ratio = bbox_area / img_area if img_area > 0 else 0

                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    domain=det_domain,
                    confidence=round(conf, 4),
                    bbox=[round(v, 1) for v in [x1, y1, x2, y2]],
                    bbox_norm=[
                        round(x1 / img_w, 4), round(y1 / img_h, 4),
                        round(x2 / img_w, 4), round(y2 / img_h, 4),
                    ],
                    area_ratio=round(area_ratio, 6),
                ))

        # confidence 내림차순 정렬
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_batch(self, image_paths: list, domain: str = None) -> dict:
        """배치 탐지"""
        results = {}
        for path in image_paths:
            path_str = str(path)
            try:
                dets = self.detect(path_str, domain=domain)
                results[path_str] = dets
            except Exception as e:
                results[path_str] = {"error": str(e)}
        return results

    def _get_domain(self, cls_id: int) -> str:
        if CHARACTER_RANGE[0] <= cls_id <= CHARACTER_RANGE[1]:
            return "character"
        elif UI_RANGE[0] <= cls_id <= UI_RANGE[1]:
            return "ui"
        elif BG_RANGE[0] <= cls_id <= BG_RANGE[1]:
            return "background"
        return "unknown"

    def get_model_info(self) -> dict:
        return {
            "model_path": str(self._model_path),
            "scale": self.det_config.model_scale,
            "image_size": self.det_config.image_size,
            "confidence_threshold": self.det_config.confidence_threshold,
            "total_classes": len(UNIFIED_CLASSES),
        }
