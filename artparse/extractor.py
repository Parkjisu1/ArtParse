"""
ArtParse AI - 파츠 추출 및 에셋화 모듈
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

from .config import ArtParseConfig, ExtractionConfig, OUTPUTS_DIR
from .detector import Detection


class AssetExtractor:
    """탐지 결과를 실사용 가능한 에셋 파일로 변환"""

    def __init__(self, config: ArtParseConfig = None):
        self.config = config or ArtParseConfig()
        self.ext_config = self.config.extraction
        self.segmentor = None

    def load_segmentor(self):
        """SAM 모델 로드 (Phase 2 - 선택적)"""
        if not self.ext_config.remove_background:
            return self

        try:
            from segment_anything import sam_model_registry, SamPredictor
            sam_checkpoint = self.config.output_dir.parent / "models" / "sam_vit_b.pth"
            if sam_checkpoint.exists():
                sam = sam_model_registry["vit_b"](checkpoint=str(sam_checkpoint))
                self.segmentor = SamPredictor(sam)
                print("[AssetExtractor] SAM 모델 로드 완료")
            else:
                print("[AssetExtractor] SAM 체크포인트 없음 - bbox crop 모드로 동작")
                self.ext_config.remove_background = False
        except ImportError:
            print("[AssetExtractor] segment_anything 미설치 - bbox crop 모드로 동작")
            self.ext_config.remove_background = False

        return self

    def extract(
        self,
        image_input,
        detections: list[Detection],
        output_dir: Path = None,
        job_id: str = None,
    ) -> dict:
        """
        탐지 결과를 기반으로 파츠를 추출하여 에셋 파일로 저장.

        Returns:
            {"job_id": ..., "assets": [...], "metadata_path": ..., "summary": {...}}
        """
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input).convert("RGBA")
            source_name = Path(image_input).stem
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input).convert("RGBA")
            source_name = "array_input"
        else:
            img = image_input.convert("RGBA")
            source_name = "pil_input"

        img_w, img_h = img.size
        img_area = img_w * img_h

        # 출력 디렉토리 구성
        if not job_id:
            job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{source_name}"
        if output_dir is None:
            output_dir = self.config.output_dir / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        assets = []
        domain_counts = {}

        for idx, det in enumerate(detections):
            # 품질 필터링
            if not self._pass_quality_check(det, img_w, img_h, img_area):
                continue

            # 패딩 적용된 bbox
            x1, y1, x2, y2 = self._apply_padding(
                det.bbox, img_w, img_h, self.ext_config.padding_ratio
            )

            # 크롭
            if self.ext_config.remove_background and self.segmentor is not None:
                crop = self._segment_crop(img, det.bbox, x1, y1, x2, y2)
            else:
                crop = self._bbox_crop(img, x1, y1, x2, y2)

            # 파일명 생성
            domain_counts[det.domain] = domain_counts.get(det.domain, 0) + 1
            clean_name = det.class_name.replace("char_", "").replace("ui_", "").replace("bg_", "")
            filename = f"{det.domain}_{clean_name}_{domain_counts[det.domain]:03d}"

            # 저장
            asset_path = output_dir / f"{filename}.{self.ext_config.save_format}"
            crop.save(str(asset_path), self.ext_config.save_format.upper())

            # 썸네일 생성
            thumb_path = None
            if self.ext_config.generate_thumbnail:
                thumb_path = output_dir / f"{filename}_thumb.png"
                thumb = crop.copy()
                thumb.thumbnail(self.ext_config.thumbnail_size, Image.LANCZOS)
                thumb.save(str(thumb_path))

            # 에셋 메타데이터
            asset_info = {
                "index": idx,
                "filename": asset_path.name,
                "thumbnail": thumb_path.name if thumb_path else None,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "domain": det.domain,
                "confidence": det.confidence,
                "bbox_original": det.bbox,
                "bbox_padded": [x1, y1, x2, y2],
                "bbox_normalized": det.bbox_norm,
                "crop_size": [crop.width, crop.height],
                "area_ratio": det.area_ratio,
                "hash": self._image_hash(crop),
            }
            assets.append(asset_info)

        # 메타데이터 JSON 저장
        metadata = {
            "job_id": job_id,
            "source": source_name,
            "source_size": [img_w, img_h],
            "timestamp": datetime.now().isoformat(),
            "total_detections": len(detections),
            "total_assets": len(assets),
            "config": {
                "min_crop_size": self.ext_config.min_crop_size,
                "padding_ratio": self.ext_config.padding_ratio,
                "remove_background": self.ext_config.remove_background,
            },
            "summary": self._build_summary(assets),
            "assets": assets,
        }

        meta_path = output_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        # 원본 이미지에 bbox 시각화 저장
        self._save_visualization(img, detections, output_dir / "visualization.png")

        return metadata

    def _pass_quality_check(self, det: Detection, img_w: int, img_h: int, img_area: int) -> bool:
        """품질 기준 통과 여부"""
        x1, y1, x2, y2 = det.bbox
        w = x2 - x1
        h = y2 - y1

        if w < self.ext_config.min_crop_size or h < self.ext_config.min_crop_size:
            return False
        if det.area_ratio < self.ext_config.min_area_ratio:
            return False
        return True

    def _apply_padding(self, bbox: list, img_w: int, img_h: int, ratio: float) -> list:
        """바운딩박스에 패딩 적용"""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        pad_x = w * ratio
        pad_y = h * ratio

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(img_w, x2 + pad_x)
        y2 = min(img_h, y2 + pad_y)

        return [int(x1), int(y1), int(x2), int(y2)]

    def _bbox_crop(self, img: Image.Image, x1: int, y1: int, x2: int, y2: int) -> Image.Image:
        """단순 bbox 크롭"""
        return img.crop((x1, y1, x2, y2))

    def _segment_crop(self, img: Image.Image, original_bbox, x1, y1, x2, y2) -> Image.Image:
        """SAM 세그멘테이션 기반 투명 배경 크롭"""
        img_np = np.array(img.convert("RGB"))
        self.segmentor.set_image(img_np)

        ox1, oy1, ox2, oy2 = original_bbox
        input_box = np.array([ox1, oy1, ox2, oy2])
        masks, scores, _ = self.segmentor.predict(
            box=input_box[None, :],
            multimask_output=True,
        )

        # 최고 점수 마스크 선택
        best_mask = masks[np.argmax(scores)]

        # 마스크 적용하여 투명 배경 생성
        result = img.copy()
        result_np = np.array(result)
        result_np[:, :, 3] = (best_mask * 255).astype(np.uint8)
        result = Image.fromarray(result_np)

        return result.crop((x1, y1, x2, y2))

    def _image_hash(self, img: Image.Image) -> str:
        """이미지 해시 생성 (중복 감지용)"""
        small = img.resize((8, 8), Image.LANCZOS).convert("L")
        pixels = list(small.getdata())
        avg = sum(pixels) / len(pixels)
        bits = "".join("1" if p > avg else "0" for p in pixels)
        return hashlib.md5(bits.encode()).hexdigest()[:12]

    def _build_summary(self, assets: list) -> dict:
        """도메인별 요약 통계"""
        summary = {"by_domain": {}, "by_class": {}}
        for a in assets:
            d = a["domain"]
            c = a["class_name"]
            summary["by_domain"][d] = summary["by_domain"].get(d, 0) + 1
            summary["by_class"][c] = summary["by_class"].get(c, 0) + 1
        return summary

    def _save_visualization(self, img: Image.Image, detections: list[Detection], out_path: Path):
        """탐지 결과 시각화"""
        from PIL import ImageDraw, ImageFont

        vis = img.convert("RGB").copy()
        draw = ImageDraw.Draw(vis)

        DOMAIN_COLORS = {
            "character": (255, 100, 100),
            "ui": (100, 200, 255),
            "background": (100, 255, 100),
            "unknown": (200, 200, 200),
        }

        for det in detections:
            color = DOMAIN_COLORS.get(det.domain, (200, 200, 200))
            x1, y1, x2, y2 = det.bbox

            # bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            # 라벨
            label = f"{det.class_name} {det.confidence:.2f}"
            text_bbox = draw.textbbox((x1, y1 - 14), label)
            draw.rectangle(text_bbox, fill=color)
            draw.text((x1, y1 - 14), label, fill=(0, 0, 0))

        vis.save(str(out_path))
