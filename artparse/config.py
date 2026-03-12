"""
ArtParse AI 설정 및 클래스 정의
"""
from pathlib import Path
from dataclasses import dataclass, field

# ============================================================
#  경로 설정
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATASETS_DIR = BASE_DIR / "datasets"

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ============================================================
#  클래스 정의 - Phase 1 MVP
# ============================================================

# 캐릭터 파츠 (20 classes)
CHARACTER_CLASSES = {
    # Core Parts
    0: "face",
    1: "hair",
    2: "eye",
    3: "mouth",
    4: "ear",
    5: "body",
    6: "arm",
    7: "hand",
    8: "leg",
    9: "foot",
    # Costume / Item
    10: "top",
    11: "bottom",
    12: "dress",
    13: "outer",
    14: "shoes",
    15: "hat",
    16: "glasses",
    17: "ribbon",
    18: "weapon",
    19: "accessory",
}

# UI 클래스 (15 classes)
UI_CLASSES = {
    0: "button",
    1: "icon",
    2: "panel",
    3: "dialog",
    4: "tooltip",
    5: "tab",
    6: "progress_bar",
    7: "hp_bar",
    8: "inventory_slot",
    9: "minimap",
    10: "skill_button",
    11: "notification",
    12: "currency",
    13: "quest_panel",
    14: "chat_box",
}

# 배경 클래스 (14 classes)
BACKGROUND_CLASSES = {
    0: "sky",
    1: "cloud",
    2: "building",
    3: "road",
    4: "grass",
    5: "tree",
    6: "water",
    7: "rock",
    8: "mountain",
    9: "indoor_wall",
    10: "floor",
    11: "lighting_effect",
    12: "particle_effect",
    13: "background_object",
}

# 통합 클래스 맵 (전체 49 classes)
UNIFIED_CLASSES = {}
_offset = 0
for cid, cname in CHARACTER_CLASSES.items():
    UNIFIED_CLASSES[_offset + cid] = f"char_{cname}"
_offset += len(CHARACTER_CLASSES)
for cid, cname in UI_CLASSES.items():
    UNIFIED_CLASSES[_offset + cid] = f"ui_{cname}"
_offset += len(UI_CLASSES)
for cid, cname in BACKGROUND_CLASSES.items():
    UNIFIED_CLASSES[_offset + cid] = f"bg_{cname}"

# 도메인별 클래스 범위
CHARACTER_RANGE = (0, len(CHARACTER_CLASSES) - 1)
UI_RANGE = (len(CHARACTER_CLASSES), len(CHARACTER_CLASSES) + len(UI_CLASSES) - 1)
BG_RANGE = (len(CHARACTER_CLASSES) + len(UI_CLASSES),
            len(CHARACTER_CLASSES) + len(UI_CLASSES) + len(BACKGROUND_CLASSES) - 1)


# ============================================================
#  모델 설정
# ============================================================
@dataclass
class DetectionConfig:
    model_scale: str = "m"  # n/s/m/b/l/x
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    image_size: int = 640
    device: str = "auto"  # auto, cpu, 0, 0,1 ...
    max_detections: int = 300


@dataclass
class ExtractionConfig:
    min_crop_size: int = 16           # 최소 크롭 크기 (px)
    min_area_ratio: float = 0.001     # 원본 대비 최소 면적 비율
    padding_ratio: float = 0.05       # 바운딩박스 패딩 비율
    save_format: str = "png"          # png, webp
    generate_thumbnail: bool = True
    thumbnail_size: tuple = (128, 128)
    remove_background: bool = True    # SAM 세그멘테이션 사용 여부


@dataclass
class EmbeddingConfig:
    model_name: str = "ViT-B/32"  # CLIP model
    batch_size: int = 32
    dimension: int = 512


@dataclass
class ArtParseConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    output_dir: Path = OUTPUTS_DIR
    domain: str = "all"  # all, character, ui, background
