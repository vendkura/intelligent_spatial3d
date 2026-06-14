import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("SCENE_DATA_DIR", BASE_DIR / "data"))

INPUT_DIR = DATA_DIR / "input"
POSES_DIR = DATA_DIR / "poses"
SEMANTIC_2D_DIR = DATA_DIR / "semantic_2d"
OUTPUT_DIR = DATA_DIR / "output"

# Preprocessing defaults
DEFAULT_MAX_RESOLUTION = 1600
DEFAULT_MIN_RESOLUTION = 800
DEFAULT_VIDEO_FPS = 2.0

# Detection defaults
DEFAULT_DETECTION_PROMPT = (
    "door . window . chair . table . desk . monitor . lamp . shelf . "
    "plant . wall . floor . ceiling . stairs . cabinet . sofa . bed . "
    "sink . toilet . refrigerator . oven"
)
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# Training defaults
DEFAULT_TRAIN_ITERATIONS = 30000
DEFAULT_SH_DEGREE = 3
DEFAULT_DENSIFY_UNTIL = 15000

PIPELINE_VERSION = "0.1.0"
