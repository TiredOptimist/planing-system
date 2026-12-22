from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = ROOT / "data"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

STATIONS = ("КС-15", "КС-16", "КС-17", "КС-19")
TARGETS = ("P_in", "P_out")

STEP_HOURS = 2
HORIZON_HOURS = 24
HORIZON_STEPS = HORIZON_HOURS // STEP_HOURS

TEST_FRACTION = 0.2
VALIDATION_FRACTION = 0.15
RANDOM_STATE = 42
