from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
# BASE_DIR = Path.home() / "Desktop" / "IRT"

# the downloaded datasets will go here
DATA_DIR = BASE_DIR / "data"

RESULTS_DIR = BASE_DIR / "experimental-results"

PLOTS_DIR = BASE_DIR / "plots"

LOGGER_NAME = "IRT"
