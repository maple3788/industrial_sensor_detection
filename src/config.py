from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# CMAPSS default subset. FD001 is a common lightweight starting point.
TRAIN_FILE = RAW_DIR / "train_FD001.txt"
TEST_FILE = RAW_DIR / "test_FD001.txt"
RUL_FILE = RAW_DIR / "RUL_FD001.txt"

# Sensor columns in CMAPSS format (3 settings + 21 sensors).
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]

# Feature engineering defaults.
ROLLING_WINDOWS = (5, 10, 20)
SLOPE_WINDOW = 10
MIN_POINTS_PER_UNIT = 30

# Isolation Forest defaults.
IFOREST_CONTAMINATION = 0.03
IFOREST_N_ESTIMATORS = 300
RANDOM_SEED = 42

# Score thresholding / alerting defaults.
# Use a train-score quantile and ignore early warm-up cycles.
SCORE_THRESHOLD_QUANTILE = 0.90
WARMUP_CYCLES = 20
# Require K consecutive candidate anomalies before raising alert.
CONSECUTIVE_ALERTS = 1

# Sweep defaults for alert calibration.
SWEEP_QUANTILES = (0.90, 0.92, 0.94, 0.95, 0.97)
SWEEP_CONSECUTIVE_K = (1, 2, 3)

# Proxy anomaly definition:
# last N cycles before failure are treated as "degradation zone".
DEGRADATION_HORIZON = 40

# Unit-level early warning evaluation horizons (cycles before end-of-life).
UNIT_EARLY_WARNING_HORIZONS = (10, 20, 30)
