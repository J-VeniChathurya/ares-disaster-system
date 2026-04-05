# config.py  —  ARES project settings
# Edit this file only. Everything else reads from here.
# ─────────────────────────────────────────────────────

# ── Dataset paths ──────────────────────────────────────────
# Point these to your actual xBD folders.
# tier1 and tier3 are loaded together for training.
TIER1_DIR = "data/tier1"   # contains images/, labels/, masks/
TIER3_DIR = "data/tier3"   # same structure as tier1

# How to split the combined dataset
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# remaining 0.10 → test

# ── Image settings ─────────────────────────────────────────
CHIP_SIZE  = 512   # pixels. Use 256 if running on CPU (faster but less accurate)
OVERLAP    = 64    # overlap between adjacent chips during inference

# ── Training settings ──────────────────────────────────────
BATCH_SIZE  = 4    # reduce to 2 if GPU runs out of memory
MAX_EPOCHS  = 50
LR          = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4   # set to 0 on Windows if you get DataLoader errors

# ── Model settings ─────────────────────────────────────────
ENCODER     = "efficientnet-b4"   # backbone — good balance of speed vs accuracy
ENCODER_W   = "imagenet"          # pretrained weights
DROPOUT     = 0.25

# ── Loss weights (must sum to a sensible total) ────────────
LAMBDA_DAMAGE = 1.0   # main task — most important
LAMBDA_FLOOD  = 0.5
LAMBDA_CHANGE = 0.4

# ── Inference settings ─────────────────────────────────────
NDWI_THRESHOLD     = 0.15   # higher = fewer flood false positives
BLOCKAGE_MIN_CLASS = 2      # damage class >= this blocks a road (0=none,1=minor,2=major,3=destroyed)

# ── Output paths ───────────────────────────────────────────
CHECKPOINT_DIR = "models"
CHECKPOINT_NAME = "best.ckpt"
OUTPUT_DIR     = "outputs"   # inference results go here

# ── Dashboard settings ─────────────────────────────────────
MAPBOX_TOKEN = ""   # paste your free token from mapbox.com (optional — map works without it)
DASHBOARD_PORT = 8501