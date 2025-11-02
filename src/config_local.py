# src/config_local.py

# Model and thresholds
MODEL_PATH = "yolov8n.pt"      # ultralytics will download if missing
CONF_THRESH = 0.35
TOP_K = 3

# Obstacle: if bbox height takes > this ratio of frame height -> consider obstacle
OBSTACLE_HEIGHT_RATIO = 0.35

# Consider area > this as 'close' (tune per camera / resolution)
CLOSE_AREA_THRESHOLD = 20000

# Speech settings
SPEECH_RATE = 160
