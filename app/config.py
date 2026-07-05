import os

IS_HUGGINGFACE = os.getenv("SPACE_ID") is not None

if IS_HUGGINGFACE:
    DATA_PATH = "data/processed"
    RAW_PATH = "data/raw"
else:
    DATA_PATH = r"D:\CricMetric-AI\data\processed"
    RAW_PATH = r"D:\CricMetric-AI\data\raw"