"""
File cấu hình cho training NN-UNet
"""
import os

class Config:
    # Đường dẫn dữ liệu
    DATA_DIR = "data"
    TRAIN_DIR = os.path.join(DATA_DIR, "training")
    TEST_DIR = os.path.join(DATA_DIR, "test")
    
    # Đường dẫn lưu kết quả
    RESULTS_DIR = "results"
    CHECKPOINTS_DIR = os.path.join(RESULTS_DIR, "checkpoints")
    LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
    VISUALIZATIONS_DIR = os.path.join(RESULTS_DIR, "visualizations")
    
    # Tham số training
    BATCH_SIZE = 2
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Tham số model
    IN_CHANNELS = 2  # CT + PET
    OUT_CHANNELS = 1  # Binary segmentation
    INIT_FEATURES = 32
    
    # Tham số data augmentation
    PATCH_SIZE = (128, 128, 128)  # Kích thước patch 3D
    USE_AUGMENTATION = True
    
    # Tham số loss
    DICE_WEIGHT = 0.5
    BCE_WEIGHT = 0.3
    TOPK_WEIGHT = 0.2
    TOPK_RATIO = 0.5  # Lấy 50% pixels có loss cao nhất
    
    # Tham số validation
    VAL_INTERVAL = 1  # Validate sau mỗi epoch
    SAVE_INTERVAL = 5  # Lưu checkpoint mỗi 5 epoch
    VIS_INTERVAL = 5   # Visualize mỗi 5 epoch
    
    # Device
    DEVICE = "cuda"  # hoặc "cpu"
    NUM_WORKERS = 4
    
    # Random seed
    SEED = 42
