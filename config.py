import os
import torch

class Config:
    # 项目路径
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    SAVE_DIR = os.path.join(ROOT_DIR, 'saved_models')
    LOG_DIR = os.path.join(ROOT_DIR, 'logs')
    
    # 图像参数
    IMAGE_SIZE = 256
    NUM_CHANNELS = 1  
    NUM_CLASSES = 2  
    
    # 训练参数
    BATCH_SIZE = 8
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # 优化器参数
    OPTIMIZER = 'Adam'
    BETAS = (0.9, 0.999)
    MOMENTUM = 0.9
    
    # 学习率调度
    SCHEDULER = 'ReduceLROnPlateau'
    PATIENCE = 10
    FACTOR = 0.5
    
    # 数据增强
    AUGMENTATION = True
    ROTATION_RANGE = 15
    WIDTH_SHIFT_RANGE = 0.1
    HEIGHT_SHIFT_RANGE = 0.1
    HORIZONTAL_FLIP = True
    VERTICAL_FLIP = False
    
    # 设备
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 模型保存
    SAVE_BEST_ONLY = True
    SAVE_EVERY = 10
    
    # 早停
    EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 20
    MIN_DELTA = 0.001
    
    def __init__(self):
        self._create_dirs()
    
    def _create_dirs(self):
        dirs = [self.DATA_DIR, self.TRAIN_DIR, self.VAL_DIR, 
                self.TEST_DIR, self.SAVE_DIR, self.LOG_DIR]
        for d in dirs:
            if not os.path.exists(d):
                os.makedirs(d)

config = Config()
