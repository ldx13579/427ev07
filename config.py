import os

class Config:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.data_dir = os.path.join(self.project_dir, 'data')
        self.train_dir = os.path.join(self.data_dir, 'train')
        self.val_dir = os.path.join(self.data_dir, 'val')
        self.test_dir = os.path.join(self.data_dir, 'test')
        
        self.checkpoint_dir = os.path.join(self.project_dir, 'checkpoints')
        self.result_dir = os.path.join(self.project_dir, 'results')
        
        self.image_size = (256, 256)
        self.input_channels = 1
        self.num_classes = 2
        
        self.batch_size = 4
        self.num_epochs = 100
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        
        self.use_augmentation = True
        self.augmentation_prob = 0.5
        
        self.dice_smooth = 1e-6
        self.use_class_weights = True
        self.class_weights = [1.0, 10.0]
        
        self.early_stopping_patience = 15
        self.save_best_only = True
        
        self.model_name = 'unet_lung_nodule'
        self.best_model_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        self.last_model_path = os.path.join(self.checkpoint_dir, 'last_model.pth')
        
        self.seed = 42
        self.device = None
        
    def create_dirs(self):
        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.val_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)

config = Config()
