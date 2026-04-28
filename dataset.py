import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import config


class LungNoduleDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        
        self.image_files = sorted([f for f in os.listdir(images_dir) 
                                    if f.endswith(('.png', '.jpg', '.jpeg'))])
        self.mask_files = sorted([f for f in os.listdir(masks_dir) 
                                   if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        assert len(self.image_files) == len(self.mask_files), \
            "图像数量和掩码数量不一致"
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        mask_path = os.path.join(self.masks_dir, self.mask_files[idx])
        
        image = np.array(Image.open(img_path).convert('L'))
        mask = np.array(Image.open(mask_path).convert('L'))
        
        mask = (mask > 127).astype(np.float32)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)
            image = torch.FloatTensor(image)
        else:
            image = image.float()
        
        if len(mask.shape) == 2:
            mask = np.expand_dims(mask, axis=0)
            mask = torch.FloatTensor(mask)
        else:
            mask = mask.float()
        
        return image, mask


def get_train_transform():
    return A.Compose([
        A.Resize(height=config.IMAGE_SIZE, width=config.IMAGE_SIZE),
        A.Normalize(mean=[0.5], std=[0.5], max_pixel_value=255.0),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, 
                           rotate_limit=15, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        ToTensorV2(),
    ])


def get_val_transform():
    return A.Compose([
        A.Resize(height=config.IMAGE_SIZE, width=config.IMAGE_SIZE),
        A.Normalize(mean=[0.5], std=[0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_data_loaders(batch_size=None, num_workers=2):
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    train_transform = get_train_transform() if config.AUGMENTATION else get_val_transform()
    val_transform = get_val_transform()
    
    train_images_dir = os.path.join(config.TRAIN_DIR, 'images')
    train_masks_dir = os.path.join(config.TRAIN_DIR, 'masks')
    val_images_dir = os.path.join(config.VAL_DIR, 'images')
    val_masks_dir = os.path.join(config.VAL_DIR, 'masks')
    test_images_dir = os.path.join(config.TEST_DIR, 'images')
    test_masks_dir = os.path.join(config.TEST_DIR, 'masks')
    
    train_dataset = LungNoduleDataset(
        train_images_dir, train_masks_dir, train_transform
    ) if os.path.exists(train_images_dir) and os.path.exists(train_masks_dir) else None
    
    val_dataset = LungNoduleDataset(
        val_images_dir, val_masks_dir, val_transform
    ) if os.path.exists(val_images_dir) and os.path.exists(val_masks_dir) else None
    
    test_dataset = LungNoduleDataset(
        test_images_dir, test_masks_dir, val_transform
    ) if os.path.exists(test_images_dir) and os.path.exists(test_masks_dir) else None
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    ) if train_dataset else None
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    ) if val_dataset else None
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    ) if test_dataset else None
    
    return train_loader, val_loader, test_loader


def create_dummy_data():
    """创建虚拟数据用于测试"""
    import matplotlib.pyplot as plt
    
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(config.DATA_DIR, split, 'images')
        mask_dir = os.path.join(config.DATA_DIR, split, 'masks')
        
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)
        
        num_samples = 20 if split == 'train' else 5
        
        for i in range(num_samples):
            image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
            
            mask = np.zeros((512, 512), dtype=np.uint8)
            center_x = np.random.randint(100, 400)
            center_y = np.random.randint(100, 400)
            radius = np.random.randint(20, 60)
            
            y, x = np.ogrid[:512, :512]
            dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            mask[dist <= radius] = 255
            
            Image.fromarray(image).save(os.path.join(img_dir, f'image_{i:04d}.png'))
            Image.fromarray(mask).save(os.path.join(mask_dir, f'mask_{i:04d}.png'))
    
    print(f"虚拟数据已创建在 {config.DATA_DIR}")


if __name__ == '__main__':
    create_dummy_data()
    
    train_loader, val_loader, test_loader = get_data_loaders()
    
    if train_loader:
        for images, masks in train_loader:
            print(f"图像形状: {images.shape}, 类型: {images.dtype}")
            print(f"掩码形状: {masks.shape}, 类型: {masks.dtype}")
            print(f"图像值范围: [{images.min():.4f}, {images.max():.4f}]")
            print(f"掩码唯一值: {torch.unique(masks)}")
            break
