import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
from config import config


class LungNoduleDataset(Dataset):
    def __init__(self, data_dir, transform=None, augmentation=False):
        self.data_dir = data_dir
        self.transform = transform
        self.augmentation = augmentation
        
        self.image_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        
        if os.path.exists(self.image_dir) and os.path.exists(self.mask_dir):
            self.image_files = sorted([f for f in os.listdir(self.image_dir) 
                                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        else:
            self.image_files = []
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        image = Image.open(img_path).convert('L')
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
        else:
            mask = Image.new('L', image.size, 0)
        
        image = TF.resize(image, config.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, config.image_size, interpolation=TF.InterpolationMode.NEAREST)
        
        if self.augmentation and random.random() < config.augmentation_prob:
            image, mask = self._augment(image, mask)
        
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.5], std=[0.5])
        
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()
        
        return image, mask
    
    def _augment(self, image, mask):
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
        
        if random.random() < 0.5:
            scale = random.uniform(0.8, 1.2)
            new_size = (int(config.image_size[0] * scale), int(config.image_size[1] * scale))
            image = TF.resize(image, new_size, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, new_size, interpolation=TF.InterpolationMode.NEAREST)
            
            if scale > 1.0:
                crop_size = config.image_size
                i, j, h, w = TF.RandomCrop.get_params(image, output_size=crop_size)
                image = TF.crop(image, i, j, h, w)
                mask = TF.crop(mask, i, j, h, w)
            else:
                pad_h = config.image_size[0] - image.size[1]
                pad_w = config.image_size[1] - image.size[0]
                image = TF.pad(image, (0, 0, pad_w, pad_h), padding_mode='constant')
                mask = TF.pad(mask, (0, 0, pad_w, pad_h), padding_mode='constant')
        
        if random.random() < 0.3:
            image = TF.adjust_brightness(image, brightness_factor=random.uniform(0.8, 1.2))
            image = TF.adjust_contrast(image, contrast_factor=random.uniform(0.8, 1.2))
        
        return image, mask


def get_data_loaders():
    train_dataset = LungNoduleDataset(
        config.train_dir,
        augmentation=config.use_augmentation
    )
    
    val_dataset = LungNoduleDataset(
        config.val_dir,
        augmentation=False
    )
    
    test_dataset = LungNoduleDataset(
        config.test_dir,
        augmentation=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


class SyntheticDataset(Dataset):
    def __init__(self, num_samples=100, image_size=(256, 256)):
        self.num_samples = num_samples
        self.image_size = image_size
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        image = np.random.normal(0.5, 0.3, self.image_size).astype(np.float32)
        image = np.clip(image, 0, 1)
        
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        if random.random() > 0.3:
            num_nodules = random.randint(1, 3)
            for _ in range(num_nodules):
                center_x = random.randint(30, self.image_size[1] - 30)
                center_y = random.randint(30, self.image_size[0] - 30)
                radius = random.randint(8, 25)
                
                y, x = np.ogrid[:self.image_size[0], :self.image_size[1]]
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                nodule_mask = (dist <= radius).astype(np.float32)
                
                mask = np.maximum(mask, nodule_mask)
                
                image += nodule_mask * random.uniform(0.2, 0.5)
                image = np.clip(image, 0, 1)
        
        image = torch.from_numpy(image).unsqueeze(0)
        image = (image - 0.5) / 0.5
        
        mask = torch.from_numpy(mask).unsqueeze(0)
        
        return image, mask


def get_synthetic_loaders(num_train=500, num_val=100, num_test=100):
    train_dataset = SyntheticDataset(num_train, config.image_size)
    val_dataset = SyntheticDataset(num_val, config.image_size)
    test_dataset = SyntheticDataset(num_test, config.image_size)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, test_loader
