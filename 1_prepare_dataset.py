import os
import shutil
import random
from pathlib import Path

def create_dataset_structure(base_path, train_ratio=0.8):
    """
    Organize dataset into train/validation splits for both mask/no-mask categories
    
    Expected folder structure before running:
    dataset/
    ├── with_mask/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── without_mask/
        ├── image1.jpg
        ├── image2.jpg
        └── ...
    """
    
    # Create output directory structure
    base_path = Path(base_path)
    
    # Create directories
    os.makedirs(f'{base_path}/train/with_mask', exist_ok=True)
    os.makedirs(f'{base_path}/train/without_mask', exist_ok=True)
    os.makedirs(f'{base_path}/validation/with_mask', exist_ok=True)
    os.makedirs(f'{base_path}/validation/without_mask', exist_ok=True)
    
    # Process with_mask images
    with_mask_path = f'{base_path}/with_mask'
    if os.path.exists(with_mask_path):
        images = os.listdir(with_mask_path)
        random.shuffle(images)
        split_idx = int(len(images) * train_ratio)
        
        for img in images[:split_idx]:
            src = os.path.join(with_mask_path, img)
            dst = os.path.join(base_path, 'train/with_mask', img)
            shutil.copy2(src, dst)
        
        for img in images[split_idx:]:
            src = os.path.join(with_mask_path, img)
            dst = os.path.join(base_path, 'validation/with_mask', img)
            shutil.copy2(src, dst)
        
        print(f"✓ With Mask - Train: {split_idx}, Validation: {len(images) - split_idx}")
    
    # Process without_mask images
    without_mask_path = f'{base_path}/without_mask'
    if os.path.exists(without_mask_path):
        images = os.listdir(without_mask_path)
        random.shuffle(images)
        split_idx = int(len(images) * train_ratio)
        
        for img in images[:split_idx]:
            src = os.path.join(without_mask_path, img)
            dst = os.path.join(base_path, 'train/without_mask', img)
            shutil.copy2(src, dst)
        
        for img in images[split_idx:]:
            src = os.path.join(without_mask_path, img)
            dst = os.path.join(base_path, 'validation/without_mask', img)
            shutil.copy2(src, dst)
        
        print(f"✓ Without Mask - Train: {split_idx}, Validation: {len(images) - split_idx}")
    
    print("\n✓ Dataset organized successfully!")
    print(f"Train data: {base_path}/train/")
    print(f"Validation data: {base_path}/validation/")

if __name__ == "__main__":
    # Update this path to your dataset location
    DATASET_PATH = "./dataset"
    create_dataset_structure(DATASET_PATH, train_ratio=0.8)