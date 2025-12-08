import json
import random
from pathlib import Path
from datetime import datetime

def split_train_test(images_dir, test_ratio=0.2, val_ratio=0.1, random_seed=42):
    """
    Split images into train, validation, and test sets
    
    Args:
        images_dir: Directory containing images
        test_ratio: Proportion for test set (default: 0.2 = 20%)
        val_ratio: Proportion for validation set (default: 0.1 = 10%)
        random_seed: Random seed for reproducibility
    """
    images_dir = Path(images_dir)
    
    # Find all PNG files
    all_images = sorted([f for f in images_dir.glob("*.png") 
                        if not f.name.startswith('._')])
    
    if not all_images:
        print(f"No PNG files found in {images_dir}")
        return
    
    total = len(all_images)
    print(f"Total images: {total}")
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    random.shuffle(all_images)
    
    # Calculate split sizes
    test_size = int(total * test_ratio)
    val_size = int(total * val_ratio)
    train_size = total - test_size - val_size
    
    # Split images
    test_images = all_images[:test_size]
    val_images = all_images[test_size:test_size + val_size]
    train_images = all_images[test_size + val_size:]
    
    # Create split file
    split_data = {
        'split_date': datetime.now().isoformat(),
        'total_images': total,
        'train': {
            'count': train_size,
            'images': [img.name for img in train_images]
        },
        'validation': {
            'count': val_size,
            'images': [img.name for img in val_images]
        },
        'test': {
            'count': test_size,
            'images': [img.name for img in test_images]
        },
        'split_ratios': {
            'train': train_size / total,
            'validation': val_size / total,
            'test': test_size / total
        }
    }
    
    # Save split file
    split_file = Path('train_test_split.json')
    with open(split_file, 'w') as f:
        json.dump(split_data, f, indent=2)
    
    print(f"\n{'='*60}")
    print("TRAIN/TEST SPLIT")
    print(f"{'='*60}")
    print(f"Train set: {train_size} images ({train_size/total*100:.1f}%)")
    print(f"Validation set: {val_size} images ({val_size/total*100:.1f}%)")
    print(f"Test set: {test_size} images ({test_size/total*100:.1f}%)")
    print(f"\nSplit saved to: {split_file.absolute()}")
    print(f"\n{'='*60}")
    print("RECOMMENDED WORKFLOW:")
    print(f"{'='*60}")
    print("1. Label ALL images in Label Studio")
    print("2. Export labels from Label Studio")
    print("3. Use this split file to separate train/val/test sets")
    print("4. Train model on train set")
    print("5. Validate on validation set (tune hyperparameters)")
    print("6. Test final model on test set (only once!)")
    print(f"\n{'='*60}")
    print("IMPORTANT:")
    print(f"{'='*60}")
    print("- Test set should ONLY be used for final evaluation")
    print("- Don't look at test set performance during training")
    print("- Use validation set to tune hyperparameters")
    print("- Keep test set completely separate until final evaluation")
    print("="*60)
    
    return split_data

if __name__ == "__main__":
    # Split images from Label Studio directory
    images_dir = Path('labeling_data/media')
    
    # For 110 images, use 70/15/15 split (train/val/test)
    # This gives: ~77 train, ~16 val, ~16 test
    split_data = split_train_test(
        images_dir=images_dir,
        test_ratio=0.15,  # 15% for test
        val_ratio=0.15,  # 15% for validation
        random_seed=42  # For reproducibility
    )

