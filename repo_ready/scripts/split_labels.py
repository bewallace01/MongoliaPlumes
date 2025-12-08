import json
from pathlib import Path

def split_labels(all_labels_file, split_file, output_dir='data/splits'):
    """
    Split exported Label Studio labels into train/val/test sets
    
    Args:
        all_labels_file: Path to exported Label Studio JSON file (all labels)
        split_file: Path to train_test_split.json file
        output_dir: Directory to save split label files
    """
    all_labels_file = Path(all_labels_file)
    split_file = Path(split_file)
    output_dir = Path(output_dir)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load split file
    with open(split_file, 'r') as f:
        split_data = json.load(f)
    
    # Load all labels from Label Studio
    with open(all_labels_file, 'r') as f:
        all_labels = json.load(f)
    
    # Create mapping from image filename to label
    # Label Studio exports often prefix filenames with UUIDs, e.g. "uuid-20241105_AOI_crop.png"
    label_map = {}

    for label in all_labels:
        image_path = label.get('data', {}).get('image', '')
        if not isinstance(image_path, str):
            continue

        image_name = Path(image_path).name

        normalized_name = image_name
        if '-' in image_name:
            prefix, rest = image_name.split('-', 1)
            if rest.lower().endswith(('.png', '.tif', '.jpg', '.jpeg')) and rest[:2].isdigit():
                normalized_name = rest

        label_map[normalized_name] = label
    
    # Split labels by set
    train_labels = []
    val_labels = []
    test_labels = []
    
    # Get image lists from split file
    train_images = set(split_data['train']['images'])
    val_images = set(split_data['validation']['images'])
    test_images = set(split_data['test']['images'])
    
    # Assign labels to sets
    for image_name, label in label_map.items():
        if image_name in train_images:
            train_labels.append(label)
        elif image_name in val_images:
            val_labels.append(label)
        elif image_name in test_images:
            test_labels.append(label)
        else:
            print(f"Warning: {image_name} not found in split file")
    
    # Save split label files
    train_file = output_dir / 'train_labels.json'
    val_file = output_dir / 'val_labels.json'
    test_file = output_dir / 'test_labels.json'
    
    with open(train_file, 'w') as f:
        json.dump(train_labels, f, indent=2)
    
    with open(val_file, 'w') as f:
        json.dump(val_labels, f, indent=2)
    
    with open(test_file, 'w') as f:
        json.dump(test_labels, f, indent=2)
    
    print(f"{'='*60}")
    print("LABELS SPLIT SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"Train labels: {len(train_labels)} images -> {train_file}")
    print(f"Validation labels: {len(val_labels)} images -> {val_file}")
    print(f"Test labels: {len(test_labels)} images -> {test_file}")
    print(f"\n{'='*60}")
    print("NEXT STEPS:")
    print(f"{'='*60}")
    print("1. Train your model using: {train_file}")
    print("2. Validate during training using: {val_file}")
    print("3. Test final model using: {test_file} (only once!)")
    print("="*60)
    
    return {
        'train': train_file,
        'validation': val_file,
        'test': test_file
    }

if __name__ == "__main__":
    import sys
    
    # Default file paths
    all_labels_file = 'all_labels.json'  # Export from Label Studio
    split_file = 'train_test_split.json'  # Created by split_train_test.py
    
    if len(sys.argv) > 1:
        all_labels_file = sys.argv[1]
    if len(sys.argv) > 2:
        split_file = sys.argv[2]
    
    if not Path(all_labels_file).exists():
        print(f"Error: {all_labels_file} not found!")
        print("\nUsage:")
        print("1. Export all labels from Label Studio as 'all_labels.json'")
        print("2. Run: python scripts/split_labels.py [all_labels.json] [train_test_split.json]")
        sys.exit(1)
    
    if not Path(split_file).exists():
        print(f"Error: {split_file} not found!")
        print("Run: python scripts/split_train_test.py first")
        sys.exit(1)
    
    split_labels(all_labels_file, split_file)

