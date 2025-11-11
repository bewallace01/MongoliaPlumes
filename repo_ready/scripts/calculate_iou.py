import json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

def polygon_from_label_studio(annotation):
    """
    Extract polygon coordinates from Label Studio annotation format
    """
    if 'value' not in annotation:
        return None
    
    value = annotation['value']
    if 'points' not in value:
        return None
    
    # Label Studio polygon format: points are in [x, y] format as percentages
    points = value['points']
    coords = [(p['x'], p['y']) for p in points]
    
    return Polygon(coords)

def calculate_iou_polygons(poly1, poly2):
    """
    Calculate IoU between two polygons
    """
    if poly1 is None or poly2 is None:
        return 0.0
    
    try:
        # Calculate intersection
        intersection = poly1.intersection(poly2).area
        
        # Calculate union
        union = poly1.union(poly2).area
        
        # IoU = intersection / union
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return iou
    except Exception as e:
        print(f"Error calculating IoU: {e}")
        return 0.0

def calculate_iou_from_labels(labels_file1, labels_file2=None):
    """
    Calculate IoU from Label Studio exports
    
    Args:
        labels_file1: First Label Studio export (ground truth or first labeling)
        labels_file2: Second Label Studio export (optional, for consistency checking)
    """
    labels_file1 = Path(labels_file1)
    
    # Load first set of labels
    with open(labels_file1, 'r') as f:
        labels1 = json.load(f)
    
    # If second file provided, compare two labelings
    if labels_file2:
        labels_file2 = Path(labels_file2)
        with open(labels_file2, 'r') as f:
            labels2 = json.load(f)
        
        return calculate_iou_between_labelings(labels1, labels2)
    
    # Otherwise, calculate statistics for single labeling
    return calculate_labeling_statistics(labels1)

def calculate_iou_between_labelings(labels1, labels2):
    """
    Calculate IoU between two labelings (for consistency checking)
    """
    # Create mapping by image name
    labels1_map = {}
    for label in labels1:
        image_path = label.get('data', {}).get('image', '')
        image_name = Path(image_path).name
        labels1_map[image_name] = label
    
    labels2_map = {}
    for label in labels2:
        image_path = label.get('data', {}).get('image', '')
        image_name = Path(image_path).name
        labels2_map[image_name] = label
    
    # Calculate IoU for matching images
    ious = []
    matched_images = []
    
    for image_name in labels1_map:
        if image_name not in labels2_map:
            continue
        
        label1 = labels1_map[image_name]
        label2 = labels2_map[image_name]
        
        # Extract polygons from annotations
        poly1 = None
        poly2 = None
        
        # Get annotations (Label Studio format)
        annotations1 = label1.get('annotations', [])
        annotations2 = label2.get('annotations', [])
        
        if annotations1 and annotations2:
            # Get first annotation (assuming single annotator)
            ann1 = annotations1[0] if annotations1 else {}
            ann2 = annotations2[0] if annotations2 else {}
            
            # Get results (polygon annotations)
            results1 = ann1.get('result', [])
            results2 = ann2.get('result', [])
            
            # Find polygon annotations
            for r in results1:
                if r.get('type') == 'polygonlabels' or r.get('type') == 'polygon':
                    poly1 = polygon_from_label_studio(r)
                    break
            
            for r in results2:
                if r.get('type') == 'polygonlabels' or r.get('type') == 'polygon':
                    poly2 = polygon_from_label_studio(r)
                    break
        
        if poly1 and poly2:
            iou = calculate_iou_polygons(poly1, poly2)
            ious.append(iou)
            matched_images.append(image_name)
    
    if not ious:
        print("No matching polygon annotations found for IoU calculation")
        return None
    
    # Calculate statistics
    mean_iou = np.mean(ious)
    median_iou = np.median(ious)
    std_iou = np.std(ious)
    min_iou = np.min(ious)
    max_iou = np.max(ious)
    
    print(f"{'='*60}")
    print("IoU STATISTICS (Consistency Check)")
    print(f"{'='*60}")
    print(f"Number of matched images: {len(ious)}")
    print(f"Mean IoU: {mean_iou:.3f}")
    print(f"Median IoU: {median_iou:.3f}")
    print(f"Std IoU: {std_iou:.3f}")
    print(f"Min IoU: {min_iou:.3f}")
    print(f"Max IoU: {max_iou:.3f}")
    print(f"\n{'='*60}")
    print("IoU INTERPRETATION:")
    print(f"{'='*60}")
    print("IoU > 0.7: Excellent agreement")
    print("IoU 0.5-0.7: Good agreement")
    print("IoU 0.3-0.5: Moderate agreement")
    print("IoU < 0.3: Poor agreement")
    print("="*60)
    
    # Save detailed results
    results = {
        'mean_iou': float(mean_iou),
        'median_iou': float(median_iou),
        'std_iou': float(std_iou),
        'min_iou': float(min_iou),
        'max_iou': float(max_iou),
        'n_images': len(ious),
        'per_image_iou': [
            {'image': img, 'iou': float(iou)} 
            for img, iou in zip(matched_images, ious)
        ]
    }
    
    output_file = Path('iou_results.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nDetailed results saved to: {output_file.absolute()}")
    
    return results

def calculate_labeling_statistics(labels):
    """
    Calculate statistics for a single labeling
    """
    total_images = len(labels)
    has_plume = 0
    no_plume = 0
    has_segmentation = 0
    
    for label in labels:
        annotations = label.get('annotations', [])
        if annotations:
            ann = annotations[0]
            results = ann.get('result', [])
            
            for r in results:
                # Check classification
                if r.get('type') == 'choices':
                    choices = r.get('value', {}).get('choices', [])
                    if 'Has Plume' in choices:
                        has_plume += 1
                    elif 'No Plume' in choices:
                        no_plume += 1
                
                # Check segmentation
                if r.get('type') == 'polygonlabels' or r.get('type') == 'polygon':
                    has_segmentation += 1
    
    print(f"{'='*60}")
    print("LABELING STATISTICS")
    print(f"{'='*60}")
    print(f"Total images: {total_images}")
    print(f"Has Plume: {has_plume}")
    print(f"No Plume: {no_plume}")
    print(f"With Segmentation: {has_segmentation}")
    print(f"Segmentation Coverage: {has_segmentation/has_plume*100:.1f}%" if has_plume > 0 else "N/A")
    print("="*60)
    
    return {
        'total': total_images,
        'has_plume': has_plume,
        'no_plume': no_plume,
        'has_segmentation': has_segmentation
    }

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Single labeling stats: python scripts/calculate_iou.py <labels.json>")
        print("  Compare two labelings: python scripts/calculate_iou.py <labels1.json> <labels2.json>")
        print("\nExamples:")
        print("  # Check statistics for your labels")
        print("  python scripts/calculate_iou.py all_labels.json")
        print("\n  # Compare Week 1 vs Week 2 (consistency check)")
        print("  python scripts/calculate_iou.py reference_labels_week1.json reference_labels_week2.json")
        sys.exit(1)
    
    labels_file1 = sys.argv[1]
    labels_file2 = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not Path(labels_file1).exists():
        print(f"Error: {labels_file1} not found!")
        sys.exit(1)
    
    if labels_file2 and not Path(labels_file2).exists():
        print(f"Error: {labels_file2} not found!")
        sys.exit(1)
    
    if labels_file2:
        calculate_iou_from_labels(labels_file1, labels_file2)
    else:
        calculate_iou_from_labels(labels_file1)

