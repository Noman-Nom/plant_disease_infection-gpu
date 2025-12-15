"""
Analyze and organize 114 disease classes.

Shows:
- All disease classes with frequencies
- Plant-disease associations
- Class imbalance statistics
- Grouping suggestions for training
"""
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / 'data' / 'raw'


def main():
    # Load COCO annotations
    with open(DATA_RAW / 'annotation_train.json', 'r') as f:
        train_coco = json.load(f)

    # Load metadata
    metadata = pd.read_csv(DATA_RAW / 'Metadatav2.csv')

    # Build category mapping
    cat_id_to_cat = {cat['id']: cat for cat in train_coco.get('categories', [])}
    
    # Count annotations per category
    class_counts = defaultdict(int)
    for ann in train_coco['annotations']:
        class_counts[ann['category_id']] += 1

    # Map annotations to images and metadata
    image_id_to_filename = {img['id']: img['file_name'] for img in train_coco['images']}
    
    # Build disease -> plant mapping from metadata
    disease_to_plants = defaultdict(set)
    plant_to_diseases = defaultdict(set)
    
    for _, row in metadata.iterrows():
        disease = row['Disease'].strip() if pd.notna(row['Disease']) else 'unknown'
        plant = row['Plant'].strip() if pd.notna(row['Plant']) else 'unknown'
        disease_to_plants[disease].add(plant)
        plant_to_diseases[plant].add(disease)

    print("=" * 80)
    print("DATASET CLASS ORGANIZATION ANALYSIS")
    print("=" * 80)
    
    print(f"\n📊 SUMMARY:")
    print(f"  Total disease classes in COCO: {len(class_counts)}")
    print(f"  Total disease classes in metadata CSV: {metadata['Disease'].nunique()}")
    print(f"  Total plant types: {metadata['Plant'].nunique()}")
    print(f"  Total images: {len(metadata)}")
    print(f"  Total annotations: {len(train_coco['annotations'])}")
    
    # Sort by frequency
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n📋 CLASS FREQUENCIES (114 classes):")
    print(f"{'Rank':<6} {'Class ID':<10} {'Count':<10} {'%':<10} {'Plant Type(s)':<40}")
    print("-" * 90)
    
    total_annotations = sum(class_counts.values())
    for rank, (class_id, count) in enumerate(sorted_classes, 1):
        pct = (count / total_annotations) * 100
        cat_name = cat_id_to_cat.get(class_id, {}).get('name', f'Class {class_id}')
        
        # Try to find plant from metadata
        plants_list = list(disease_to_plants.get(cat_name, set()))
        plants_str = ', '.join(plants_list) if plants_list else 'N/A'
        
        print(f"{rank:<6} {class_id:<10} {count:<10} {pct:<10.2f}% {plants_str:<40}")

    # Statistics
    counts_array = [count for _, count in sorted_classes]
    print(f"\n📊 CLASS IMBALANCE STATISTICS:")
    print(f"  Min samples/class:    {min(counts_array)}")
    print(f"  Max samples/class:    {max(counts_array)}")
    print(f"  Mean samples/class:   {sum(counts_array) / len(counts_array):.1f}")
    print(f"  Median samples/class: {sorted(counts_array)[len(counts_array)//2]:.1f}")
    print(f"  Imbalance ratio:      {max(counts_array) / min(counts_array):.1f}x")
    
    # Group by imbalance level
    low_freq = [c for _, c in sorted_classes if c < 50]
    med_freq = [c for _, c in sorted_classes if 50 <= c < 200]
    high_freq = [c for _, c in sorted_classes if c >= 200]
    
    print(f"\n📈 CLASS DISTRIBUTION BY FREQUENCY:")
    print(f"  Low frequency (<50):    {len(low_freq)} classes, {sum(low_freq):,} total samples")
    print(f"  Medium frequency (50-200): {len(med_freq)} classes, {sum(med_freq):,} total samples")
    print(f"  High frequency (≥200):   {len(high_freq)} classes, {sum(high_freq):,} total samples")
    
    # Plant-level analysis
    print(f"\n🌱 PLANT TYPES AND DISEASE COUNTS:")
    plant_disease_counts = []
    for plant in sorted(plant_to_diseases.keys()):
        diseases = plant_to_diseases[plant]
        plant_disease_counts.append((plant, len(diseases)))
    
    plant_disease_counts.sort(key=lambda x: x[1], reverse=True)
    for plant, disease_count in plant_disease_counts[:15]:
        plant_images = len(metadata[metadata['Plant'] == plant])
        print(f"  {plant:<25} {disease_count:>3} diseases  {plant_images:>6} images")
    
    # Suggestions
    print(f"\n💡 ORGANIZATION STRATEGIES:")
    print(f"""
1. HIERARCHICAL APPROACH (Recommended):
   - Train per-plant models (35 models for 35 plants)
   - Faster convergence, better per-plant performance
   - Use ensemble/voting for multi-plant inference
   - Reduces class imbalance within each plant

2. CONSOLIDATION:
   - Group rare diseases (<20 samples) into 'other' class
   - Reduces from 114 → ~100 classes
   - Less effective but simpler

3. MULTI-TASK LEARNING:
   - Task 1: Predict plant type (35 classes)
   - Task 2: Predict disease given plant (avg ~3 per plant)
   - Leverages plant structure in labels

4. SEMANTIC GROUPING:
   - Group by disease category: rust, blight, spot, rot, etc.
   - ~20-30 broader categories
   - Good for interpretability

5. CLASS WEIGHTING:
   - Use weighted cross-entropy loss
   - Weight ∝ 1 / class_frequency
   - Handles imbalance at training time

📌 NEXT STEPS:
   a) Choose one approach above (hierarchical recommended)
   b) Create grouped dataset manifests in outputs/manifests/
   c) Update src/data/dataset.py to support chosen grouping
   d) Train models with appropriate strategy
    """)
    
    # Save detailed report to CSV
    report_data = []
    for rank, (class_id, count) in enumerate(sorted_classes, 1):
        pct = (count / total_annotations) * 100
        cat_name = cat_id_to_cat.get(class_id, {}).get('name', f'Class {class_id}')
        plants_list = list(disease_to_plants.get(cat_name, set()))
        report_data.append({
            'rank': rank,
            'class_id': class_id,
            'class_name': cat_name,
            'count': count,
            'percentage': pct,
            'plants': '; '.join(plants_list),
        })
    
    report_df = pd.DataFrame(report_data)
    report_path = PROJECT_ROOT / 'outputs' / 'metadata' / 'class_analysis_114classes.csv'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_path, index=False)
    print(f"\n📁 Detailed report saved to: {report_path}")


if __name__ == '__main__':
    main()
