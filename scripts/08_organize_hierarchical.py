"""l,,,k
Organize dataset hierarchically by plant type.

Creates per-plant train/val/test manifests:
- outputs/manifests/wheat_train.csv
- outputs/manifests/wheat_val.csv
- outputs/manifests/wheat_test.csv
... (35 plants × 3 splits)

Each manifest has columns:
  image_path, mask_path, disease_id, disease_name, plant_type
"""
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / 'data' / 'raw'
MANIFESTS_DIR = PROJECT_ROOT / 'outputs' / 'manifests'
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 80)
    print("ORGANIZING DATASET HIERARCHICALLY BY PLANT TYPE")
    print("=" * 80)
    
    # Load all annotations
    print("\n📥 Loading annotations...")
    with open(DATA_RAW / 'annotation_train.json', 'r') as f:
        train_coco = json.load(f)
    with open(DATA_RAW / 'annotation_val.json', 'r') as f:
        val_coco = json.load(f)
    with open(DATA_RAW / 'annotation_test.json', 'r') as f:
        test_coco = json.load(f)

    # Load metadata
    print("📥 Loading metadata...")
    metadata = pd.read_csv(DATA_RAW / 'Metadatav2.csv')

    # Build mappings
    cat_id_to_name = {cat['id']: cat.get('name', f'disease_{cat["id"]}') 
                      for cat in train_coco.get('categories', [])}
    
    # Map image_name -> disease, plant from metadata
    image_name_to_info = {}
    for _, row in metadata.iterrows():
        img_name = row['Name']
        image_name_to_info[img_name] = {
            'disease': row['Disease'].strip(),
            'plant': row['Plant'].strip(),
            'split': row['Split'].strip(),
        }

    # Build per-split image mapping
    splits_coco = {
        'train': train_coco,
        'val': val_coco,
        'test': test_coco,
    }

    # Organize by plant
    plant_data = defaultdict(lambda: {'train': [], 'val': [], 'test': []})

    for split, coco in splits_coco.items():
        print(f"\n🔍 Processing {split} split...")
        
        for img_info in coco['images']:
            file_name = img_info['file_name']
            img_id = img_info['id']
            
            # Get plant and disease from metadata
            if file_name not in image_name_to_info:
                print(f"  ⚠️  {file_name} not in metadata, skipping")
                continue
            
            info = image_name_to_info[file_name]
            plant = info['plant']
            disease = info['disease']
            
            # Get disease ID from COCO annotations for this image
            anns = [ann for ann in coco['annotations'] if ann['image_id'] == img_id]
            if not anns:
                print(f"  ⚠️  {file_name} has no annotations, skipping")
                continue
            
            # Use first annotation (assume single disease per image, but could be multiple)
            disease_id = anns[0]['category_id']
            
            # Build paths
            img_path = DATA_RAW / 'images' / split / file_name
            mask_name = Path(file_name).with_suffix('.png').name
            mask_path = DATA_RAW / 'annotations' / split / mask_name
            
            # Verify files exist
            if not img_path.exists():
                print(f"  ⚠️  Image not found: {img_path}")
                continue
            if not mask_path.exists():
                print(f"  ⚠️  Mask not found: {mask_path}")
                continue
            
            # Add to plant data
            record = {
                'image_path': str(img_path.relative_to(PROJECT_ROOT)),
                'mask_path': str(mask_path.relative_to(PROJECT_ROOT)),
                'disease_id': disease_id,
                'disease_name': disease,
                'plant_type': plant,
                'image_id': img_id,
            }
            plant_data[plant][split].append(record)
    
    # Save per-plant manifests
    print(f"\n💾 Saving per-plant manifests...")
    all_plants = sorted(plant_data.keys())
    
    for plant in all_plants:
        for split in ['train', 'val', 'test']:
            records = plant_data[plant][split]
            if not records:
                print(f"  ⚠️  {plant} has no {split} data")
                continue
            
            df = pd.DataFrame(records)
            manifest_path = MANIFESTS_DIR / f"{plant.lower().replace(' ', '_')}_{split}.csv"
            df.to_csv(manifest_path, index=False)
            print(f"  ✓ {manifest_path.name}: {len(records)} records")

    # Generate summary report
    print(f"\n📊 HIERARCHICAL ORGANIZATION SUMMARY:")
    print(f"{'Plant':<25} {'Diseases':<10} {'Train':<10} {'Val':<10} {'Test':<10} {'Total':<10}")
    print("-" * 80)
    
    total_records = {'train': 0, 'val': 0, 'test': 0}
    for plant in all_plants:
        diseases = set()
        for split in ['train', 'val', 'test']:
            for record in plant_data[plant][split]:
                diseases.add(record['disease_name'])
        
        train_count = len(plant_data[plant]['train'])
        val_count = len(plant_data[plant]['val'])
        test_count = len(plant_data[plant]['test'])
        total = train_count + val_count + test_count
        
        print(f"{plant:<25} {len(diseases):<10} {train_count:<10} {val_count:<10} {test_count:<10} {total:<10}")
        
        total_records['train'] += train_count
        total_records['val'] += val_count
        total_records['test'] += test_count

    print("-" * 80)
    total = total_records['train'] + total_records['val'] + total_records['test']
    print(f"{'TOTAL':<25} {'':<10} {total_records['train']:<10} {total_records['val']:<10} {total_records['test']:<10} {total:<10}")

    # Generate plant summary JSON
    print(f"\n📁 Generating plant summary...")
    plant_summary = {}
    for plant in all_plants:
        diseases = set()
        for split in ['train', 'val', 'test']:
            for record in plant_data[plant][split]:
                diseases.add(record['disease_name'])
        
        plant_summary[plant] = {
            'num_diseases': len(diseases),
            'diseases': sorted(list(diseases)),
            'num_train': len(plant_data[plant]['train']),
            'num_val': len(plant_data[plant]['val']),
            'num_test': len(plant_data[plant]['test']),
        }
    
    summary_path = MANIFESTS_DIR / 'plant_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(plant_summary, f, indent=2)
    print(f"  ✓ Summary saved to: {summary_path}")

    print(f"\n✅ HIERARCHICAL ORGANIZATION COMPLETE!")
    print(f"📁 All manifests saved to: {MANIFESTS_DIR}")
    print(f"\nNext steps:")
    print(f"  1. Review per-plant manifests in outputs/manifests/")
    print(f"  2. Use src/data/hierarchical_dataset.py to load data")
    print(f"  3. Train per-plant models using src/training/train_per_plant.py")


if __name__ == '__main__':
    main()
