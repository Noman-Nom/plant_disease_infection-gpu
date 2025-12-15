# 🎨 Visual Guide: CSV Benefits & Model Architecture

## Part 1: CSV Data Flow in Your Full-Stack Application

### **Data Journey from Raw Images to Prediction**

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAW DATASET PHASE                            │
│  11,457 images + 77,394 pixel-level masks (raw binary)         │
│  114 disease classes across 35 plants                          │
│  Massive class imbalance: 160x ratio                           │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│              HIERARCHICAL ORGANIZATION PHASE                   │
│  scripts/08_organize_hierarchical.py processes data           │
│  Groups by plant type (35 groups)                             │
│  Splits train/val/test per plant (105 groups total)           │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                CSV MANIFEST FILES CREATED                       │
│                                                                 │
│  outputs/manifests/                                            │
│  ├── wheat_train.csv      (1,242 records)    ← Reference       │
│  ├── wheat_val.csv        (192 records)        image paths,    │
│  ├── wheat_test.csv       (358 records)        mask paths,     │
│  ├── tomato_train.csv     (623 records)        disease names   │
│  ├── tomato_val.csv       (97 records)                         │
│  ├── tomato_test.csv      (181 records)                        │
│  └── ... (99 more files for other plants)                      │
│                                                                 │
│  Each CSV row:                                                  │
│  ┌────────────────────────────────────────────┐               │
│  │ image_path                                 │               │
│  │ mask_path                                  │               │
│  │ disease_id (global COCO ID)               │               │
│  │ disease_name (readable: "wheat stripe...") │               │
│  │ plant_type ("Wheat")                       │               │
│  │ image_id (original COCO ID)                │               │
│  └────────────────────────────────────────────┘               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────┴──────┬──────────────┐
                    │             │              │
         ┌──────────▼──┐  ┌──────▼──┐  ┌──────▼──────┐
         │  TRAINING   │  │  VALID  │  │   TESTING   │
         │   PHASE     │  │  PHASE  │  │   PHASE     │
         └──────────────┘  └─────────┘  └─────────────┘
                    │             │              │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                  INFERENCE/DEPLOYMENT PHASE                     │
│                                                                 │
│  CSV Used for:                                                  │
│  ├─ Load disease name mapping (disease_id → disease_name)      │
│  ├─ Track prediction history (store which images predicted)     │
│  ├─ Generate performance reports (by plant)                    │
│  ├─ Audit trail (which model version used)                    │
│  └─ A/B testing (compare models on same test set)              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Part 2: Why CSV is Better Than Alternatives

### **Comparison: CSV vs JSON vs Database**

```
┌─────────────────────────────────────────────────────────────────┐
│                      FILE SIZE                                  │
├─────────────────────────────────────────────────────────────────┤
│  CSV:  105 files × 50KB average = 5.25 MB total      ✅ BEST   │
│  JSON: 105 files × 120KB average = 12.6 MB total    (verbose)  │
│  DB:   SQLite 50MB or PostgreSQL with overhead      (overkill)  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      LOAD TIME                                  │
├─────────────────────────────────────────────────────────────────┤
│  CSV:  pd.read_csv() = 50ms                        ✅ FASTEST   │
│  JSON: json.load() = 150ms                                      │
│  DB:   Query + connect = 200-500ms                              │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   VERSION CONTROL                               │
├─────────────────────────────────────────────────────────────────┤
│  CSV:  Can commit to Git (tiny, human-readable)     ✅ BEST    │
│  JSON: Can commit but verbose (git bloat)                       │
│  DB:   Cannot commit (binary, large)               ❌ BAD      │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   INSPECTION                                    │
├─────────────────────────────────────────────────────────────────┤
│  CSV:  head -5 file.csv in terminal                ✅ EASIEST  │
│  JSON: cat file.json | jq                                       │
│  DB:   Need SQL client                                          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   REPRODUCIBILITY                               │
├─────────────────────────────────────────────────────────────────┤
│  CSV:  Same file = same order = same model result   ✅ PERFECT │
│  JSON: Order preserved but larger                               │
│  DB:   Requires backup/snapshot                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Part 3: CSV Usage Examples in Code

### **Example 1: Training Script Loads CSV**

```python
import pandas as pd
from src.data.hierarchical_dataset import PlantDiseaseDataset

# Load manifest
manifest = pd.read_csv('outputs/manifests/wheat_train.csv')

# Quick stats
print(f"Total samples: {len(manifest)}")
print(f"Diseases: {manifest['disease_name'].unique()}")
print(f"Disease distribution:\n{manifest['disease_name'].value_counts()}")

# Create dataset
dataset = PlantDiseaseDataset(
    manifest_path='outputs/manifests/wheat_train.csv',
    split='train'
)

# CSV helps with:
# ✓ Know exact sample count for progress bar
# ✓ Verify no missing files before training
# ✓ Check class balance
# ✓ Reproduce exact data split
```

### **Example 2: Inference Service Uses CSV**

```python
# app.py - FastAPI backend
import pandas as pd
from fastapi import FastAPI, UploadFile

app = FastAPI()

# Load disease mappings from CSV
disease_manifests = {
    plant: pd.read_csv(f'outputs/manifests/{plant}_train.csv')
    for plant in PLANT_NAMES
}

@app.post('/predict')
async def predict(plant: str, file: UploadFile):
    # Get plant-specific manifest
    manifest = disease_manifests[plant]
    
    # Run model
    mask, disease_id = model(image)
    
    # Lookup disease name from CSV ✓ CSV saves a database query!
    disease_name = manifest[
        manifest['disease_id'] == disease_id
    ]['disease_name'].iloc[0]
    
    return {
        'disease': disease_name,
        'confidence': score,
        'plant': plant
    }
```

### **Example 3: Reporting & Analysis**

```python
import pandas as pd

# Load all test manifests
results = {}
for plant in PLANT_NAMES:
    test_manifest = pd.read_csv(f'outputs/manifests/{plant}_test.csv')
    
    # Predictions
    predictions = model_predict(plant, test_manifest)
    
    # Merge predictions with original data
    test_manifest['predicted_disease'] = predictions
    test_manifest['correct'] = (
        test_manifest['disease_id'] == 
        test_manifest['predicted_disease']
    )
    
    # Calculate accuracy per disease
    accuracy_per_disease = test_manifest.groupby('disease_name')[
        'correct'
    ].mean()
    
    results[plant] = {
        'accuracy': accuracy_per_disease.mean(),
        'per_disease': accuracy_per_disease
    }

# Generate report
report = pd.DataFrame(results).T
report.to_csv('outputs/results/accuracy_report.csv')
```

### **Example 4: Database Import (PostgreSQL)**

```python
import pandas as pd
from sqlalchemy import create_engine

# Load CSV
manifest = pd.read_csv('outputs/manifests/wheat_train.csv')

# Connect to PostgreSQL
engine = create_engine('postgresql://user:pass@localhost/plantdb')

# Import to database ✓ CSV makes this one line!
manifest.to_sql('disease_manifests', engine, if_exists='append')

# Now can query
sql = """
SELECT disease_name, COUNT(*) as count
FROM disease_manifests
WHERE plant_type = 'Wheat'
GROUP BY disease_name
ORDER BY count DESC;
"""

results = pd.read_sql(sql, engine)
```

---

## Part 4: Model Architecture Visualization

### **U-Net Architecture (Recommended)**

```
INPUT IMAGE
1024×1024×3
    │
    ▼
┌───────────────┐
│  ENCODER      │  Skip Connection 1
│  (Downsampling)
│               │  ───────────────┐
├───────────────┤                 │
│ Conv 1        │                 │
│ 512×512×64    │                 │
├───────────────┤                 │
│ Conv 2        │  Skip Connection 2
│ 256×256×128   │  ───────┐       │
├───────────────┤          │       │
│ Conv 3        │  Skip Connection 3
│ 128×128×256   │  ───┐    │       │
├───────────────┤      │    │       │
│ Conv 4        │ Skip │    │       │
│ 64×64×512     │ Conn 4    │       │
└───────────────┘      │    │       │
    │                  │    │       │
    ▼                  │    │       │
┌───────────────┐      │    │       │
│ BOTTLENECK    │      │    │       │
│ 64×64×1024    │      │    │       │
└───────────────┘      │    │       │
    │                  │    │       │
    ▼                  │    │       │
┌───────────────┐      │    │       │
│   DECODER     │      │    │       │
│  (Upsampling) │      │    │       │
│               │      │    │       │
├───────────────┤      │    │       │
│ Deconv 1 +────┼──────┤    │       │
│ Concat        │      │    │       │
│ 128×128×512   │      │    │       │
├───────────────┤      │    │       │
│ Deconv 2 +────┼──────┼────┤       │
│ Concat        │      │    │       │
│ 256×256×256   │      │    │       │
├───────────────┤      │    │       │
│ Deconv 3 +────┼──────┼────┼───┐   │
│ Concat        │      │    │   │   │
│ 512×512×128   │      │    │   │   │
├───────────────┤      │    │   │   │
│ Deconv 4 +────┼──────┼────┼───┼───┤
│ Concat        │      │    │   │   │
│ 1024×1024×64  │      │    │   │   │
└───────────────┘      │    │   │   │
    │                  │    │   │   │
    ▼                  │    │   │   │
┌───────────────┐      │    │   │   │
│ Final Conv    │      │    │   │   │
│ 1×1 convolution       │    │   │   │
│ Output channels = 1   │    │   │   │
└───────────────┘      │    │   │   │
    │                  │    │   │   │
    ▼                  │    │   │   │
OUTPUT MASK            │    │   │   │
1024×1024×1            │    │   │   │
(0=healthy, 1=diseased)│    │   │   │
                       │    │   │   │
SKIP CONNECTIONS: ────────────────┘
"Shortcut paths preserve spatial info"
```

### **DeepLabV3+ Architecture (Alternative)**

```
INPUT
  │
  ▼
┌─────────────────────┐
│ ResNet101 Backbone  │ ← Pre-trained on ImageNet
│ Extract multi-scale │
│ features            │
└────────┬────────────┘
         │
         ▼
    ┌──────────────┐
    │ ASPP Module  │ ← Atrous Spatial Pyramid Pooling
    │              │   Captures multi-scale context:
    │ • 1×1 conv   │   ├─ 1×1 (global context)
    │ • 3×3 rate=6 │   ├─ 3×3 rate=6 (local)
    │ • 3×3 rate=12│   ├─ 3×3 rate=12 (wider)
    │ • 3×3 rate=18│   └─ 3×3 rate=18 (widest)
    └────────┬─────┘
             │
             ▼
    ┌──────────────────┐
    │ Decoder          │
    │ Upsample 4×      │
    │ + Low-level feat │ ← Skip connection from encoder
    └────────┬─────────┘
             │
             ▼
         OUTPUT
    1024×1024 mask
```

---

## Part 5: From CSV to Model Training

### **End-to-End Pipeline**

```
PHASE 1: PREPARATION
┌────────────────────────────────┐
│ CSV Manifest                   │
│ (wheat_train.csv)              │
│ - image_path                   │
│ - mask_path                    │
│ - disease_id                   │
│ - disease_name                 │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ PyTorch Dataset                │
│ (hierarchical_dataset.py)      │
│ 1. Read CSV                    │
│ 2. Load image from disk        │
│ 3. Load mask from disk         │
│ 4. Preprocess & augment        │
│ 5. Return (image, mask) pair   │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ DataLoader                     │
│ (plant_loaders.py)             │
│ Batch size: 16                 │
│ Shuffle: True                  │
│ Multi-worker: 4 CPUs           │
└────────────┬───────────────────┘

PHASE 2: TRAINING
┌────────────────────────────────┐
│ Mini-batch (16 samples)        │
│ ├─ image (16×3×512×512)        │
│ └─ mask (16×1×512×512)         │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ U-Net Model                    │
│ Forward pass                   │
│ prediction (16×1×512×512)      │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Loss Calculation               │
│ Dice Loss + Weighted CE        │
│ total_loss = 0.7*dice +        │
│             0.3*ce             │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Backpropagation                │
│ Update weights                 │
│ loss.backward()                │
│ optimizer.step()               │
└────────────┬───────────────────┘
             │
             ▼ (Repeat for all batches)
             │
             ▼
┌────────────────────────────────┐
│ Epoch complete                 │
│ Validation on val.csv          │
│ Calculate IoU, Dice, Precision │
└────────────┬───────────────────┘
             │
             ▼ (Early stopping if no improvement)
             │
             ▼
┌────────────────────────────────┐
│ Training Complete              │
│ Save best model: wheat_best.pth│
└────────────┬───────────────────┘

PHASE 3: TESTING
┌────────────────────────────────┐
│ Test CSV (wheat_test.csv)      │
│ Load test samples              │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Load best model                │
│ wheat_best.pth                 │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Inference on test set          │
│ Generate predictions           │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Calculate metrics              │
│ ├─ IoU (Intersection/Union)    │
│ ├─ Dice (2*TP/(2*TP+FP+FN))   │
│ ├─ Precision (TP/TP+FP)       │
│ └─ Recall (TP/TP+FN)          │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│ Generate Report CSV            │
│ Save predictions for all plants│
└────────────────────────────────┘
```

---

## Part 6: CSV in Production Deployment

### **Inference Service Architecture**

```
WEB REQUEST
    │
    ▼
┌─────────────────────────────────────┐
│ FastAPI Backend                     │
│ POST /predict                       │
│ {image_bytes, plant_type}           │
└────────┬────────────────────────────┘
         │
         ▼
    ┌──────────────────────────┐
    │ Load Disease Manifest CSV │ ← CSV used for lookup!
    │ disease_id → disease_name │
    └──────────────┬───────────┘
                   │
         ┌─────────┴─────────┐
         │                   │
         ▼                   ▼
    ┌──────────────┐  ┌──────────────┐
    │ Load Model   │  │ Preprocess   │
    │              │  │ Image        │
    │ wheat_       │  │              │
    │ unet.pth     │  │ • Resize     │
    │              │  │ • Normalize  │
    └────────┬─────┘  └────────┬─────┘
             │                 │
             └────────┬────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │ Model Inference        │
         │ Input: image tensor    │
         │ Output: mask + scores  │
         └────────┬───────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │ Look up disease name in CSV│ ✓ Fast: O(1)
         │ disease_id → disease_name  │
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │ Build JSON Response        │
         │ {disease, confidence, mask}│
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │ Store prediction in CSV    │ ✓ CSV as audit log
         │ (append to predictions.csv)│
         └────────┬───────────────────┘
                  │
                  ▼
         RETURN TO CLIENT
         {
           "plant": "wheat",
           "disease": "stripe rust",
           "confidence": 0.92,
           "severity": 42,
           "mask": "base64_encoded"
         }
```

---

## Part 7: Model Comparison Decision Tree

```
START: Choose Your Model
    │
    └─ Q1: Need pixel-level predictions?
       ├─ NO  → Use Classification (ResNet50)
       │       ❌ But you have masks, so this wastes data!
       │
       └─ YES → Use Segmentation ✅ CORRECT
               │
               └─ Q2: Need SOTA accuracy for research paper?
                  ├─ NO, just MVP → Use U-Net ✅ RECOMMENDED
                  │                 • 7.8M params
                  │                 • 2h training per plant
                  │                 • 85% IoU
                  │
                  └─ YES, need SOTA → Choose one:
                     │
                     ├─ DeepLabV3+ (44M params, 4h, 90% IoU)
                     ├─ SegFormer (36M params, 3h, 89% IoU)
                     └─ Mask R-CNN (60M params, 5h, 92% IoU)
```

---

**Bottom Line:**
- ✅ **CSV**: Lightweight, fast, human-readable, reproducible → Perfect for your stack
- ✅ **U-Net**: Simple, proven, 2h training, 85% accuracy → Start here
- ✅ **Segmentation**: Uses all your data, actionable, research-friendly → Better than classification

**Ready to implement training pipeline?** 🚀

