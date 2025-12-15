# 📊 Quick Reference: CSV & Model Selection

## Why CSV Manifests? (Quick Answer)

```
✅ LIGHTWEIGHT        → All 105 CSVs = 1MB total
✅ HUMAN READABLE    → Can open in Excel/text editor
✅ FAST LOADING      → pandas reads in milliseconds
✅ SQL COMPATIBLE    → Import to PostgreSQL easily
✅ API READY         → Convert to JSON for REST endpoints
✅ VERSION CONTROL   → Track in Git, no git-lfs needed
✅ REPRODUCIBLE      → Same data = same model results
```

### CSV Usage in Full-Stack App

```
Training Script          Inference Service           Web API
      ↓                        ↓                        ↓
Load manifest CSV    →   Load manifest CSV      →  Return disease names
  (1,242 wheat       →    (lookup disease IDs   →   to frontend
   train images)     →     + names for results)
         ↓                     ↓                       ↓
Create PyTorch       →  Segmentation Model     →  Display mask overlay
  Dataset            →    (plant-specific)
         ↓                     ↓                       ↓
Train U-Net          →  Output disease class   →  Show treatment
                                                    recommendations
```

---

## Model Architecture: Segmentation vs Classification

### ❌ Why NOT Classification?

```
ResNet50 / EfficientNet
  Input: Leaf image
  Output: "This is wheat stripe rust" (1 prediction)
  
  Problem: You have pixel-level masks!
  ❌ Wasting rich spatial data
  ❌ Can't show WHERE disease is
  ❌ Can't detect multiple diseases on same leaf
  ❌ Less actionable for agronomists
```

### ✅ Why Segmentation? (RECOMMENDED)

```
U-Net / DeepLabV3+ / SegFormer
  Input: Leaf image (1024×1024)
  Output: Pixel map (1024×1024 mask)
  
  Benefit: Uses EVERY PIXEL of your training data
  ✅ Shows diseased regions (red overlay)
  ✅ Calculate severity (% affected area)
  ✅ Detect multiple diseases on same leaf
  ✅ Actionable for field deployment
  ✅ Better research metrics (IoU, Dice)
```

---

## Model Comparison

```
╔═════════════════════════════════════════════════════════════╗
║                  RECOMMENDATION MATRIX                      ║
╠═════════════════╦═════════╦════════════╦═════════╦══════════╣
║ Model           ║ Speed   ║ Accuracy   ║ Memory  ║ Status   ║
╠═════════════════╬═════════╬════════════╬═════════╬══════════╣
║ U-Net (ResNet50)║ ⭐⭐⭐⭐⭐ │ ⭐⭐⭐⭐  │ ⭐⭐⭐⭐⭐ │ 🥇 START │
║ DeepLabV3+      ║ ⭐⭐⭐⭐  │ ⭐⭐⭐⭐⭐ │ ⭐⭐⭐  │ If SOTA  │
║ SegFormer       ║ ⭐⭐⭐⭐  │ ⭐⭐⭐⭐⭐ │ ⭐⭐⭐  │ Modern   │
║ Mask R-CNN      ║ ⭐⭐⭐   │ ⭐⭐⭐⭐⭐ │ ⭐⭐   │ If multi │
║ FCN             ║ ⭐⭐⭐⭐⭐ │ ⭐⭐⭐   │ ⭐⭐⭐⭐⭐ │ Baseline │
╚═════════════════╩═════════╩════════════╩═════════╩══════════╝
```

---

## Phase 1: Use U-Net

### Architecture

```
INPUT (1024×1024×3)
    ↓
┌─────────────────────┐
│   ENCODER           │ ← ResNet50 backbone (pre-trained ImageNet)
│ Downsampling        │
│ 4 conv blocks       │
│ Extract features    │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  BOTTLENECK         │
│ Deepest layer       │
└─────────────────────┘
    ↓
┌─────────────────────┐
│   DECODER           │ ← Skip connections from encoder
│ Upsampling          │
│ 4 transpose conv    │
│ Spatial recovery    │
└─────────────────────┘
    ↓
OUTPUT (1024×1024×1) ← Binary mask (0=healthy, 1=diseased)
```

### Key Specs

```
Parameters:     7.8M (small, easy to train)
Training time:  ~2 hours per plant on RTX 3090
Memory:         ~2GB GPU memory
Inference:      ~80ms per image
Best IoU:       0.75-0.85 (typical for limited data)
```

---

## Loss Function Strategy

```
Total Loss = 0.7 × Dice Loss + 0.3 × Weighted Cross-Entropy

Why combine both?
├─ Dice Loss         → Directly optimizes IoU (spatial accuracy)
├─ Cross-Entropy     → Ensures confident predictions
└─ Weights           → Handle class imbalance (more diseased pixels)
```

---

## Training Strategy for 35 Plants

### Option 1: Sequential (Single GPU)
```
Week 1: Train wheat (2h) + validate
Week 1-2: Train tomato, apple, corn, etc. sequentially
Total time: ~70 hours = 3 days of GPU time
```

### Option 2: Parallel (Multi-GPU)
```
GPU 1: Train wheat
GPU 2: Train tomato
GPU 3: Train apple
GPU 4: Train corn
...
Total time: ~18 hours (4× speedup with 4 GPUs)
```

---

## Full-Stack Application Flow

```
┌──────────────────┐
│  MOBILE USER     │
│  Upload image    │
└────────┬─────────┘
         │
         ▼
    ┌─────────────────────────────────────────┐
    │  BACKEND API (FastAPI)                  │
    │  1. Receive image                       │
    │  2. Preprocess & resize                 │
    │  3. Classify plant type (ResNet50)      │
    └────────┬────────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────────┐
    │  Load Plant-Specific Model              │
    │  E.g., if plant = "wheat"               │
    │    → Load wheat_unet.pth                │
    └────────┬────────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────────┐
    │  U-Net Inference                        │
    │  Input: Preprocessed leaf image         │
    │  Output: Disease mask + confidence      │
    └────────┬────────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────────┐
    │  Post-Processing                        │
    │  1. Calculate severity (% pixels)       │
    │  2. Lookup disease name from CSV        │
    │  3. Generate recommendations            │
    └────────┬────────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────────┐
    │  API Response (JSON)                    │
    │  {                                      │
    │    "plant": "wheat",                    │
    │    "disease": "stripe rust",            │
    │    "confidence": 0.92,                  │
    │    "severity": 42,                      │
    │    "mask_url": "/masks/xyz.png",        │
    │    "treatment": "Apply fungicide"       │
    │  }                                      │
    └────────┬────────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────────┐
    │  FRONTEND (React/Flutter)               │
    │  ✓ Show original image                  │
    │  ✓ Overlay red mask                     │
    │  ✓ Display disease & confidence         │
    │  ✓ Show severity percentage             │
    │  ✓ Treatment recommendations            │
    │  ✓ Save report to database              │
    └─────────────────────────────────────────┘
```

---

## CSV to Model Pipeline

```
CSV Manifest
├─ image_path
├─ mask_path
├─ disease_id
├─ disease_name
├─ plant_type
└─ image_id
    ↓
PyTorch Dataset (hierarchical_dataset.py)
├─ Load image from path
├─ Load mask from path
├─ Apply augmentation (train only)
├─ Resize to 512×512
├─ Remap disease ID (0-indexed per plant)
└─ Return batch dict
    ↓
DataLoader (plant_loaders.py)
├─ Batch size 16
├─ Shuffle training data
├─ Multi-worker loading
└─ Return batches with keys: image, mask, disease_id, disease_name
    ↓
U-Net Model
├─ Input: image (B×3×512×512)
├─ Process through encoder-decoder
└─ Output: mask (B×1×512×512)
    ↓
Loss Calculation
├─ Dice Loss on mask
├─ Weighted Cross-Entropy on disease class
└─ Combined loss: 0.7 × dice + 0.3 × ce
    ↓
Backpropagation & Parameter Update
    ↓
Validation on val.csv
├─ Calculate IoU, Dice, Precision
└─ Save best model if improved
    ↓
Test on test.csv
├─ Final metrics for paper
└─ Deploy best model
```

---

## Database Integration (PostgreSQL)

```sql
-- Table structure
CREATE TABLE disease_manifests (
  id SERIAL PRIMARY KEY,
  image_path VARCHAR(255),
  mask_path VARCHAR(255),
  disease_id INT,
  disease_name VARCHAR(100),
  plant_type VARCHAR(50),
  image_id INT,
  created_at TIMESTAMP DEFAULT NOW()
);

-- Import CSV
COPY disease_manifests FROM '/path/to/wheat_train.csv' 
WITH (FORMAT csv, HEADER);

-- Queries for API
SELECT DISTINCT disease_name 
WHERE plant_type = 'wheat'
ORDER BY disease_name;

SELECT COUNT(*) as sample_count 
GROUP BY disease_name 
WHERE plant_type = 'wheat';
```

---

## Performance Targets

```
Training Phase:
├─ Per-plant training: 2 hours (U-Net on RTX 3090)
├─ Total 35 plants: ~70 hours sequential, ~18 hours parallel
└─ Validation: Real-time (< 5 seconds per plant)

Inference Phase (Production):
├─ API endpoint response: < 500ms (target)
├─ Model inference: < 200ms (U-Net)
├─ Preprocessing: < 100ms
├─ Post-processing: < 100ms
└─ End-to-end: ~300-400ms (acceptable for mobile app)

Accuracy Targets:
├─ Per-plant IoU: > 0.75
├─ Per-plant Dice: > 0.75
├─ Disease classification: > 90% accuracy
└─ Real-world field images: > 85% (with domain adaptation)
```

---

## Next Steps Checklist

- [ ] Create U-Net training script (`scripts/train_plant_model.py`)
- [ ] Create training config (`configs/training_config.yaml`)
- [ ] Train baseline U-Net on wheat
- [ ] Validate metrics (IoU, Dice, F1)
- [ ] Scale to all 35 plants
- [ ] Create inference service (`src/inference/plant_inference.py`)
- [ ] Create FastAPI backend (`app.py`)
- [ ] Create React frontend
- [ ] Deploy to production

---

**Ready to implement U-Net training? I can create the training script now!** 🚀

