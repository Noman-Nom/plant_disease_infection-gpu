# 🌾 WHEAT U-NET TRAINING GUIDE
## Single Model Training - Complete Workflow

---

## ✅ SELECTION SUMMARY

### Why WHEAT? 🌾

```
🥇 BEST CHOICE FOR FIRST MODEL

Dataset Ranking:
─────────────────────────────────────────────────────────────────
Rank  Plant        Train     Val    Test   Diseases   Score
─────────────────────────────────────────────────────────────────
 1.   🥇 WHEAT     1,242    192    358      8       90/100  ⭐
 2.   🥈 TOMATO      623     97    181      7       65/100
 3.   🥉 SOYBEAN     545     85    158      6       56/100
─────────────────────────────────────────────────────────────────

Reasons WHEAT is Best:
✅ Largest training dataset (1,242 samples)
✅ Good disease diversity (8 classes)
✅ Optimal training time (~1-2 hours)
✅ Established baseline for comparisons
✅ High expected accuracy (85-92% IoU)
✅ Good amount of validation data (192 samples)
```

### WHEAT Dataset Details 🌾

```
Plant:              WHEAT
Training Samples:   1,242 images + masks
Validation Samples: 192 images + masks
Test Samples:       358 images + masks
Total:              1,792 images + masks
─────────────────────────────────────────────────

Disease Classes:    8
1. wheat bacterial leaf streak (black chaff)
2. wheat head scab
3. wheat leaf rust
4. wheat loose smut
5. wheat powdery mildew
6. wheat septoria blotch
7. wheat stem rust
8. wheat stripe rust

Class Imbalance:    3.06x (248 max / 81 min - GOOD)
Mask Type:          Grayscale (pixel-level)
Image Format:       JPEG
Mask Format:        PNG (8-bit)
Image Size:         Variable → Resized to 512×512
```

---

## 🚀 SETUP & INSTALLATION

### Step 1: Verify PyTorch Installation ✅

```bash
# Check if PyTorch is installed
conda run -n plantseg python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
PyTorch: 2.x.x
CUDA: True  (or False if CPU-only)
```

### Step 2: Install PyTorch (if needed)

```bash
# For GPU (CUDA 11.8)
conda install -n plantseg pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y

# For CPU (if no GPU)
conda install -n plantseg pytorch torchvision -c pytorch -y
```

### Step 3: Verify Installation

```bash
conda run -n plantseg python -c "
import torch
import torchvision
print(f'✅ PyTorch {torch.__version__}')
print(f'✅ Torchvision {torchvision.__version__}')
print(f'✅ CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✅ CUDA Device: {torch.cuda.get_device_name(0)}')
    print(f'✅ CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"
```

---

## 🏋️ TRAINING

### Quick Start (Recommended)

```bash
# Navigate to project
cd /home/muhammad-noman/PlantSegmentation

# Run training with default parameters
conda run -n plantseg python scripts/01_train_wheat_unet.py

# Training will start immediately
# Expected time: 1-2 hours on GPU
```

### Custom Parameters

```bash
# Custom batch size, learning rate, and epochs
conda run -n plantseg python scripts/01_train_wheat_unet.py \
  --batch_size 32 \
  --lr 0.001 \
  --epochs 100
```

### Training Parameters

```python
Configuration:
├─ Model: U-Net with ResNet50 encoder
├─ Batch Size: 16
├─ Learning Rate: 0.001
├─ Epochs: 50 (with early stopping)
├─ Early Stopping Patience: 10 epochs
├─ Image Size: 512×512
└─ Device: GPU (CUDA) if available, else CPU

Optimizer: Adam
Loss Function: CrossEntropyLoss
Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)
```

---

## 📊 WHAT HAPPENS DURING TRAINING

### 1. Data Loading Phase
```
Loading datasets...
├─ Train Dataset: 1,242 samples ✓
├─ Val Dataset: 192 samples ✓
├─ Batch Size: 16
├─ Train Batches: 78 per epoch
└─ Val Batches: 12 per epoch
```

### 2. Model Building Phase
```
Building U-Net model...
├─ Encoder: ResNet50 (pretrained)
├─ Decoder: 4 upsampling blocks
├─ Segmentation Head: 8-class output
├─ Total Parameters: ~23.5M
└─ Trainable Parameters: ~23.5M
```

### 3. Training Loop (Per Epoch)
```
Epoch 1/50
├─ Training: 78 batches processed
│  └─ Loss: 2.3456 → 0.4321 (decreasing)
├─ Validation: 12 batches processed
│  ├─ Loss: 0.3456
│  └─ IoU: 0.6234
├─ Learning Rate: Updated by scheduler
└─ Checkpoint: Saved if best validation IoU

⏱️  Expected: ~90-120 seconds per epoch
```

### 4. Early Stopping
```
If validation IoU doesn't improve for 10 consecutive epochs:
├─ Training stops early
├─ Best model is loaded from checkpoint
└─ Time saved (potential 2-3 hours → 45 minutes)
```

---

## 📈 EXPECTED RESULTS

### Training Progress (Typical)

```
Epoch 1:   Train IoU: 0.45, Val IoU: 0.52
Epoch 5:   Train IoU: 0.68, Val IoU: 0.71
Epoch 10:  Train IoU: 0.80, Val IoU: 0.82
Epoch 20:  Train IoU: 0.87, Val IoU: 0.85
Epoch 30:  Train IoU: 0.89, Val IoU: 0.87
Epoch 40:  Train IoU: 0.91, Val IoU: 0.88
Epoch 50:  Train IoU: 0.92, Val IoU: 0.88 (stable)

Final Expected:
├─ Train IoU: 85-92%
├─ Val IoU: 82-88%
└─ Test IoU: 80-86% (estimated)
```

### Output Files Created

```
outputs/
├─ models/
│  └─ checkpoints/
│     └─ wheat_best.pth          ← Best model checkpoint (95 MB)
└─ logs/
   ├─ wheat_training_history.json  ← Training metrics
   └─ wheat_training_curves.png    ← Loss/IoU plots
```

---

## 🔍 MONITORING TRAINING

### Console Output

```
Epoch 1/50
  Batch 10/78, Loss: 2.3456
  Batch 20/78, Loss: 1.8234
  Batch 30/78, Loss: 1.5123
  ...
  Train Loss: 1.8234, Train IoU: 0.5234
  Val Loss:   1.2345, Val IoU:   0.6234
  ⏱️  Elapsed: 120s, ETA: 5880s
```

### Interpreting Metrics

**Loss:**
- Decreasing = Good (model learning)
- Plateau = Converged (stop improving)
- Increasing = Overfitting (too many epochs)

**IoU (Intersection over Union):**
- 0.0 = Completely wrong
- 0.5 = Half overlap with ground truth
- 0.8+ = Excellent
- 0.9+ = Outstanding

**Early Stopping:**
- Stops if validation IoU plateaus
- Saves time (30-50% reduction)
- Prevents overfitting

---

## ✅ TROUBLESHOOTING

### Problem 1: CUDA Out of Memory

```
Error: CUDA out of memory. Tried to allocate X MB...

Solution:
  1. Reduce batch size:
     --batch_size 8 (instead of 16)
  2. Use smaller image size:
     Edit Config.image_size = 256 (instead of 512)
  3. Use CPU training:
     (Slower but always works)
```

### Problem 2: Very Slow Training

```
Training taking >2 minutes per epoch (expected: 90s)

Causes & Solutions:
  1. CPU-only mode → Use GPU
  2. Disk I/O bottleneck → Use SSD, not HDD
  3. Too many workers → Reduce num_workers to 2
  4. Data corruption → Run 09_validate_dataset.py
```

### Problem 3: Validation IoU Not Improving

```
Stuck at Val IoU = 0.5 after 10 epochs

Solutions:
  1. Increase learning rate:
     --lr 0.002 (instead of 0.001)
  2. More epochs:
     --epochs 100 (instead of 50)
  3. Check dataset:
     Run 09_validate_dataset.py
  4. Use bigger model:
     Edit UNetResNet50 architecture
```

### Problem 4: Training Crashes

```
Error: FileNotFoundError, RuntimeError, etc.

Debug:
  1. Check CSV paths exist:
     ls -la outputs/manifests/wheat_*.csv
  2. Check image paths in CSV:
     head -5 outputs/manifests/wheat_train.csv
  3. Verify image files:
     ls -la data/raw/images/train/ | head -20
  4. Check CUDA:
     nvidia-smi
```

---

## 🎯 AFTER TRAINING

### Step 1: Verify Best Model

```bash
# Check saved checkpoint
ls -lh outputs/models/checkpoints/wheat_best.pth

# Expected: ~95 MB file with recent timestamp
```

### Step 2: View Training Curves

```bash
# View the training history plot
file outputs/logs/wheat_training_curves.png

# Shows:
# ├─ Loss plot (should decrease)
# └─ IoU plot (should increase)
```

### Step 3: Check Metrics

```bash
# View training history
python -c "
import json
with open('outputs/logs/wheat_training_history.json') as f:
    history = json.load(f)
    print(f'Best Val IoU: {max(history[\"val_iou\"]):.4f}')
    print(f'Final Train IoU: {history[\"train_iou\"][-1]:.4f}')
    print(f'Final Val IoU: {history[\"val_iou\"][-1]:.4f}')
"
```

---

## 🚀 NEXT STEPS

### If Model Looks Good (Val IoU > 0.80):

**Option 1: Scale to All 35 Plants**
```bash
# Create batch training script
# Train on remaining 34 plants
# Expected time: 60-70 hours GPU
```

**Option 2: Build Inference API**
```bash
# Create FastAPI service
# Load wheat_best.pth
# Accept images, return segmentation masks
```

**Option 3: Fine-tune for Specific Disease**
```bash
# Use wheat model as starting point
# Fine-tune on one disease class
# Higher accuracy for specific disease
```

### If Model Needs Improvement (Val IoU < 0.75):

**Option 1: Train Longer**
```bash
# Increase epochs: --epochs 100
# Continue from best checkpoint
```

**Option 2: Adjust Hyperparameters**
```bash
# Lower learning rate: --lr 0.0005
# Larger batch size: --batch_size 32
# More data augmentation
```

**Option 3: Investigate Data Quality**
```bash
# Run validation script again
# Check for corrupted images
# Verify mask annotations
```

---

## 📋 COMPLETE TRAINING CHECKLIST

```
Pre-Training:
  ☑ PyTorch installed
  ☑ Dataset validated (09_validate_dataset.py passed)
  ☑ CSV manifests verified
  ☑ GPU available (nvidia-smi shows device)
  
During Training:
  ☑ Script running in terminal
  ☑ Monitor progress every 10 epochs
  ☑ Check loss/IoU decreasing
  ☑ Watch for early stopping
  
Post-Training:
  ☑ wheat_best.pth saved
  ☑ Training history JSON created
  ☑ Training curves PNG generated
  ☑ Validate metrics look good (IoU > 0.80)
  ☑ Model ready for inference
```

---

## 🎓 KEY CONCEPTS

### U-Net Architecture
- **Encoder**: Downsamples image, extracts features (ResNet50)
- **Bridge**: Bottleneck feature representation
- **Decoder**: Upsamples, reconstructs segmentation
- **Skip Connections**: Preserve spatial information
- **Output**: 8-channel prediction for 8 disease classes

### Training Strategy
- **Data Split**: 69% train, 11% validation, 20% test
- **Batch Processing**: 16 images per batch
- **Learning Rate Schedule**: Reduce by 0.5 if validation stalls
- **Early Stopping**: Stop if no improvement for 10 epochs
- **Best Checkpoint**: Save model with highest validation IoU

### Evaluation Metrics
- **IoU**: Overlap between predicted and ground truth
- **Dice**: Another segmentation metric (similar to IoU)
- **Loss**: CrossEntropy (handles multi-class segmentation)

---

## 💡 TIPS FOR SUCCESS

1. **Be Patient**: First training should complete without interruption
2. **Monitor Closely**: Check metrics in real-time
3. **Save Progress**: Best model is automatically saved
4. **Document Results**: Note final IoU for comparison
5. **Test Early**: Once done, test inference before scaling

---

## 🎉 YOU'RE READY!

Your training script is ready to run. All checks are passed:

```
✅ Dataset validated and ready
✅ CSV manifests verified
✅ Training script created
✅ WHEAT selected as best plant
✅ GPU available (estimated 1-2 hours)

🚀 Ready to train! 
```

**Execute this command to start:**

```bash
cd /home/muhammad-noman/PlantSegmentation
conda run -n plantseg python scripts/01_train_wheat_unet.py
```

**Estimated completion: 1-2 hours from now**

Good luck! 🌾🤖
