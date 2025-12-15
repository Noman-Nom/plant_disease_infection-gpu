#!/bin/bash
# 🌾 WHEAT U-NET TRAINING - COMMAND CARD
# Copy & paste the command below to start training

# ════════════════════════════════════════════════════════════════════════════════════
# 🚀 COMMAND TO START TRAINING (Copy & Paste This)
# ════════════════════════════════════════════════════════════════════════════════════

cd /home/muhammad-noman/PlantSegmentation && \
conda run -n plantseg python scripts/01_train_wheat_unet.py

# ════════════════════════════════════════════════════════════════════════════════════
# ⏱️  EXPECTED RESULTS
# ════════════════════════════════════════════════════════════════════════════════════

# Time:      1-2 hours (typically 60-90 minutes)
# GPU:       Auto-detected (uses GPU if available, CPU if not)
# Output:    wheat_best.pth (95 MB)
# Metrics:   85-92% IoU expected
# Epochs:    30-50 (stops early when converged)

# ════════════════════════════════════════════════════════════════════════════════════
# 📊 AFTER TRAINING COMPLETES, CHECK RESULTS:
# ════════════════════════════════════════════════════════════════════════════════════

# 1. Verify model was created:
ls -lh outputs/models/checkpoints/wheat_best.pth

# 2. Check training metrics:
python -c "
import json
with open('outputs/logs/wheat_training_history.json') as f:
    h = json.load(f)
    print(f'Epochs Completed: {len(h[\"epoch\"])}')
    print(f'Best Val IoU: {max(h[\"val_iou\"]):.4f}')
    print(f'Final Val IoU: {h[\"val_iou\"][-1]:.4f}')
"

# 3. View training curves:
# Open: outputs/logs/wheat_training_curves.png

# ════════════════════════════════════════════════════════════════════════════════════
# ✅ IF THERE ARE PROBLEMS
# ════════════════════════════════════════════════════════════════════════════════════

# CUDA out of memory:
# Edit line 64 in scripts/01_train_wheat_unet.py:
#   batch_size = 8  (instead of 16)

# GPU not detected:
# Check with: nvidia-smi
# Script will auto-use CPU if no GPU found

# File not found error:
# Run: conda run -n plantseg python scripts/09_validate_dataset.py

# Very slow training (>3 min per epoch):
# Check GPU usage: nvidia-smi -l 1
# Or check disk space: df -h

# ════════════════════════════════════════════════════════════════════════════════════
# 📚 DOCUMENTATION
# ════════════════════════════════════════════════════════════════════════════════════

# Quick Reference (1 page):
# cat QUICK_START_WHEAT_TRAINING.md

# Setup & Troubleshooting:
# cat TRAIN_NOW.md

# Complete Guide:
# cat WHEAT_TRAINING_GUIDE.md

# Dataset Info:
# cat DATASET_READY_FOR_TRAINING.md

# This Summary:
# cat WHEAT_MODEL_READY.md

# ════════════════════════════════════════════════════════════════════════════════════
# 🎯 SUCCESS CRITERIA
# ════════════════════════════════════════════════════════════════════════════════════

# ✅ Minimum (Training works):
#    - wheat_best.pth created
#    - Final Val IoU ≥ 0.75
#    - No crashes

# ✅ Good (Ready to use):
#    - Final Val IoU ≥ 0.80
#    - Early stopping triggered
#    - Smooth learning curves

# 🌟 Excellent (Production-ready):
#    - Final Val IoU ≥ 0.85
#    - Val IoU plateaued (no overfitting)
#    - Training time < 90 minutes

# ════════════════════════════════════════════════════════════════════════════════════
# 🌾 YOU'RE READY! RUN THE COMMAND ABOVE TO START TRAINING
# ════════════════════════════════════════════════════════════════════════════════════

# After training completes, your wheat disease segmentation model will be ready!
# Next steps: Create inference script to test on new wheat images
