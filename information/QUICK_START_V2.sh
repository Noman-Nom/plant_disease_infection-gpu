#!/usr/bin/env bash
# 🌾 Wheat Disease Segmentation - V2 Quick Start Guide

echo "=========================================="
echo "🌾 WHEAT DISEASE SEGMENTATION - V2"
echo "=========================================="
echo ""
echo "Clean structure with 100% validated mapping!"
echo ""

# Step 1: Test dataset
echo "STEP 1: Test the validated dataset class"
echo "=========================================="
echo "Running: python datasets_v2/wheat_dataset.py"
echo ""
python datasets_v2/wheat_dataset.py
if [ $? -ne 0 ]; then
    echo "❌ Dataset test failed!"
    exit 1
fi
echo ""
echo "✅ Dataset test passed!"
echo ""

# Step 2: Train model
echo "STEP 2: Train the model with focal loss"
echo "=========================================="
echo "Running: python scripts_v2/train_wheat_v2.py"
echo ""
echo "This will take ~10-15 minutes on GPU"
echo "Progress: Training uses focal loss + 5x weighted sampling"
echo ""
python scripts_v2/train_wheat_v2.py
if [ $? -ne 0 ]; then
    echo "❌ Training failed!"
    exit 1
fi
echo ""
echo "✅ Training complete!"
echo ""

# Step 3: Run inference
echo "STEP 3: Run inference on test set"
echo "=========================================="
echo "Running: python scripts_v2/inference_wheat_v2.py"
echo ""
python scripts_v2/inference_wheat_v2.py
if [ $? -ne 0 ]; then
    echo "❌ Inference failed!"
    exit 1
fi
echo ""
echo "✅ Inference complete!"
echo ""

# Summary
echo "=========================================="
echo "✅ ALL STEPS COMPLETE!"
echo "=========================================="
echo ""
echo "📊 Results:"
echo "  - Model checkpoint: models_v2/checkpoints/wheat_best.pth"
echo "  - Training logs: models_v2/logs/training_history.json"
echo "  - Visualizations: models_v2/visualizations/"
echo "  - Results: models_v2/results/inference_results.json"
echo ""
echo "Check models_v2/results/inference_results.json for:"
echo "  - Per-class IoU scores"
echo "  - Mean IoU"
echo "  - Per-image metrics"
echo ""
