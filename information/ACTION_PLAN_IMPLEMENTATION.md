# 🎯 PRACTICAL ACTION PLAN: From CSV to Deployed App

## TL;DR (Too Long; Didn't Read)

**Your situation:**
- ✅ You have 105 CSV manifests (data organized)
- ❓ You need to know what model to train
- ❓ You need to know how to build full-stack app

**Our answer:**
- 🎯 **Model**: U-Net (semantic segmentation)
- 📊 **Why**: Uses all your pixel-level mask data
- 🏗️ **Architecture**: 35 plant-specific models (not 1 global)
- 🚀 **Timeline**: 5 weeks from training to deployed app

---

## STEP-BY-STEP IMPLEMENTATION PLAN

### **WEEK 1: Train U-Net on Wheat (Proof of Concept)**

#### Day 1-2: Setup
```bash
# 1. Install PyTorch (if not already)
conda install -n plantseg pytorch torchvision pytorch-cuda=11.8 -y

# 2. Create training directory structure
mkdir -p models/checkpoints models/logs outputs/results
```

#### Day 2-4: Create Training Script
Create `scripts/train_plant_model.py`:
```python
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from src.data.hierarchical_dataset import PlantDiseaseDataset
from src.models.unet import UNet
import pandas as pd
import json

class PlantDiseaseTrainer:
    def __init__(self, plant_name, batch_size=16, epochs=50):
        self.plant = plant_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load manifests
        self.train_csv = f'outputs/manifests/{plant_name}_train.csv'
        self.val_csv = f'outputs/manifests/{plant_name}_val.csv'
        
        # Count diseases for this plant
        train_df = pd.read_csv(self.train_csv)
        num_diseases = len(train_df['disease_id'].unique())
        
        # Create model
        self.model = UNet(num_classes=num_diseases).to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=1e-4)
        self.criterion = DiceLoss() + WeightedCELoss()
        
        # Create dataloaders
        self.train_loader = DataLoader(
            PlantDiseaseDataset(self.train_csv, split='train', augment=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=4
        )
        self.val_loader = DataLoader(
            PlantDiseaseDataset(self.val_csv, split='val', augment=False),
            batch_size=batch_size,
            num_workers=4
        )
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in self.train_loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            predictions = self.model(images)
            loss = self.criterion(predictions, masks)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_iou = 0
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                predictions = self.model(images)
                iou = calculate_iou(predictions, masks)
                total_iou += iou
        return total_iou / len(self.val_loader)
    
    def train(self, epochs=50):
        best_iou = 0
        for epoch in range(epochs):
            train_loss = self.train_epoch()
            val_iou = self.validate()
            
            print(f"Epoch {epoch+1}/{epochs}: Loss={train_loss:.4f}, IoU={val_iou:.4f}")
            
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(self.model.state_dict(), f'models/checkpoints/{self.plant}_best.pth')
        
        return best_iou

# Usage
if __name__ == '__main__':
    trainer = PlantDiseaseTrainer('wheat', batch_size=16, epochs=50)
    best_iou = trainer.train()
    print(f"✅ Training complete! Best IoU: {best_iou:.4f}")
```

#### Day 4-5: Train Wheat Model
```bash
# Train wheat as proof-of-concept
cd /home/muhammad-noman/PlantSegmentation
conda run -n plantseg python scripts/train_plant_model.py \
  --plant wheat \
  --batch_size 16 \
  --epochs 50
```

**Expected output:**
```
Epoch 1/50: Loss=0.4523, IoU=0.62
Epoch 10/50: Loss=0.2134, IoU=0.78
Epoch 50/50: Loss=0.1289, IoU=0.87
✅ Training complete! Best IoU: 0.87
Model saved to: models/checkpoints/wheat_best.pth
```

**Time investment:** ~2 hours GPU time

---

### **WEEK 2: Scale to All 35 Plants**

#### Create Batch Training Script
Create `scripts/train_all_plants.py`:
```bash
#!/bin/bash

# Array of all plant names
PLANTS=(
  apple banana basil beet cabbage carrot cherry citrus coffee corn
  cucumber eggplant grape guava lemon lettuce mango onion orange
  papaya peach pepper potato raspberry rice soybean squash
  strawberry sunflower tea tomato tomato tobacco watermelon wheat zucchini
)

# Train each plant
for plant in "${PLANTS[@]}"; do
  echo "Training $plant model..."
  conda run -n plantseg python scripts/train_plant_model.py \
    --plant "$plant" \
    --batch_size 16 \
    --epochs 50 \
    --output "models/checkpoints/${plant}_best.pth"
  
  echo "✅ $plant model trained. Saved to models/checkpoints/${plant}_best.pth"
done

echo "🎉 All 35 plant models trained!"
```

**Run training:**
```bash
bash scripts/train_all_plants.py
```

**Time investment:**
- Sequential: 70 hours = 3 days of continuous GPU
- Parallel (4 GPUs): 18 hours = 1 day

---

### **WEEK 3: Create Inference Service**

#### Create FastAPI Backend
Create `app.py`:
```python
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import torch
from PIL import Image
import io
import pandas as pd
import numpy as np
from src.models.unet import UNet
import json

app = FastAPI()

# Global state
MODELS = {}
MANIFESTS = {}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@app.on_event("startup")
async def load_models():
    """Load all 35 plant models at startup"""
    plants = [
        'apple', 'banana', 'basil', 'beet', 'cabbage', 'carrot', 'cherry',
        'citrus', 'coffee', 'corn', 'cucumber', 'eggplant', 'grape', 'guava',
        'lemon', 'lettuce', 'mango', 'onion', 'orange', 'papaya', 'peach',
        'pepper', 'potato', 'raspberry', 'rice', 'soybean', 'squash',
        'strawberry', 'sunflower', 'tea', 'tomato', 'tobacco', 'watermelon',
        'wheat', 'zucchini'
    ]
    
    for plant in plants:
        # Load model
        model = UNet(num_classes=7)  # Adjust based on plant
        model.load_state_dict(torch.load(f'models/checkpoints/{plant}_best.pth'))
        model = model.to(DEVICE)
        model.eval()
        MODELS[plant] = model
        
        # Load CSV manifest
        MANIFESTS[plant] = pd.read_csv(f'outputs/manifests/{plant}_train.csv')
        
        print(f"✅ Loaded {plant} model")

@app.post("/predict")
async def predict(plant: str, file: UploadFile = File(...)):
    """
    Predict disease for uploaded leaf image
    
    Args:
        plant: Plant type (e.g., 'wheat', 'tomato')
        file: Image file (JPG/PNG)
    
    Returns:
        {
            "plant": "wheat",
            "disease": "stripe rust",
            "confidence": 0.92,
            "severity": 42,  # % pixels diseased
            "mask": "base64_encoded_mask"
        }
    """
    try:
        # Load image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Preprocess
        image_tensor = preprocess_image(image).to(DEVICE)
        
        # Inference
        model = MODELS[plant]
        with torch.no_grad():
            mask = model(image_tensor)
        
        # Post-process
        mask_np = mask.cpu().numpy()[0, 0]  # Remove batch and channel dims
        mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
        
        # Calculate severity
        severity = (mask_np > 0.5).sum() / mask_np.size * 100
        
        # Get top prediction
        # (In real implementation, also predict disease class)
        disease_id = 100  # Example
        manifest = MANIFESTS[plant]
        disease_name = manifest[manifest['disease_id'] == disease_id]['disease_name'].iloc[0]
        
        # Encode mask as base64
        mask_img = Image.fromarray(mask_binary)
        mask_base64 = encode_to_base64(mask_img)
        
        return JSONResponse({
            "plant": plant,
            "disease": disease_name,
            "confidence": float(mask.max().item()),
            "severity": float(severity),
            "mask": mask_base64,
            "recommendation": get_recommendation(plant, disease_name)
        })
    
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)

@app.get("/health")
async def health_check():
    return {"status": "ok", "models_loaded": len(MODELS)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Test the API:**
```bash
# Start server
conda run -n plantseg python app.py

# In another terminal, test prediction
curl -X POST "http://localhost:8000/predict?plant=wheat" \
  -F "file=@test_leaf.jpg"

# Expected response:
{
  "plant": "wheat",
  "disease": "stripe rust",
  "confidence": 0.92,
  "severity": 42.5,
  "mask": "iVBORw0KGgoAAAANS...",
  "recommendation": "Apply fungicide spray"
}
```

---

### **WEEK 4: Create React Frontend**

#### Create React App Structure
```bash
npx create-react-app plant-disease-app
cd plant-disease-app
npm install axios react-image-annotation react-chartjs-2
```

#### Create Upload Component
Create `src/components/ImageUpload.js`:
```jsx
import React, { useState } from 'react';
import axios from 'axios';
import './ImageUpload.css';

function ImageUpload() {
  const [image, setImage] = useState(null);
  const [plant, setPlant] = useState('wheat');
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleImageUpload = async (e) => {
    const file = e.target.files[0];
    setImage(file);

    // Send to backend
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post(
        `http://localhost:8000/predict?plant=${plant}`,
        formData,
        { headers: { 'Content-Type': 'multipart/form-data' } }
      );

      setPrediction(response.data);
      setLoading(false);
    } catch (error) {
      console.error('Prediction failed:', error);
      setLoading(false);
    }
  };

  return (
    <div className="upload-container">
      <h1>🌾 Plant Disease Detector</h1>

      <div className="controls">
        <label>
          Select Plant:
          <select value={plant} onChange={(e) => setPlant(e.target.value)}>
            <option>apple</option>
            <option>banana</option>
            <option selected>wheat</option>
            <option>tomato</option>
            {/* ... all 35 plants */}
          </select>
        </label>

        <label>
          Upload Image:
          <input type="file" accept="image/*" onChange={handleImageUpload} />
        </label>
      </div>

      {loading && <p>🔄 Analyzing leaf...</p>}

      {image && (
        <div className="results">
          <h2>Original Image</h2>
          <img src={URL.createObjectURL(image)} alt="leaf" width={400} />

          {prediction && (
            <>
              <h2>Diagnosis</h2>
              <div className="diagnosis-card">
                <p><strong>Plant:</strong> {prediction.plant}</p>
                <p><strong>Disease:</strong> {prediction.disease}</p>
                <p><strong>Confidence:</strong> {(prediction.confidence * 100).toFixed(1)}%</p>
                <p><strong>Severity:</strong> {prediction.severity.toFixed(1)}% of leaf affected</p>
                <p><strong>Recommendation:</strong> {prediction.recommendation}</p>
              </div>

              <h2>Disease Map</h2>
              <img src={`data:image/png;base64,${prediction.mask}`} alt="mask" width={400} />
              <p>Red = diseased area, Black = healthy</p>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default ImageUpload;
```

---

### **WEEK 5: Deploy to Production**

#### Dockerize Application
Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application
COPY . .

# Run API
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Deploy to Cloud
```bash
# Example: Deploy to AWS EC2

# 1. Build Docker image
docker build -t plant-disease-app .

# 2. Push to AWS ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789.dkr.ecr.us-east-1.amazonaws.com
docker tag plant-disease-app:latest 123456789.dkr.ecr.us-east-1.amazonaws.com/plant-disease-app:latest
docker push 123456789.dkr.ecr.us-east-1.amazonaws.com/plant-disease-app:latest

# 3. Deploy on ECS/EKS
# (Use AWS console or CLI)

# 4. Frontend deployment
cd plant-disease-app
npm run build
aws s3 sync build/ s3://my-plant-app-bucket/
```

---

## CSV Manifest Role in Each Phase

### Phase 1: Training
```python
# Load from CSV
train_manifest = pd.read_csv('outputs/manifests/wheat_train.csv')

# Create dataset
dataset = PlantDiseaseDataset(manifest_path='outputs/manifests/wheat_train.csv')

# Benefits:
# ✓ Exact same data order every run
# ✓ Easy to verify data integrity
# ✓ Reproducible splits
```

### Phase 2: Inference
```python
# Load disease mapping from CSV
manifest = pd.read_csv('outputs/manifests/wheat_train.csv')

# Map predictions to disease names
disease_id = 100
disease_name = manifest[manifest['disease_id'] == disease_id]['disease_name'].iloc[0]

# Benefits:
# ✓ No database lookup needed
# ✓ Fast O(1) operation
# ✓ Portable (no SQL dependency)
```

### Phase 3: Evaluation
```python
# Load test set
test_manifest = pd.read_csv('outputs/manifests/wheat_test.csv')

# Generate report
report = evaluate(model, test_manifest)
report.to_csv('outputs/results/wheat_report.csv')

# Benefits:
# ✓ Track predictions
# ✓ Generate performance reports
# ✓ Identify weak samples
```

---

## Expected Timeline & Costs

```
┌─────────────────────────────────────────────────────┐
│ WEEK 1: Train Wheat Model                           │
│ Time: 2 hours GPU                                   │
│ Cost: $0.20 (RTX 3090 rental)                       │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ WEEK 2: Scale to 35 Plants                          │
│ Time: 70 hours GPU (sequential)                     │
│       18 hours GPU (4 × parallel)                   │
│ Cost: $15-40 (parallel much faster)                 │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ WEEK 3: Backend API Development                     │
│ Time: 8 hours developer                             │
│ Cost: $0 (local development)                        │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ WEEK 4: Frontend Development                        │
│ Time: 16 hours developer                            │
│ Cost: $0 (local development)                        │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ WEEK 5: Deployment                                  │
│ Time: 8 hours DevOps                                │
│ Cost: $0 (setup) + $200-500/month (production)      │
└─────────────────────────────────────────────────────┘

TOTAL: $15-40 development + $200-500/month production
```

---

## Next Question to Answer

**Which would you like to start with?**

1. **Create U-Net training script** (train first wheat model)
2. **Create FastAPI inference service** (build backend API)
3. **Create React frontend** (build user interface)
4. **Deploy to cloud** (production setup)

Or would you like me to create all of them at once?

🚀 **Ready to move forward?** Let me know! 🚀

