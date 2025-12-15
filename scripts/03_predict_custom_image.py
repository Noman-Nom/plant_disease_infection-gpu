#!/usr/bin/env python3
"""
🌾 WHEAT DISEASE SEGMENTATION - Custom Image Prediction
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Predict disease segmentation on custom images.

Usage:
    python 03_predict_custom_image.py --image <path_to_image>
    
    Example:
    python 03_predict_custom_image.py --image data/raw/images/train/wheat_0001.jpg

Author: Plant Segmentation Research
Date: December 2025
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════════════

class PredictionConfig:
    """Prediction configuration"""
    model_name = "wheat_unet_resnet50"
    num_classes = 8
    plant = "wheat"
    checkpoint_path = Path("outputs/models/checkpoints/wheat_best_weighted.pth")
    image_size = 320
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # disease mapping and colors will be built dynamically from manifests if available
    disease_mapping = {0: "Background"}
    disease_colors = {
        0: (220, 220, 220),  # Background
    }

# ════════════════════════════════════════════════════════════════════════════════════════
# U-NET MODEL
# ════════════════════════════════════════════════════════════════════════════════════════

class UNetResNet50(nn.Module):
    """U-Net with ResNet50 encoder"""
    
    def __init__(self, num_classes=8, pretrained=True):
        super(UNetResNet50, self).__init__()
        self.num_classes = num_classes
        
        resnet = models.resnet50(pretrained=pretrained)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.bridge = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        self.decoder4 = self._decoder_block(512, 256)
        self.decoder3 = self._decoder_block(256, 128)
        self.decoder2 = self._decoder_block(128, 64)
        self.decoder1 = self._decoder_block(64, 32)
        
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1)
        )
    
    def _decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        b = self.bridge(e4)
        
        d4 = self.decoder4(b)
        d3 = self.decoder3(d4)
        d2 = self.decoder2(d3)
        d1 = self.decoder1(d2)
        
        output = self.final(d1)
        output = F.interpolate(output, scale_factor=2, mode='bilinear', align_corners=False)
        
        return output

# ════════════════════════════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ════════════════════════════════════════════════════════════════════════════════════════

class ImagePredictor:
    """Predict on single image"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.model = None
        # Try to build class mapping from manifests (so prediction labels align with training)
        try:
            self._build_mappings_from_manifests()
        except Exception:
            # fallback to config defaults
            pass

        self.load_model()

    def _build_mappings_from_manifests(self):
        """Build disease mapping from actual mask pixel values (not manifest disease_id)."""
        manifest_path = Path('outputs/manifests/wheat_train.csv')
        if not manifest_path.exists():
            return

        import pandas as pd
        df = pd.read_csv(manifest_path)

        # Scan mask files to find actual pixel values (NOT using manifest disease_id)
        # The manifest disease_id is off by +1 from actual mask pixel values
        actual_pixel_values = set()
        project_root = manifest_path.parent.parent.parent
        
        for idx, row in df.iterrows():
            mask_path = project_root / row['mask_path']
            if mask_path.exists():
                try:
                    mask_np = np.array(Image.open(mask_path))
                    non_bg = np.unique(mask_np)
                    non_bg = non_bg[non_bg != 0]  # Exclude background
                    actual_pixel_values.update(non_bg.tolist())
                except Exception:
                    pass
        
        # Build mapping: 0 -> Background, 1..N -> disease names
        # Use sorted pixel values for consistent ordering
        sorted_pixel_values = sorted(actual_pixel_values)
        
        class_map = {0: 'Background'}
        for idx, pixel_val in enumerate(sorted_pixel_values, start=1):
            # Find disease name associated with this pixel value
            # by looking for the manifest entry where disease_id = pixel_val - 1
            # (because manifest is off by 1)
            names = df[df['disease_id'] == (pixel_val - 1)]['disease_name'].unique()
            name = names[0] if len(names) > 0 else f'disease_{pixel_val}'
            class_map[idx] = name

        # Assign colors (reuse some distinct colors)
        base_colors = [
            (220, 220, 220),  # background
            (255, 0, 0),
            (255, 165, 0),
            (255, 255, 0),
            (128, 0, 128),
            (255, 0, 255),
            (0, 255, 0),
            (0, 200, 255),
            (0, 128, 255),
            (255, 128, 0)
        ]

        colors = {}
        for i in range(len(class_map)):
            colors[i] = base_colors[i % len(base_colors)]

        # Update config
        self.config.disease_mapping = class_map
        self.config.disease_colors = colors
        self.config.num_classes = len(class_map)
    
    def load_model(self):
        """Load trained model"""
        print(f"📂 Loading model...")
        
        if not self.config.checkpoint_path.exists():
            raise FileNotFoundError(f"Model not found: {self.config.checkpoint_path}")
        
        self.model = UNetResNet50(num_classes=self.config.num_classes, pretrained=False)
        self.model.load_state_dict(torch.load(self.config.checkpoint_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded!")
    
    def predict_image(self, image_path):
        """Predict on image"""
        print(f"\n📸 Loading image: {image_path}")
        
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        image_resized = image.resize((self.config.image_size, self.config.image_size), Image.BILINEAR)
        image_np = np.array(image_resized, dtype=np.float32) / 255.0
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = (image_np - mean) / std
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float().unsqueeze(0)
        
        # Predict
        print(f"🔮 Making prediction...")
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            logits = self.model(image_tensor)
            predictions = logits.argmax(dim=1).squeeze(0)
            probabilities = F.softmax(logits, dim=1).squeeze(0)
        
        predictions = predictions.cpu().numpy()
        probabilities = probabilities.cpu().numpy()
        
        print(f"✅ Prediction complete!")
        
        return image, image_resized, predictions, probabilities
    
    def analyze_prediction(self, predictions, probabilities):
        """Analyze prediction results"""
        print("\n" + "=" * 80)
        print("📊 PREDICTION ANALYSIS")
        print("=" * 80)
        
        # Calculate pixel distribution
        unique, counts = np.unique(predictions, return_counts=True)
        total_pixels = predictions.size
        
        print("\n🎯 Disease Distribution (by pixel count):")
        print("-" * 80)
        
        results = []
        for cls, count in zip(unique, counts):
            disease_name = self.config.disease_mapping[cls]
            percentage = (count / total_pixels) * 100
            confidence = float(np.max(probabilities[cls]))
            
            results.append({
                'class_id': cls,
                'disease': disease_name,
                'pixels': count,
                'percentage': percentage,
                'confidence': confidence
            })
        
        # Sort by pixel count
        results.sort(key=lambda x: x['pixels'], reverse=True)
        
        for result in results:
            bar = "█" * int(result['percentage'] / 5)
            print(f"  {result['disease']:25s} | {result['percentage']:6.2f}% {bar:20s} | Confidence: {result['confidence']:.2%}")
        
        print("-" * 80)
        
        # Main disease detected
        main_disease = max(results, key=lambda x: x['percentage'])
        print(f"\n🔍 PRIMARY DETECTION: {main_disease['disease']}")
        print(f"   Coverage: {main_disease['percentage']:.2f}%")
        print(f"   Model Confidence: {main_disease['confidence']:.2%}")
        
        # Check for disease classes (1-6)
        disease_classes = [r for r in results if r['class_id'] in range(1, 7)]
        if disease_classes:
            print(f"\n🦠 DISEASE DETECTION SUMMARY:")
            for disease in disease_classes:
                print(f"   • {disease['disease']:30s}: {disease['percentage']:6.2f}% coverage")
        
        print(f"\n📝 INTERPRETATION:")
        if main_disease['disease'] == 'Plant Tissue (Segmented)':
            print(f"   ✓ Model detected plant tissue")
            print(f"   ✓ Plant tissue represents {main_disease['percentage']:.2f}% of image")
        elif main_disease['disease'] == 'Background':
            print(f"   • Mostly background detected (non-plant area)")
        else:
            print(f"   ✓ DISEASE DETECTED: {main_disease['disease']}")
            print(f"   ✓ Affected area: {main_disease['percentage']:.2f}% of plant")
        
        return results
    
    def visualize(self, image, image_resized, predictions, probabilities, results, save_path=None):
        """Visualize prediction"""
        print(f"\n📸 Creating visualization...")
        
        # Denormalize image
        image_np = np.array(image_resized, dtype=np.float32) / 255.0
        
        # Colorize predictions
        pred_colored = self._colorize_mask(predictions)
        
        # Create overlay
        overlay = (0.6 * image_np + 0.4 * (pred_colored / 255.0)).clip(0, 1)
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Wheat Disease Segmentation Prediction', fontsize=16, fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title('Original Image', fontweight='bold', fontsize=12)
        axes[0, 0].axis('off')
        
        # Segmentation mask
        axes[0, 1].imshow(pred_colored)
        axes[0, 1].set_title('Disease Segmentation Mask', fontweight='bold', fontsize=12)
        axes[0, 1].axis('off')
        
        # Overlay
        axes[1, 0].imshow(overlay)
        axes[1, 0].set_title('Segmentation Overlay', fontweight='bold', fontsize=12)
        axes[1, 0].axis('off')
        
        # Legend and results
        ax_info = axes[1, 1]
        ax_info.axis('off')
        
        # Create legend
        legend_elements = []
        for result in results:
            color = np.array(self.config.disease_colors[result['class_id']]) / 255.0
            label = f"{result['disease']}: {result['percentage']:.1f}%"
            legend_elements.append(mpatches.Patch(facecolor=color, label=label))
        
        ax_info.legend(handles=legend_elements, loc='upper left', fontsize=10, title='Disease Classes', title_fontsize=11)
        
        # Add text info
        main_disease = max(results, key=lambda x: x['percentage'])
        info_text = f"Primary: {main_disease['disease']}\n"
        info_text += f"Coverage: {main_disease['percentage']:.2f}%\n"
        info_text += f"Confidence: {main_disease['confidence']:.2%}"
        
        ax_info.text(0.5, 0.3, info_text, fontsize=12, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    family='monospace', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualization saved: {save_path}")
        
        plt.show()
    
    def _colorize_mask(self, mask):
        """Convert mask to RGB image"""
        colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cls in range(self.config.num_classes):
            color = self.config.disease_colors[cls]
            colored[mask == cls] = color
        return colored

# ════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Predict disease segmentation on custom wheat image")
    parser.add_argument("--image", type=str, required=True, help="Path to wheat image")
    parser.add_argument("--output", type=str, default=None, help="Path to save visualization")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("🌾 WHEAT DISEASE SEGMENTATION - CUSTOM IMAGE PREDICTION")
    print("=" * 80)
    
    # Initialize predictor
    config = PredictionConfig()
    predictor = ImagePredictor(config)
    
    # Load image and predict
    try:
        image, image_resized, predictions, probabilities = predictor.predict_image(args.image)
        
        # Analyze results
        results = predictor.analyze_prediction(predictions, probabilities)
        
        # Visualize
        output_path = args.output or Path("outputs/predictions") / "custom_prediction.png"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        predictor.visualize(image, image_resized, predictions, probabilities, results, output_path)
        
        print("\n" + "=" * 80)
        print("✨ Prediction complete!")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
