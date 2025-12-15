"""
Configuration management utilities
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class DataConfig:
    """Data configuration"""
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    cache_dir: str = "data/cache"
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    num_workers: int = 4
    batch_size: int = 8
    image_size: tuple = (512, 512)


@dataclass
class ModelConfig:
    """Model configuration"""
    backbone: str = "efficientnet-b0"
    num_classes: int = 114
    num_plants: int = 35
    encoder_weights: str = "imagenet"
    encoder_depth: int = 5
    decoder_channels: list = None
    
    def __post_init__(self):
        if self.decoder_channels is None:
            self.decoder_channels = [256, 128, 64, 32, 16]


@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    device: str = "cuda"
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 1
    log_interval: int = 100


class ConfigManager:
    """Manages project configuration"""
    
    def __init__(self, config_path: str = None):
        self.config_path = Path(config_path) if config_path else None
        self.config = {}
    
    def load_yaml(self, path: str) -> Dict[str, Any]:
        """Load YAML configuration"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def load_json(self, path: str) -> Dict[str, Any]:
        """Load JSON configuration"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, 'r') as f:
            config = json.load(f)
        return config
    
    def save_yaml(self, config: Dict[str, Any], path: str) -> None:
        """Save configuration as YAML"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    def save_json(self, config: Dict[str, Any], path: str) -> None:
        """Save configuration as JSON"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def get_data_config(self) -> DataConfig:
        """Get data configuration"""
        return DataConfig()
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration"""
        return ModelConfig()
    
    def get_training_config(self) -> TrainingConfig:
        """Get training configuration"""
        return TrainingConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert all configs to dictionary"""
        return {
            'data': asdict(self.get_data_config()),
            'model': asdict(self.get_model_config()),
            'training': asdict(self.get_training_config()),
        }
