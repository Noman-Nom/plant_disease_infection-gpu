"""
Path and file utilities
"""

from pathlib import Path
from typing import List, Optional


class PathManager:
    """Manages project paths"""
    
    def __init__(self, project_root: Optional[str] = None):
        """
        Initialize path manager
        
        Args:
            project_root: Root project directory (auto-detected if None)
        """
        if project_root:
            self.root = Path(project_root)
        else:
            # Auto-detect: go up from this file to project root
            self.root = Path(__file__).parent.parent.parent
        
        # Create standard paths
        self.data = self.root / "data"
        self.data_raw = self.data / "raw"
        self.data_processed = self.data / "processed"
        self.data_cache = self.data / "cache"
        
        self.src = self.root / "src"
        self.configs = self.root / "configs"
        self.outputs = self.root / "outputs"
        self.outputs_models = self.outputs / "models"
        self.outputs_logs = self.outputs / "logs"
        self.outputs_predictions = self.outputs / "predictions"
        self.outputs_visualizations = self.outputs / "visualizations"
        
        self.notebooks = self.root / "notebooks"
        self.tests = self.root / "tests"
        self.docs = self.root / "docs"
    
    def ensure_exists(self, path: Path, create: bool = True) -> Path:
        """
        Ensure path exists
        
        Args:
            path: Path to check
            create: Create if doesn't exist
        
        Returns:
            Path object
        """
        if create and not path.exists():
            path.mkdir(parents=True, exist_ok=True)
        return path
    
    def get_data_files(self, split: str = "train", extension: str = "*.jpg") -> List[Path]:
        """
        Get data files for a split
        
        Args:
            split: Data split (train, val, test)
            extension: File extension pattern
        
        Returns:
            List of file paths
        """
        split_dir = self.data_raw / split
        if not split_dir.exists():
            return []
        return sorted(split_dir.glob(extension))
    
    def get_annotation_file(self, split: str = "train") -> Optional[Path]:
        """
        Get annotation file for a split
        
        Args:
            split: Data split (train, val, test)
        
        Returns:
            Path to annotation file or None
        """
        annotation_file = self.data_raw / f"annotation_{split}.json"
        return annotation_file if annotation_file.exists() else None
    
    def display_structure(self) -> str:
        """Display project structure"""
        structure = f"""
Project Root: {self.root}

Key Directories:
  - data/
    - raw/       {self.data_raw}
    - processed/ {self.data_processed}
    - cache/     {self.data_cache}
  - src/         {self.src}
  - configs/     {self.configs}
  - outputs/
    - models/    {self.outputs_models}
    - logs/      {self.outputs_logs}
    - predictions/ {self.outputs_predictions}
    - visualizations/ {self.outputs_visualizations}
  - notebooks/   {self.notebooks}
  - tests/       {self.tests}
  - docs/        {self.docs}
"""
        return structure
