#!/usr/bin/env python3
"""
Setup verification script
Checks if all dependencies are installed and environment is properly configured
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils import get_logger, PathManager

logger = get_logger(__name__)


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    logger.info(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        logger.error("Python 3.10+ required")
        return False
    return True


def check_directories():
    """Check project directories"""
    paths = PathManager()
    required_dirs = [
        paths.data,
        paths.data_raw,
        paths.data_processed,
        paths.configs,
        paths.outputs,
    ]
    
    missing = []
    for d in required_dirs:
        if not d.exists():
            missing.append(str(d))
    
    if missing:
        logger.warning(f"Missing directories: {missing}")
        for d in missing:
            Path(d).mkdir(parents=True, exist_ok=True)
        logger.info("Created missing directories")
    
    logger.info(f"Project structure at: {paths.root}")
    return True


def check_dependencies():
    """Check if main dependencies are installed"""
    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'cv2': 'OpenCV',
        'PIL': 'Pillow',
        'yaml': 'PyYAML',
        'sklearn': 'scikit-learn',
    }
    
    missing = []
    versions = {}
    
    for module, name in dependencies.items():
        try:
            mod = __import__(module)
            version = getattr(mod, '__version__', 'unknown')
            versions[name] = version
            logger.info(f"✓ {name}: {version}")
        except ImportError:
            missing.append(name)
            logger.warning(f"✗ {name}: NOT INSTALLED")
    
    if missing:
        logger.error(f"Missing dependencies: {', '.join(missing)}")
        logger.info("Install with: pip install -r requirements.txt")
        return False
    
    return True


def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            logger.info(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"  CUDA Version: {torch.version.cuda}")
            logger.info(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            logger.warning("CUDA not available - will use CPU (slower)")
            return True
    except Exception as e:
        logger.warning(f"Could not check CUDA: {e}")
        return True


def main():
    """Run all checks"""
    logger.info("=" * 60)
    logger.info("PlantSegmentation Setup Verification")
    logger.info("=" * 60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Project Directories", check_directories),
        ("Dependencies", check_dependencies),
        ("CUDA/GPU", check_cuda),
    ]
    
    results = []
    for name, check_func in checks:
        logger.info(f"\n[{name}]")
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"Error during {name} check: {e}")
            results.append((name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("VERIFICATION SUMMARY")
    logger.info("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {name}")
        if not result:
            all_passed = False
    
    logger.info("=" * 60)
    
    if all_passed:
        logger.info("\n✓ Setup verification PASSED!")
        logger.info("Ready to begin data processing and model training.")
        return 0
    else:
        logger.error("\n✗ Setup verification FAILED!")
        logger.error("Please fix the issues above before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
