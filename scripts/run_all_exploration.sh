#!/bin/bash

# PlantSegV3 Dataset Explorer - Master Script
# ==========================================
# This script runs all dataset exploration steps in sequence
# 
# Usage:
#   bash scripts/run_all_exploration.sh
#   or
#   chmod +x scripts/run_all_exploration.sh
#   ./scripts/run_all_exploration.sh

set -e  # Exit on error

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="$PROJECT_ROOT/scripts"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print header
print_header() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════════════════════════╗"
    echo "║                                                                                ║"
    echo "║          PlantSegV3 Dataset Exploration - Master Script                       ║"
    echo "║                                                                                ║"
    echo "╚════════════════════════════════════════════════════════════════════════════════╝"
    echo ""
}

# Print step header
print_step() {
    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}STEP $1: $2${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
}

# Print status
print_status() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Main execution
main() {
    print_header
    
    # Prefer running inside the project's conda env if available (name from environment.yml)
    PY_CMD="python"
    ENV_NAME="plantseg"

    if command -v conda &> /dev/null && [ -f "$PROJECT_ROOT/environment.yml" ]; then
        # Check if env exists
        if conda env list | awk '{print $1}' | grep -xq "$ENV_NAME"; then
            print_info "Using conda environment: $ENV_NAME via 'conda run'"
            PY_CMD="conda run -n $ENV_NAME python"
        else
            print_info "Conda available but environment '$ENV_NAME' not found. Falling back to PATH python."
        fi
    fi

    # Check if Python is available on PATH (or via conda run)
    if ! $PY_CMD -c "import sys" &> /dev/null; then
        print_error "Python not usable ($PY_CMD). Please ensure Python or the conda env '$ENV_NAME' is installed."
        exit 1
    fi

    print_status "Python found: $($PY_CMD --version 2>&1)"
    print_status "Project root: $PROJECT_ROOT"
    
    # Run each exploration script
    local total_steps=5
    local current_step=1
    
    # Step 1
    print_step $current_step "Explore Directory Structure"
    if $PY_CMD "$SCRIPTS_DIR/01_explore_structure.py"; then
        print_status "Step 1 completed successfully"
    else
        print_error "Step 1 failed"
        exit 1
    fi
    current_step=$((current_step + 1))
    
    # Step 2
    print_step $current_step "Explore COCO Annotations"
    if $PY_CMD "$SCRIPTS_DIR/02_explore_annotations.py"; then
        print_status "Step 2 completed successfully"
    else
        print_error "Step 2 failed"
        exit 1
    fi
    current_step=$((current_step + 1))
    
    # Step 3
    print_step $current_step "Explore Images & Statistics"
    if $PY_CMD "$SCRIPTS_DIR/03_explore_images.py"; then
        print_status "Step 3 completed successfully"
    else
        print_error "Step 3 failed"
        exit 1
    fi
    current_step=$((current_step + 1))
    
    # Step 4
    print_step $current_step "Explore Segmentation Masks"
    if $PY_CMD "$SCRIPTS_DIR/04_explore_masks.py"; then
        print_status "Step 4 completed successfully"
    else
        print_error "Step 4 failed"
        exit 1
    fi
    current_step=$((current_step + 1))
    
    # Step 5
    print_step $current_step "Generate Full Analysis Report"
    if $PY_CMD "$SCRIPTS_DIR/05_full_analysis.py"; then
        print_status "Step 5 completed successfully"
    else
        print_error "Step 5 failed"
        exit 1
    fi
    
    # Final summary
    echo ""
    echo "╔════════════════════════════════════════════════════════════════════════════════╗"
    echo "║                                                                                ║"
    echo -e "║ ${GREEN}✓ ALL EXPLORATION STEPS COMPLETED SUCCESSFULLY!${NC}                          ║"
    echo "║                                                                                ║"
    echo "╚════════════════════════════════════════════════════════════════════════════════╝"
    echo ""
    
    print_info "Dataset exploration is complete!"
    print_info ""
    print_info "📊 Summary:"
    print_info "   • Dataset structure verified"
    print_info "   • Annotations analyzed"
    print_info "   • Images examined"
    print_info "   • Masks inspected"
    print_info "   • Full report generated"
    echo ""
    print_info "🚀 Next Phase: Data Preparation"
    print_info ""
    print_info "Run these commands for Phase 2:"
    echo "   1. python scripts/06_prepare_data.py      # Prepare and clean data"
    echo "   2. python scripts/07_create_dataset.py    # Create PyTorch dataset"
    echo "   3. python scripts/08_create_loaders.py    # Create data loaders"
    echo ""
}

# Run main
main
