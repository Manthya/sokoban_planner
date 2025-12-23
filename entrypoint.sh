#!/bin/bash

# GPU Detection Script for Sokoplan API
# Detects CUDA availability and configures accordingly

echo "=========================================="
echo "Sokoplan API - Detecting GPU..."
echo "=========================================="

# Check for CUDA/GPU
if command -v nvidia-smi &> /dev/null; then
    if nvidia-smi &> /dev/null; then
        echo "✓ GPU DETECTED - Using GPU acceleration"
        export CUDA_VISIBLE_DEVICES=0
        export CUDA_LAUNCH_BLOCKING=1
        GPU_AVAILABLE=true
    else
        echo "⚠ nvidia-smi found but GPU not detected - Using CPU"
        GPU_AVAILABLE=false
    fi
else
    echo "⚠ CUDA not available - Using CPU"
    GPU_AVAILABLE=false
fi

echo "=========================================="
echo ""

# Start the application
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
