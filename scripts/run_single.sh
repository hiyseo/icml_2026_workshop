#!/bin/bash
# Run a single experiment with custom parameters

# Default values
EXPERIMENT=${1:-baseline}
GPU_ID=${2:-0}

echo "Running experiment: $EXPERIMENT on GPU $GPU_ID"
echo "=============================================="

# Set GPU device
export CUDA_VISIBLE_DEVICES=$GPU_ID

# Run training
python train.py experiment=$EXPERIMENT

echo "=============================================="
echo "Experiment completed: $EXPERIMENT"
