#!/bin/bash

# Training script for HamGNN2
# Usage: bash train.sh [config_file]

# Activate conda environment
source ~/.bashrc
conda activate hamnew

# Default config file
CONFIG_FILE=${1:-config/config.yaml}

echo "========================================="
echo "Starting HamGNN2 Training"
echo "========================================="
echo "Config file: $CONFIG_FILE"
echo "Working directory: $(pwd)"
echo "Time: $(date)"
echo "========================================="

# Run training
python main.py --config $CONFIG_FILE

echo "========================================="
echo "Training completed at: $(date)"
echo "========================================="
