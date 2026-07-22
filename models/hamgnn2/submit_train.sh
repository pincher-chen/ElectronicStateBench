#!/bin/bash
#SBATCH --job-name=HamGNN2_train
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00

# SLURM submission script for HamGNN2 training on NSCC cluster
# Usage: sbatch submit_train.sh [config_file]

# Activate conda environment
source ~/.bashrc
conda activate hamnew

# Create logs directory if it doesn't exist
mkdir -p logs

# Get config file from argument or use default
CONFIG_FILE=${1:-config/config.yaml}

echo "========================================="
echo "SLURM Job Information"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Working directory: $(pwd)"
echo "Config file: $CONFIG_FILE"
echo "Start time: $(date)"
echo "========================================="

# Print GPU information
nvidia-smi

echo "========================================="
echo "Starting HamGNN2 Training"
echo "========================================="

# Run training
python main.py --config $CONFIG_FILE

EXIT_CODE=$?

echo "========================================="
echo "Training finished"
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"
echo "========================================="

exit $EXIT_CODE
