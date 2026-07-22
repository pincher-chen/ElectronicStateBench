#!/usr/bin/env python3
"""
检查 HamGNN2 训练环境和数据配置
Check HamGNN2 training environment and data configuration
"""

import os
import yaml
import sys

def check_file_exists(filepath, description):
    """Check if a file exists"""
    if os.path.exists(filepath):
        print(f"✓ {description}: {filepath}")
        return True
    else:
        print(f"✗ {description} NOT FOUND: {filepath}")
        return False

def check_directory(dirpath, description):
    """Check if a directory exists"""
    if os.path.isdir(dirpath):
        print(f"✓ {description}: {dirpath}")
        return True
    else:
        print(f"✗ {description} NOT FOUND: {dirpath}")
        return False

def main():
    print("=" * 60)
    print("HamGNN2 Training Environment Check")
    print("=" * 60)
    
    all_ok = True
    
    # Check config file
    print("\n1. Configuration File:")
    config_path = "config/config.yaml"
    if check_file_exists(config_path, "Config file"):
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"  - Batch size: {config['dataset_params']['batch_size']}")
            print(f"  - Max epochs: {config['optim_params']['max_epochs']}")
            print(f"  - Learning rate: {config['optim_params']['lr']}")
            print(f"  - Graph data path: {config['dataset_params']['graph_data_path']}")
        except Exception as e:
            print(f"  ✗ Error reading config: {e}")
            all_ok = False
    else:
        all_ok = False
    
    # Check dataset directory
    print("\n2. Dataset Directory:")
    dataset_dir = "dataset"
    if check_directory(dataset_dir, "Dataset directory"):
        # Check split files
        train_file = os.path.join(dataset_dir, "train.txt")
        val_file = os.path.join(dataset_dir, "val.txt")
        test_file = os.path.join(dataset_dir, "test.txt")
        
        train_ok = check_file_exists(train_file, "Train split file")
        val_ok = check_file_exists(val_file, "Validation split file")
        test_ok = check_file_exists(test_file, "Test split file")
        
        if train_ok and val_ok and test_ok:
            # Count samples
            with open(train_file, 'r') as f:
                train_count = len([line for line in f if line.strip()])
            with open(val_file, 'r') as f:
                val_count = len([line for line in f if line.strip()])
            with open(test_file, 'r') as f:
                test_count = len([line for line in f if line.strip()])
            
            print(f"  - Training samples: {train_count}")
            print(f"  - Validation samples: {val_count}")
            print(f"  - Test samples: {test_count}")
            print(f"  - Total samples: {train_count + val_count + test_count}")
            
            # Check if some .pt files exist
            pt_files = [f for f in os.listdir(dataset_dir) if f.endswith('.pt')]
            if len(pt_files) > 0:
                print(f"  ✓ Found {len(pt_files)} .pt files in dataset directory")
                
                # Check if first few files from train.txt exist
                with open(train_file, 'r') as f:
                    first_files = [line.strip() for line in f.readlines()[:3] if line.strip()]
                
                missing_files = []
                for filename in first_files:
                    filepath = os.path.join(dataset_dir, filename)
                    if not os.path.exists(filepath):
                        missing_files.append(filename)
                
                if missing_files:
                    print(f"  ✗ Warning: Some files from train.txt are missing:")
                    for f in missing_files:
                        print(f"    - {f}")
                    all_ok = False
                else:
                    print(f"  ✓ Verified sample files exist")
            else:
                print(f"  ✗ No .pt files found in dataset directory!")
                all_ok = False
        else:
            all_ok = False
    else:
        all_ok = False
    
    # Check main script
    print("\n3. Main Scripts:")
    check_file_exists("main.py", "Main training script")
    check_file_exists("train.sh", "Training shell script")
    check_file_exists("submit_train.sh", "SLURM submission script")
    
    # Check required modules
    print("\n4. Required Python Modules:")
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not found")
        all_ok = False
    
    try:
        import pytorch_lightning
        print(f"✓ PyTorch Lightning: {pytorch_lightning.__version__}")
    except ImportError:
        print("✗ PyTorch Lightning not found")
        all_ok = False
    
    try:
        import numpy
        print(f"✓ NumPy: {numpy.__version__}")
    except ImportError:
        print("✗ NumPy not found")
        all_ok = False
    
    # Summary
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ All checks passed! Ready to train.")
        print("\nTo start training:")
        print("  Interactive: bash train.sh")
        print("  SLURM batch: sbatch submit_train.sh")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        sys.exit(1)
    print("=" * 60)

if __name__ == "__main__":
    main()
