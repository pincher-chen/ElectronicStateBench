#!/usr/bin/env python3
"""
测试导入是否正常 / Test if imports work correctly
"""

import sys

print("=" * 60)
print("Testing HamGNN2 imports...")
print("=" * 60)

try:
    print("\n1. Testing basic imports...")
    import torch
    print(f"  ✓ PyTorch {torch.__version__}")
    
    import pytorch_lightning as pl
    print(f"  ✓ PyTorch Lightning {pl.__version__}")
    
    import numpy as np
    print(f"  ✓ NumPy {np.__version__}")
    
    print("\n2. Testing HamGNN2 modules...")
    from data.graph_data import graph_data_module
    print("  ✓ data.graph_data")
    
    from config.config_parsing import load_config
    print("  ✓ config.config_parsing")
    
    from models.Model import Model
    print("  ✓ models.Model")
    
    from version import get_version, get_full_version_info, soft_logo
    print("  ✓ version")
    
    from models.hamgnn_conv import HamGNNConvE3
    print("  ✓ models.hamgnn_conv")
    
    from models.hamgnn_output import HamGNNPlusPlusOut
    print("  ✓ models.hamgnn_output")
    
    from utils.hparam import get_hparam_dict
    print("  ✓ utils.hparam")
    
    print("\n" + "=" * 60)
    print("✓ All imports successful!")
    print("=" * 60)
    print("\nYou can now run training with:")
    print("  python main.py --config config/config.yaml")
    print("=" * 60)
    
    sys.exit(0)
    
except ImportError as e:
    print(f"\n✗ Import error: {e}")
    print("\nPlease make sure:")
    print("  1. You are in the HamGNN2 directory")
    print("  2. The conda environment 'hamnew' is activated")
    print("=" * 60)
    sys.exit(1)
    
except Exception as e:
    print(f"\n✗ Unexpected error: {e}")
    sys.exit(1)
