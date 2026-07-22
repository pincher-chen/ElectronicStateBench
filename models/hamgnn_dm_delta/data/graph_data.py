"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-07 20:44:01 
 * @Last Modified by: Yang Zhong
 * @Last Modified time: 2021-10-29 16:24:33
 */
"""
import pytorch_lightning as pl
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import Union, Callable, Optional, List
import numpy as np
from torch.utils.data import random_split, Subset, Dataset
import os
import lmdb
import pickle
import torch
import math
from tqdm import tqdm
    
class LMDBGraphDataset(Dataset):
    """
    LMDB graph data loader based on regular Dataset implementation
    """
    def __init__(self, lmdb_path: str, indices: List[int] = None, 
                 transform: Callable = None, preload: int = 0):
        super(LMDBGraphDataset, self).__init__()
        self.lmdb_path = lmdb_path
        self.transform = transform
        self.preload = preload
        self.preloaded_data = {}
        
        # Open LMDB environment to read metadata
        env = lmdb.open(lmdb_path, readonly=True, lock=False)
        with env.begin() as txn:
            self.total_length = int(txn.get('num_graphs'.encode()).decode())
        
        # Set indices
        self.indices = indices if indices is not None else list(range(self.total_length))
        
        # Optionally preload some data to improve performance
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]
            
            with env.begin() as txn:
                for idx in tqdm(indices_to_preload, desc="Preloading data"):
                    data_bytes = txn.get(f'graph_{idx}'.encode())
                    if data_bytes is not None:
                        self.preloaded_data[idx] = pickle.loads(data_bytes)
        
        env.close()
        
        # Maintain an environment connection to avoid repeated opening/closing
        self.env = None
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]
        
        # Get the actual index
        real_idx = self.indices[idx]
        
        # Check if already preloaded
        if real_idx in self.preloaded_data:
            data = self.preloaded_data[real_idx]
        else:
            # Lazy load LMDB environment
            if self.env is None:
                self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, 
                                     readahead=False, meminit=False)
            
            # Load from LMDB
            with self.env.begin() as txn:
                data_bytes = txn.get(f'graph_{real_idx}'.encode())
                if data_bytes is None:
                    raise IndexError(f"Index {real_idx} out of bounds for LMDB dataset")
                data = pickle.loads(data_bytes)
        
        # Apply transformation
        if self.transform is not None:
            data = self.transform(data)
            
        return data
    
    def __del__(self):
        # Ensure environment is closed
        if self.env is not None:
            self.env.close()

class NPZGraphDataset(Dataset):
    """
    NPZ graph data loader based on regular Dataset implementation
    """
    def __init__(self, npz_path: str, indices: List[int] = None, 
                 transform: Callable = None, preload: int = 0):
        super(NPZGraphDataset, self).__init__()
        self.npz_path = npz_path
        self.transform = transform
        self.preload = preload
        self.preloaded_data = {}
        
        # Load NPZ file to get metadata
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                # Handle NPZ files of different architecture
                if 'graph' in data:
                    # Architecture: {'graph': dict_of_graphs}
                    graph_data = data['graph'].item()
                    if isinstance(graph_data, dict):
                        self.data_list = list(graph_data.values())
                    else:
                        self.data_list = graph_data
                    self.total_length = len(self.data_list)
                else:
                    # Try to directly use keys as the list of graph data
                    keys = list(data.keys())
                    self.data_list = [data[key] for key in keys]
                    self.total_length = len(self.data_list)

                print(f"Loaded {self.total_length} graphs from NPZ file")
        except Exception as e:
            raise RuntimeError(f"Failed to load NPZ file: {e}")
        
        # Set indices
        self.indices = indices if indices is not None else list(range(self.total_length))
        
        # Optional preloaded data to improve performance
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]
            
            for idx in tqdm(indices_to_preload, desc="Preloading data"):
                real_idx = self.indices[idx]
                self.preloaded_data[real_idx] = self._process_graph(self.data_list[real_idx])
    
    def _process_graph(self, data):
        """Process the graph data to ensure consistent format"""
        # If the data is already a torch_geometric.data.Data object, return it directly
        if isinstance(data, Data):
            return data
        
        # If the data is a dictionary, attempt to convert it to a Data object
        if isinstance(data, dict) and 'edge_index' in data:
            # Convert a NumPy array to a PyTorch tensor
            processed_data = {}
            for key, value in data.items():
                if isinstance(value, np.ndarray):
                    processed_data[key] = torch.from_numpy(value)
                else:
                    processed_data[key] = value
            
            # Create a Data object
            return Data(**processed_data)
            
        # Return as is when conversion is not possible
        return data
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]
        
        # Obtain the actual index
        real_idx = self.indices[idx]
        
        # Check if it has been preloaded
        if real_idx in self.preloaded_data:
            data = self.preloaded_data[real_idx]
        else:
            # Obtain and process from the data list
            data = self._process_graph(self.data_list[real_idx])
        
        # Application of transformation
        if self.transform is not None:
            data = self.transform(data)
            
        return data

class PTGraphDataset(Dataset):
    """
    PyTorch .pt file graph data loader based on regular Dataset implementation
    Loads individual .pt files from a list of filenames
    """
    def __init__(self, data_dir: str, file_list: List[str], 
                 transform: Callable = None, preload: int = 0,
                 reference_sidecar_path: str = None,
                 reference_sidecar_strict: bool = True):
        super(PTGraphDataset, self).__init__()
        self.data_dir = data_dir
        self.file_list = file_list
        self.transform = transform
        self.reference_sidecar_path = reference_sidecar_path
        self.reference_sidecar_strict = reference_sidecar_strict
        self.preload = preload
        self.preloaded_data = {}
        
        # Optionally preload some data to improve performance
        if self.preload > 0:
            n_preload = min(self.preload, len(self.file_list))
            files_to_preload = self.file_list[:n_preload]
            
            for filename in tqdm(files_to_preload, desc="Preloading PT data"):
                filepath = os.path.join(self.data_dir, filename)
                if os.path.exists(filepath):
                    self.preloaded_data[filename] = torch.load(filepath)
                else:
                    print(f"Warning: File {filepath} not found")

    @staticmethod
    def _graph_is_valid(data) -> bool:
        pos = getattr(data, "pos", None)
        nbr_shift = getattr(data, "nbr_shift", None)
        if pos is None or nbr_shift is None:
            return False
        if not isinstance(pos, torch.Tensor) or not isinstance(nbr_shift, torch.Tensor):
            return False
        if pos.ndim != 2 or pos.shape[-1] != 3:
            return False
        if nbr_shift.ndim != 2 or nbr_shift.shape[-1] != 3:
            return False
        return True

    def _attach_reference_dm(self, data, filename):
        """Attach one-step DM blocks without copying the 6.7-TB graph cache.

        ``Hon0``/``Hoff0`` are the first-step density matrix D1.  The output
        head adds them to its learned residual, so the supervised full-DM loss
        is exactly a D* - D1 residual objective.
        """
        if not self.reference_sidecar_path:
            return data
        sidecar_path = os.path.join(self.reference_sidecar_path, filename)
        if not os.path.exists(sidecar_path):
            if self.reference_sidecar_strict:
                raise FileNotFoundError(f"Missing DM-delta sidecar: {sidecar_path}")
            return None
        sidecar = torch.load(sidecar_path, map_location="cpu")
        hon0 = sidecar.get("Hon0")
        hoff0 = sidecar.get("Hoff0")
        natoms = int(data.z.numel())
        nedges = int(data.edge_index.shape[1])
        if hon0 is None or hoff0 is None:
            raise KeyError(f"{sidecar_path}: expected Hon0 and Hoff0")
        if tuple(hon0.shape) != (natoms, 40 * 40) or tuple(hoff0.shape) != (nedges, 40 * 40):
            raise ValueError(
                f"{sidecar_path}: D1 shape mismatch Hon0={tuple(hon0.shape)} "
                f"Hoff0={tuple(hoff0.shape)} expected {(natoms, 1600)} / {(nedges, 1600)}"
            )
        data.Hon0 = hon0.to(dtype=data.hamiltonian.dtype)
        data.Hoff0 = hoff0.to(dtype=data.hamiltonian.dtype)
        return data
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]

        num_files = len(self.file_list)
        for offset in range(num_files):
            real_idx = (idx + offset) % num_files
            filename = self.file_list[real_idx]

            # Check if already preloaded
            if filename in self.preloaded_data:
                data = self.preloaded_data[filename]
            else:
                # Load from file
                filepath = os.path.join(self.data_dir, filename)
                try:
                    data = torch.load(filepath)
                except Exception as e:
                    print(f"Warning: Failed to load {filepath}: {e}")
                    continue

            if not self._graph_is_valid(data):
                pos = getattr(data, "pos", None)
                nbr_shift = getattr(data, "nbr_shift", None)
                print(
                    "Warning: skipping malformed graph "
                    f"file={filename} pos_shape={getattr(pos, 'shape', None)} "
                    f"nbr_shift_shape={getattr(nbr_shift, 'shape', None)}"
                )
                continue

            try:
                data = self._attach_reference_dm(data, filename)
            except Exception as e:
                print(f"Warning: failed to attach DM-delta sidecar to {filename}: {e}")
                continue
            if data is None:
                continue

            # Apply transformation
            if self.transform is not None:
                data = self.transform(data)

            return data

        raise RuntimeError("No valid graph samples found in dataset")

class graph_data_module(pl.LightningDataModule):
    """
    Data module for efficiently handling large-scale graph data
    """
    def __init__(self, 
                 dataset: Union[list, tuple, np.array, str] = None,
                 train_ratio: float = 0.6,
                 val_ratio: float = 0.2,
                 test_ratio: float = 0.2,
                 batch_size: int = 64,
                 val_batch_size: int = None,
                 test_batch_size: int = None,
                 split_file: str = None,
                 num_workers: int = 4,
                 prefetch_factor: int = 2,
                 cache_size: int = 100,
                 transform: Callable = None,
                 persistent_workers: bool = True,
                 preload: int = 0,
                 test_mode: bool = False,
                 data_format: str = 'auto',
                 train_blacklist_path: str = None,
                 val_blacklist_path: str = None,
                 test_blacklist_path: str = None,
                 reference_sidecar_path: str = None,
                 reference_sidecar_strict: bool = True,
                 pt_split_dir: str = None):
        super(graph_data_module, self).__init__()
        self.dataset_input = dataset
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.split_file = split_file
        self.val_batch_size = val_batch_size or batch_size
        self.test_batch_size = test_batch_size or self.val_batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.cache_size = cache_size
        self.transform = transform
        self.persistent_workers = persistent_workers
        self.preload = preload
        self.test_mode = test_mode
        self.data_format = data_format
        self.train_blacklist_path = train_blacklist_path
        self.val_blacklist_path = val_blacklist_path
        self.test_blacklist_path = test_blacklist_path
        self.reference_sidecar_path = reference_sidecar_path
        self.reference_sidecar_strict = reference_sidecar_strict
        self.pt_split_dir = pt_split_dir

    @staticmethod
    def _apply_file_blacklist(file_list, blacklist_path, split_name):
        if not blacklist_path:
            return file_list
        if not os.path.exists(blacklist_path):
            print(f"Warning: {split_name} blacklist not found: {blacklist_path}")
            return file_list

        with open(blacklist_path, 'r') as f:
            blacklist = {line.strip() for line in f if line.strip()}
        before_count = len(file_list)
        filtered = [
            name for name in file_list
            if os.path.basename(name) not in blacklist and name not in blacklist
        ]
        removed_count = before_count - len(filtered)
        print(
            f"Applied {split_name} blacklist {blacklist_path}: "
            f"removed {removed_count} / {before_count} files"
        )
        return filtered
        
    def prepare_data(self):
        """Prepare data - Verify the accessibility of the validation dataset"""
        if isinstance(self.dataset_input, str):
            # Verify that the path exists
            if not os.path.exists(self.dataset_input):
                raise FileNotFoundError(f"The data path does not exist: {self.dataset_input}")
            
            # Check if using PT file format (directory with train.txt, val.txt, test.txt)
            if os.path.isdir(self.dataset_input):
                list_dir = self.pt_split_dir or self.dataset_input
                train_file = os.path.join(list_dir, 'train.txt')
                val_file = os.path.join(list_dir, 'val.txt')
                test_file = os.path.join(list_dir, 'test.txt')
                
                if os.path.exists(train_file) and os.path.exists(val_file) and os.path.exists(test_file):
                    print(f"Using PT file format from directory: {self.dataset_input}")
                    self.data_format = 'pt'
                    return  # Early return for PT format
            
            # If set to 'auto', determine the data format
            if self.data_format == 'auto':
                if self.dataset_input.endswith('.lmdb'):
                    self.data_format = 'lmdb'
                elif self.dataset_input.endswith('.npz'):
                    self.data_format = 'npz'
                else:
                    raise ValueError(f"The data format cannot be determined from the file extension: {self.dataset_input}")

            # Verify the LMDB database
            if self.data_format == 'lmdb':
                try:
                    env = lmdb.open(self.dataset_input, readonly=True, lock=False)
                    with env.begin() as txn:
                        num_graphs = int(txn.get('num_graphs'.encode()).decode())
                        print(f"Found {num_graphs} graphs in the LMDB database")
                    env.close()
                except Exception as e:
                    raise RuntimeError(f"Failed to open the LMDB database: {e}")

            # Verify the NPZ file
            elif self.data_format == 'npz':
                try:
                    with np.load(self.dataset_input, allow_pickle=True) as data:
                        if 'graph' in data:
                            graph_data = data['graph'].item()
                            num_graphs = len(graph_data)
                        else:
                            num_graphs = len(data.keys())
                        
                        print(f"Found {num_graphs} graphs in the NPZ file")
                except Exception as e:
                    raise RuntimeError(f"Failed to open NPZ file: {e}")

    def get_dataset_length(self):
        """Get the length of the dataset"""
        if isinstance(self.dataset_input, str):
            if self.data_format == 'lmdb':
                env = lmdb.open(self.dataset_input, readonly=True, lock=False)
                with env.begin() as txn:
                    length = int(txn.get('num_graphs'.encode()).decode())
                env.close()
                return length
            elif self.data_format == 'npz':
                with np.load(self.dataset_input, allow_pickle=True) as data:
                    if 'graph' in data:
                        graph_data = data['graph'].item()
                        return len(graph_data)
                    else:
                        return len(data.keys())
        else:
            return len(self.dataset_input)
            
    def setup(self, stage=None):
        """Set dataset split"""
        # Check if using pre-split PT file lists (train.txt, val.txt, test.txt)
        use_pt_files = False
        if isinstance(self.dataset_input, str) and os.path.isdir(self.dataset_input):
            # Check if train.txt, val.txt, test.txt exist in the directory
            list_dir = self.pt_split_dir or self.dataset_input
            train_file = os.path.join(list_dir, 'train.txt')
            val_file = os.path.join(list_dir, 'val.txt')
            test_file = os.path.join(list_dir, 'test.txt')
            
            if os.path.exists(train_file) and os.path.exists(val_file) and os.path.exists(test_file):
                use_pt_files = True
                print("Found pre-split PT file lists: train.txt, val.txt, test.txt")
                
                # Load file lists
                with open(train_file, 'r') as f:
                    train_file_list = [line.strip() for line in f if line.strip()]
                with open(val_file, 'r') as f:
                    val_file_list = [line.strip() for line in f if line.strip()]
                with open(test_file, 'r') as f:
                    test_file_list = [line.strip() for line in f if line.strip()]

                train_file_list = self._apply_file_blacklist(
                    train_file_list, self.train_blacklist_path, 'train'
                )
                val_file_list = self._apply_file_blacklist(
                    val_file_list, self.val_blacklist_path, 'validation'
                )
                test_file_list = self._apply_file_blacklist(
                    test_file_list, self.test_blacklist_path, 'test'
                )
                
                print(f"Loaded {len(train_file_list)} training files")
                print(f"Loaded {len(val_file_list)} validation files")
                print(f"Loaded {len(test_file_list)} test files")
                
                # Create PT datasets
                if stage == 'fit' or stage is None:
                    self.train_data = PTGraphDataset(
                        self.dataset_input, train_file_list,
                        transform=self.transform, preload=self.preload,
                        reference_sidecar_path=self.reference_sidecar_path,
                        reference_sidecar_strict=self.reference_sidecar_strict,
                    )
                    self.val_data = PTGraphDataset(
                        self.dataset_input, val_file_list,
                        transform=self.transform, preload=self.preload,
                        reference_sidecar_path=self.reference_sidecar_path,
                        reference_sidecar_strict=self.reference_sidecar_strict,
                    )
                
                if stage == 'test' or stage is None:
                    self.test_data = PTGraphDataset(
                        self.dataset_input, test_file_list,
                        transform=self.transform, preload=self.preload,
                        reference_sidecar_path=self.reference_sidecar_path,
                        reference_sidecar_strict=self.reference_sidecar_strict,
                    )
                
                return  # Early return after setting up PT file datasets
        
        # Determine the data format
        if isinstance(self.dataset_input, str):
            if self.data_format == 'auto':
                if self.dataset_input.endswith('.lmdb'):
                    use_lmdb = True
                    use_npz = False
                    self.data_format = 'lmdb'
                elif self.dataset_input.endswith('.npz'):
                    use_lmdb = False
                    use_npz = True
                    self.data_format = 'npz'
                else:
                    raise ValueError(f"The data format cannot be determined from the file extension: {self.dataset_input}")
            elif self.data_format == 'lmdb':
                use_lmdb = True
                use_npz = False
            elif self.data_format == 'npz':
                use_lmdb = False
                use_npz = True
            else:
                raise ValueError(f"Unsupported data format: {self.data_format}")

            dataset_length = self.get_dataset_length()
        else:
            use_lmdb = False
            use_npz = False
            self.dataset = self.dataset_input
            dataset_length = len(self.dataset)

        # If in test mode, use the entire dataset as the test set
        if self.test_mode:
            print("Test mode: Use the entire dataset as the test set without splitting")
            all_indices = list(range(dataset_length))

            if use_lmdb:
                # Test using all indices
                self.test_data = LMDBGraphDataset(
                    self.dataset_input, indices=all_indices, 
                    transform=self.transform, preload=self.preload
                )

                # Create empty training and validation sets (for placeholder purposes)
                self.train_data = LMDBGraphDataset(
                    self.dataset_input, indices=[], 
                    transform=self.transform
                )
                self.val_data = LMDBGraphDataset(
                    self.dataset_input, indices=[], 
                    transform=self.transform
                )
            elif use_npz:
                # Use the dataset in NPZ format
                self.test_data = NPZGraphDataset(
                    self.dataset_input, indices=all_indices, 
                    transform=self.transform, preload=self.preload
                )

                # Create empty training and validation sets
                self.train_data = NPZGraphDataset(
                    self.dataset_input, indices=[], 
                    transform=self.transform
                )
                self.val_data = NPZGraphDataset(
                    self.dataset_input, indices=[], 
                    transform=self.transform
                )
            else:
                # Test using the entire dataset
                self.test_data = Subset(self.dataset, indices=all_indices)

                # Create empty training and validation sets
                self.train_data = Subset(self.dataset, indices=[])
                self.val_data = Subset(self.dataset, indices=[])
        # Regular mode (non-test mode)
        else:
            # Load or create dataset splits
            if self.split_file is not None and os.path.exists(self.split_file):
                print(f"Load the split index from {self.split_file}")
                split_data = np.load(self.split_file)
                train_indices = split_data["train_idx"].tolist()
                val_indices = split_data["val_idx"].tolist()
                test_indices = split_data["test_idx"].tolist()
            else:
                print("Create a new dataset split")
                # Create a random index
                random_state = np.random.RandomState(seed=42)
                indices = list(range(dataset_length))
                random_state.shuffle(indices)

                num_train = round(self.train_ratio * dataset_length)
                num_val = round(self.val_ratio * dataset_length)

                train_indices = indices[:num_train]
                val_indices = indices[num_train:num_train+num_val]
                test_indices = indices[num_train+num_val:]

                # Save the split information
                if self.split_file is not None:
                    np.savez(self.split_file, 
                            train_idx=np.array(train_indices), 
                            val_idx=np.array(val_indices), 
                            test_idx=np.array(test_indices))
                    
                    print(f"The split index has been saved to {self.split_file}")

            # Create an appropriate type of dataset
            if stage == 'fit' or stage is None:
                if use_lmdb:
                    # Processing LMDB with LMDBGraphDataset
                    
                    print("Create training and validation datasets from LMDB")
                    self.train_data = LMDBGraphDataset(
                        self.dataset_input, indices=train_indices, 
                        transform=self.transform, preload=self.preload
                    )
                    self.val_data = LMDBGraphDataset(
                        self.dataset_input, indices=val_indices, 
                        transform=self.transform, preload=self.preload
                    )
                elif use_npz:
                    # Processing NPZ files using NPZGraphDataset
                    
                    print("Create training and validation datasets from NPZ")
                    self.train_data = NPZGraphDataset(
                        self.dataset_input, indices=train_indices, 
                        transform=self.transform, preload=self.preload
                    )
                    self.val_data = NPZGraphDataset(
                        self.dataset_input, indices=val_indices, 
                        transform=self.transform, preload=self.preload
                    )
                else:
                    # Using Subset to Process Regular Lists
                    self.train_data = Subset(self.dataset, indices=train_indices)
                    self.val_data = Subset(self.dataset, indices=val_indices)

            if stage == 'test' or stage is None:
                if use_lmdb:
                    print("Create a test dataset from LMDB")
                    self.test_data = LMDBGraphDataset(
                        self.dataset_input, indices=test_indices, 
                        transform=self.transform, preload=self.preload
                    )
                elif use_npz:
                    print("Create a test dataset from NPZ")
                    self.test_data = NPZGraphDataset(
                        self.dataset_input, indices=test_indices, 
                        transform=self.transform, preload=self.preload
                    )
                else:
                    self.test_data = Subset(self.dataset, indices=test_indices)

    def train_dataloader(self):
        loader_kwargs = {
            'batch_size': self.batch_size,
            'pin_memory': True,
            'shuffle': True,
        }
        
        # Add data loading performance related parameters
        loader_kwargs.update({
            'num_workers': self.num_workers,
            'prefetch_factor': self.prefetch_factor if self.num_workers > 0 else None,
            'persistent_workers': self.persistent_workers if self.num_workers > 0 else False
        })
        
        return DataLoader(self.train_data, **loader_kwargs)
    
    def val_dataloader(self):
        loader_kwargs = {
            'batch_size': self.val_batch_size,
            'pin_memory': True,
            'shuffle': False,
        }
        
        # Add data loading performance related parameters
        loader_kwargs.update({
            'num_workers': self.num_workers,
            'prefetch_factor': self.prefetch_factor if self.num_workers > 0 else None,
            'persistent_workers': self.persistent_workers if self.num_workers > 0 else False
        })
        
        return DataLoader(self.val_data, **loader_kwargs)
    
    def test_dataloader(self):
        loader_kwargs = {
            'batch_size': self.test_batch_size,
            'pin_memory': True,
            'shuffle': False,
        }
        
        # Add data loading performance related parameters
        loader_kwargs.update({
            'num_workers': self.num_workers,
            'prefetch_factor': self.prefetch_factor if self.num_workers > 0 else None,
            'persistent_workers': self.persistent_workers if self.num_workers > 0 else False
        })
        
        return DataLoader(self.test_data, **loader_kwargs)
        
    def save_split(self, split_file):
        """
        Save current dataset split to file
        """
        if not hasattr(self, 'train_data') or not hasattr(self, 'val_data') or not hasattr(self, 'test_data'):
            raise RuntimeError("Dataset has not been set up yet. Call setup() first.")
            
        # Handle different types of datasets to get indices
        if isinstance(self.train_data, LMDBGraphDataset):
            train_indices = self.train_data.indices
        elif isinstance(self.train_data, Subset):
            train_indices = self.train_data.indices
        else:
            train_indices = list(range(len(self.train_data)))
            
        if isinstance(self.val_data, LMDBGraphDataset):
            val_indices = self.val_data.indices
        elif isinstance(self.val_data, Subset):
            val_indices = self.val_data.indices
        else:
            val_indices = list(range(len(self.val_data)))
            
        if isinstance(self.test_data, LMDBGraphDataset):
            test_indices = self.test_data.indices
        elif isinstance(self.test_data, Subset):
            test_indices = self.test_data.indices
        else:
            test_indices = list(range(len(self.test_data)))
        
        np.savez(split_file, 
                 train_idx=np.array(train_indices), 
                 val_idx=np.array(val_indices), 
                 test_idx=np.array(test_indices))
        
        print(f"Split indices saved to {split_file}")

