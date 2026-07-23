from typing import Union, Dict, Tuple, List
import os
import time
import tqdm

from pymatgen.core.structure import Structure
import numpy as np
import torch
from torch_geometric.data import InMemoryDataset
from torch.utils.data import Dataset as TorchDataset
try:
    # pathos can serialize a wider range of callables, but graph generation
    # only needs a normal process pool in the common case.  Keeping this
    # optional makes the reader usable in existing HamGNN environments.
    from pathos.multiprocessing import ProcessingPool as Pool
except ImportError:
    from multiprocessing.pool import Pool

from .graph import get_graph, load_orbital_types
from .utils import process_targets
from .e3modules import e3TensorDecomp


def build_graph_from_folder(folder, radius, max_num_nbr, edge_Aij,
                            default_dtype_torch, target_file_name,
                            inference=False, only_ij=False):
    """Load one DeepH-preprocessed structure without materialising a dataset."""
    stru_id = os.path.split(folder)[-1]
    site_positions = np.loadtxt(os.path.join(folder, 'site_positions.dat')).T
    elements = np.loadtxt(os.path.join(folder, 'element.dat'))
    if len(elements.shape) == 0:
        elements = elements[None]
        site_positions = site_positions[None, :]
    structure = Structure(np.loadtxt(os.path.join(folder, 'lat.dat')).T,
                          elements, site_positions, coords_are_cartesian=True,
                          to_unit_cell=False)
    cart_coords = torch.tensor(structure.cart_coords, dtype=default_dtype_torch)
    frac_coords = torch.tensor(structure.frac_coords, dtype=default_dtype_torch)
    numbers = torch.tensor(structure.atomic_numbers)
    structure.lattice.matrix.setflags(write=True)
    lattice = torch.tensor(structure.lattice.matrix, dtype=default_dtype_torch)
    return get_graph(
        cart_coords, frac_coords, numbers, stru_id, r=radius,
        max_num_nbr=max_num_nbr, edge_Aij=edge_Aij, lattice=lattice,
        default_dtype_torch=default_dtype_torch, data_folder=folder,
        target_file_name=target_file_name, inference=inference,
        only_ij=only_ij, create_from_DFT=radius < 0,
    )

class AijData(InMemoryDataset):
    def __init__(self, raw_data_dir: str, graph_dir: str, target: str,
                 dataset_name : str, multiprocessing: bool, radius: float, max_num_nbr: int, edge_Aij: bool,
                 default_dtype_torch, nums: int = None, inference:bool = False, only_ij: bool = False, load_graph=True):
        """
        :param raw_data_dir: 原始数据目录, 允许存在嵌套
when interface == 'h5',
raw_data_dir
├── 00
│     ├──<target>s.h5
│     ├──element.dat
│     ├──orbital_types.dat
│     ├──site_positions.dat
│     ├──lat.dat
│     └──info.json
├── 01
│     ├──<target>s.h5
│     ├──element.dat
│     ├──orbital_types.dat
│     ├──site_positions.dat
│     ├──lat.dat
│     └──info.json
├── 02
│     ├──<target>s.h5
│     ├──element.dat
│     ├──orbital_types.dat
│     ├──site_positions.dat
│     ├──lat.dat
│     └──info.json
├── ...
        :param graph_dir: 存储图的目录
        :param multiprocessing: 多进程生成图
        :param radius: 生成图的截止半径
        :param max_num_nbr: 生成图限制最大近邻数, 为 0 时不限制
        :param edge_Aij: 图的边是否一一对应 Aij, 如果是为 False 则存在两套图的连接, 一套用于节点更新, 一套用于记录 Aij
        :param default_dtype_torch: 浮点数数据类型
        """
        self.raw_data_dir = raw_data_dir
        assert dataset_name.find('-') == -1, '"-" can not be included in the dataset name'
        create_from_DFT = radius < 0
        radius_info = 'rFromDFT' if create_from_DFT else f'{radius}r{max_num_nbr}mn'
        if target == 'hamiltonian':
            graph_file_name = f'HGraph-{dataset_name}-{radius_info}-edge{"" if edge_Aij else "!"}=Aij{"-undrct" if only_ij else ""}.pkl' # undrct = undirected
        elif target == 'density_matrix':
            graph_file_name = f'DMGraph-{dataset_name}-{radius_info}-{edge_Aij}edge{"-undrct" if only_ij else ""}.pkl'
        else:
            raise ValueError('Unknown prediction target: {}'.format(target))
        self.data_file = os.path.join(graph_dir, graph_file_name)
        os.makedirs(graph_dir, exist_ok=True)
        self.data, self.slices = None, None
        self.target = target
        self.target_file_name = 'overlaps.h5' if inference else f'{self.target}s.h5'
        self.dataset_name = dataset_name
        self.multiprocessing = multiprocessing
        self.radius = radius
        self.max_num_nbr = max_num_nbr
        self.create_from_DFT = create_from_DFT
        self.edge_Aij = edge_Aij
        self.default_dtype_torch = default_dtype_torch

        self.nums = nums
        self.inference = inference
        self.only_ij = only_ij
        self.transform = None
        self.__indices__ = None
        self.__data_list__ = None
        self._indices = None
        self._data_list = None

        print(f'Graph data file: {graph_file_name}')
        if os.path.exists(self.data_file):
            print('Use existing graph data file')
        else:
            assert raw_data_dir, 'Required graph does not exist, or graph filename cannot be correctly identified'
            print('Process new data file......')
            self.process()
        if load_graph:
            begin = time.time()
            loaded_data = torch.load(self.data_file)
            self.data, self.slices, self.info = loaded_data
            print(f'Finish loading the processed {len(self)} structures (spinful: {self.info["spinful"]}, '
                f'the number of atomic types: {len(self.info["index_to_Z"])}), cost {time.time() - begin:.2f} seconds')
    
    @classmethod
    def from_existing_graph(cls, existing_graph_dir, default_dtype_torch):
        assert os.path.isfile(existing_graph_dir), f'Required graph {existing_graph_dir} does not exist'
        save_graph_dir = os.path.dirname(existing_graph_dir)
        existing_graph_dir = os.path.basename(existing_graph_dir)
        assert existing_graph_dir[-4:] == '.pkl', 'graph filename extension should be .pkl'
        options = existing_graph_dir.rstrip('.pkl').split('-')
        if options[0][0] == 'H':
            target = 'hamiltonian'
        elif options[0][0:2] == 'DM':
            target = 'density_matrix'
        else:
            raise ValueError(f'Cannot identify graph file {existing_graph_dir}')
        dataset_name = options[1]
        if options[2] == 'rFromDFT':
            cutoff_radius = -1
        else:
            cutoff_radius = float(options[2].split('r')[0])
        only_ij = options[-1] == 'undrct'
        return cls(
            raw_data_dir=None, 
            graph_dir=save_graph_dir, 
            target=target, 
            dataset_name=dataset_name, 
            multiprocessing=False, 
            radius=cutoff_radius, 
            max_num_nbr=0,               #todo
            edge_Aij=True,               #todo
            default_dtype_torch=default_dtype_torch,
            only_ij=only_ij,
            )

    def process_worker(self, folder, **kwargs):
        return build_graph_from_folder(
            folder, self.radius, self.max_num_nbr, self.edge_Aij,
            self.default_dtype_torch, self.target_file_name,
            inference=self.inference, only_ij=self.only_ij,
        )

    def process(self):
        begin = time.time()
        folder_list = []
        print(f'Looking for preprocessed data under: {self.raw_data_dir}')
        for root, dirs, files in os.walk(self.raw_data_dir):
            if {'element.dat', 'orbital_types.dat', 'lat.dat', 'site_positions.dat'}.issubset(files):
                if self.target_file_name in files:
                    folder_list.append(root)
        # A stable ordering makes the element vocabulary and graph cache
        # reproducible when a dataset is stored in nested directories.
        folder_list.sort()
        folder_list = folder_list[: self.nums]
        assert len(folder_list) != 0, "Can not find any structure"
        print('Found %d structures, have cost %d seconds' % (len(folder_list), time.time() - begin))

        begin = time.time()
        if self.multiprocessing:
            print('Use multiprocessing')
            with Pool() as pool:
                data_list = list(tqdm.tqdm(pool.imap(self.process_worker, folder_list), total=len(folder_list)))
        else:
            data_list = [self.process_worker(folder) for folder in tqdm.tqdm(folder_list)]
        print('Finish processing %d structures, have cost %d seconds' % (len(data_list), time.time() - begin))
        index_to_Z, Z_to_index = self.element_statistics(data_list)

        spinful = data_list[0].spinful
        for d in data_list:
            assert spinful == d.spinful
            
        orbital_types_new = self.collect_orbital_types(folder_list, index_to_Z)
        self.pad_Aij_to_global_basis(data_list, orbital_types_new, spinful)

        begin = time.time()
        data, slices = self.collate(data_list)
        torch.save((data, slices, dict(spinful=spinful, index_to_Z=index_to_Z, Z_to_index=Z_to_index, orbital_types=orbital_types_new)), self.data_file)
        print('Finished saving %d structures to save_graph_dir, have cost %d seconds' % (len(data_list), time.time() - begin))

    def element_statistics(self, data_list):
        """Build one element vocabulary from the *whole* dataset.

        Graph labels are indexed by atomic number before this method runs.  It
        is therefore essential not to take the vocabulary from the first
        structure: a mixed-composition dataset can otherwise silently map an
        element in a later structure to ``-1``.
        """
        index_to_Z = torch.unique(
            torch.cat([data.x.reshape(-1) for data in data_list]), sorted=True
        ).to(torch.int64)
        max_atomic_number = int(index_to_Z.max().item())
        Z_to_index = torch.full((max_atomic_number + 1,), -1, dtype=torch.int64)
        Z_to_index[index_to_Z] = torch.arange(len(index_to_Z))

        for data in data_list:
            data.x = Z_to_index[data.x]

        return index_to_Z, Z_to_index

    @staticmethod
    def collect_orbital_types(folder_list, index_to_Z):
        """Return a canonical orbital-type list ordered as ``index_to_Z``.

        ``orbital_types.dat`` is per atom in DeepH's preprocessed format.  A
        universal model needs a single, consistent numerical basis for each
        atomic number across all structures.  We gather it from every sample
        and fail early if the same element is represented by different bases;
        mixing such labels would make both losses and reconstructed HR blocks
        ill-defined.
        """
        orbital_types_by_Z = {}
        source_by_Z = {}
        for folder in folder_list:
            elements = np.atleast_1d(np.loadtxt(os.path.join(folder, 'element.dat'), dtype=np.int64))
            _, orbital_types = load_orbital_types(
                path=os.path.join(folder, 'orbital_types.dat'), return_orbital_types=True
            )
            if len(elements) != len(orbital_types):
                raise ValueError(
                    f'{folder}: element.dat has {len(elements)} entries but '
                    f'orbital_types.dat has {len(orbital_types)} lines'
                )
            for Z, orbital_type in zip(elements, orbital_types):
                Z = int(Z)
                orbital_type = tuple(int(l) for l in orbital_type)
                if Z in orbital_types_by_Z and orbital_types_by_Z[Z] != orbital_type:
                    raise ValueError(
                        f'Inconsistent orbital_types for Z={Z}: '
                        f'{orbital_types_by_Z[Z]} in {source_by_Z[Z]}, but '
                        f'{orbital_type} in {folder}. Use one ABACUS orbital basis per element.'
                    )
                orbital_types_by_Z[Z] = orbital_type
                source_by_Z.setdefault(Z, folder)

        missing = [int(Z) for Z in index_to_Z.tolist() if int(Z) not in orbital_types_by_Z]
        if missing:
            raise ValueError(f'Missing orbital_types.dat entries for atomic numbers: {missing}')
        return [list(orbital_types_by_Z[int(Z)]) for Z in index_to_Z.tolist()]

    @staticmethod
    def pad_Aij_to_global_basis(data_list, orbital_types, spinful):
        """Pad per-structure Hamiltonian labels for PyG in-memory collation.

        DeepH preprocessing stores an ``Aij`` tensor with the largest AO count
        *inside that structure*.  This differs between compositions, whereas
        ``InMemoryDataset.collate`` requires all non-concatenation dimensions
        to match.  Padding with NaN is safe: ``set_mask`` selects only real
        element/orbital blocks and its mask excludes every padded entry.
        """
        max_num_orbital = max(
            sum(2 * l + 1 for l in atom_orbital_types)
            for atom_orbital_types in orbital_types
        )
        matrix_size = max_num_orbital * (2 if spinful else 1)
        for data in data_list:
            if data.Aij is None:
                continue
            if data.Aij.shape[1:] == (matrix_size, matrix_size):
                continue
            if data.Aij.shape[1] > matrix_size or data.Aij.shape[2] > matrix_size:
                raise ValueError(
                    f'Label matrix {tuple(data.Aij.shape[1:])} exceeds the '
                    f'global basis size {matrix_size}'
                )
            Aij_padded = torch.full(
                (data.Aij.shape[0], matrix_size, matrix_size),
                torch.nan, dtype=data.Aij.dtype, device=data.Aij.device
            )
            Aij_padded[:, :data.Aij.shape[1], :data.Aij.shape[2]] = data.Aij
            data.Aij = Aij_padded

    def set_mask(self, targets, del_Aij=True, convert_to_net=False):
        begin = time.time()
        print("\nSetting mask for dataset...")
        
        spinful = self.info['spinful']
        
        dtype = torch.get_default_dtype()
        if spinful:
            if dtype == torch.float32:
                dtype = torch.complex64
            elif dtype == torch.float64:
                dtype = torch.complex128
            else:
                raise ValueError(f'Unsupported dtype: {dtype}')
        
        equivariant_blocks, out_js_list, out_slices = process_targets(self.info['orbital_types'], self.info["index_to_Z"], targets)
        if convert_to_net:
            construct_kernel = e3TensorDecomp(None, out_js_list, torch.get_default_dtype(), spinful=spinful, if_sort=True) # todo: dtype
        
        atom_num_orbital = [sum(map(lambda x: 2 * x + 1,atom_orbital_types)) for atom_orbital_types in self.info['orbital_types']]

        data_list_mask = []
        for data in self:
            assert data.spinful == spinful
            if data.Aij is not None:
                if not torch.all(data.Aij_mask):
                    raise NotImplementedError("Not yet have support for graph radius including Aij without calculation")

            # label of each edge is a vector which is each target H block flattened and concatenated
            if spinful:
                label = torch.zeros(data.num_edges, 4, out_slices[-1], dtype=dtype)
                mask = torch.zeros(data.num_edges, 4, out_slices[-1], dtype=torch.int8)
            else:
                label = torch.zeros(data.num_edges, out_slices[-1], dtype=dtype)
                mask = torch.zeros(data.num_edges, out_slices[-1], dtype=torch.int8)

            atomic_number_edge_i = data.x[data.edge_index[0]]
            atomic_number_edge_j = data.x[data.edge_index[1]]
            # Only a small subset of the global Z_i--Z_j vocabulary occurs in
            # one crystal.  Index those pairs once, then query each output
            # block by the pairs actually present.  The former implementation
            # scanned every global pair over every edge, which becomes the
            # dominant cost for a universal multi-element dataset.
            present_pairs = []
            edge_pair_indices = torch.stack([atomic_number_edge_i, atomic_number_edge_j], dim=1)
            for pair in torch.unique(edge_pair_indices, dim=0).tolist():
                condition_atomic_number_i, condition_atomic_number_j = map(int, pair)
                N_M_str = (
                    f'{self.info["index_to_Z"][condition_atomic_number_i].item()} '
                    f'{self.info["index_to_Z"][condition_atomic_number_j].item()}'
                )
                condition_index = torch.nonzero(
                    (atomic_number_edge_i == condition_atomic_number_i)
                    & (atomic_number_edge_j == condition_atomic_number_j),
                    as_tuple=False,
                ).flatten()
                present_pairs.append((
                    N_M_str, condition_atomic_number_i,
                    condition_atomic_number_j, condition_index,
                ))
            for index_out, equivariant_block in enumerate(equivariant_blocks):
                out_slice = slice(out_slices[index_out], out_slices[index_out + 1])
                for N_M_str, condition_atomic_number_i, condition_atomic_number_j, condition_index in present_pairs:
                    block_slice = equivariant_block.get(N_M_str)
                    if block_slice is None:
                        continue
                    condition_slice_i = slice(block_slice[0], block_slice[1])
                    condition_slice_j = slice(block_slice[2], block_slice[3])
                    if spinful:
                        condition_slice_i_ds = slice(atom_num_orbital[condition_atomic_number_i] + block_slice[0],
                                                      atom_num_orbital[condition_atomic_number_i] + block_slice[1]) # ds = down spin
                        condition_slice_j_ds = slice(atom_num_orbital[condition_atomic_number_j] + block_slice[2],
                                                     atom_num_orbital[condition_atomic_number_j] + block_slice[3])
                    if data.Aij is not None:
                        if spinful:
                            # noncollinear spin block order:
                            # 0(uu) 1(ud)
                            # 2(du) 3(dd)
                            label[condition_index, 0, out_slice] += data.Aij[:, condition_slice_i, condition_slice_j].reshape(data.num_edges, -1)[condition_index]
                            label[condition_index, 1, out_slice] += data.Aij[:, condition_slice_i, condition_slice_j_ds].reshape(data.num_edges, -1)[condition_index]
                            label[condition_index, 2, out_slice] += data.Aij[:, condition_slice_i_ds, condition_slice_j].reshape(data.num_edges, -1)[condition_index]
                            label[condition_index, 3, out_slice] += data.Aij[:, condition_slice_i_ds, condition_slice_j_ds].reshape(data.num_edges, -1)[condition_index]
                            mask[condition_index, :, out_slice] += 1
                        else:
                            label[condition_index, out_slice] += data.Aij[:, condition_slice_i, condition_slice_j].reshape(data.num_edges, -1)[condition_index]
                            mask[condition_index, out_slice] += 1
            if del_Aij:
                del data.Aij_mask
            if data.Aij is not None:
                if convert_to_net:
                    label = construct_kernel.get_net_out(label)
                data.label = label
                assert torch.all((mask == 1) | (mask == 0)), 'Some blocks are required to predict multiple times'
                mask = mask.bool()
                if spinful and convert_to_net:
                    mask = construct_kernel.convert_mask(mask)
                data.mask = mask
                if del_Aij:
                    del data.Aij
            data_list_mask.append(data)

        self.__indices__ = None
        self.__data_list__ = None
        self._indices = None
        self._data_list = None
        data, slices = self.collate(data_list_mask)
        self.data, self.slices = data, slices
        print(f"Finished setting mask for dataset, cost {time.time() - begin:.2f} seconds")

        return out_js_list, out_slices


class LazyAijData(TorchDataset):
    """Split-aware, per-structure DeepH-E3 dataset for full HCD training.

    Unlike :class:`AijData`, this class never concatenates every ``Aij`` into
    one in-memory tensor.  It reads one preprocessed structure in ``__getitem__``
    and constructs only that structure's masked target.  ``split_dir`` must
    contain the already-filtered ``train.txt``, ``val.txt`` and ``test.txt``
    lists generated from the HamGNN-fixed split.
    """

    def __init__(self, raw_data_dir, split_dir, target, radius, max_num_nbr,
                 edge_Aij, default_dtype_torch, inference=False, only_ij=False):
        self.raw_data_dir = raw_data_dir
        self.split_dir = split_dir
        self.target = target
        self.radius = radius
        self.max_num_nbr = max_num_nbr
        self.edge_Aij = edge_Aij
        self.default_dtype_torch = default_dtype_torch
        self.inference = inference
        self.only_ij = only_ij
        self.target_file_name = 'overlaps.h5' if inference else f'{target}s.h5'

        self.stru_ids = []
        self.split_indices = {}
        seen = set()
        for split in ('train', 'val', 'test'):
            list_path = os.path.join(split_dir, f'{split}.txt')
            if not os.path.isfile(list_path):
                raise FileNotFoundError(f'Missing fixed split list: {list_path}')
            ids = [line.strip() for line in open(list_path) if line.strip()]
            overlap = seen.intersection(ids)
            if overlap:
                raise ValueError(f'Samples occur in multiple fixed splits: {sorted(overlap)[:5]}')
            start = len(self.stru_ids)
            self.stru_ids.extend(ids)
            self.split_indices[split] = list(range(start, len(self.stru_ids)))
            seen.update(ids)
        self.folders = [os.path.join(raw_data_dir, stru_id) for stru_id in self.stru_ids]
        missing = [folder for folder in self.folders if not os.path.isdir(folder)]
        if missing:
            raise FileNotFoundError(f'{len(missing)} fixed-split structures are missing; example: {missing[0]}')

        self.info = self._build_info()
        self._targets = None
        self._equivariant_blocks = None
        self._out_slices = None
        self._atom_num_orbital = None

    def _build_info(self):
        all_elements = []
        spinful_values = set()
        for folder in tqdm.tqdm(self.folders, desc='Scanning fixed-split metadata'):
            all_elements.append(torch.as_tensor(
                np.atleast_1d(np.loadtxt(os.path.join(folder, 'element.dat'), dtype=np.int64))
            ))
            with open(os.path.join(folder, 'info.json')) as f:
                import json
                spinful_values.add(bool(json.load(f)['isspinful']))
        if len(spinful_values) != 1:
            raise ValueError(f'Mixed spinful/non-spinful structures are unsupported: {spinful_values}')
        index_to_Z = torch.unique(torch.cat(all_elements), sorted=True).to(torch.int64)
        max_Z = int(index_to_Z.max().item())
        Z_to_index = torch.full((max_Z + 1,), -1, dtype=torch.int64)
        Z_to_index[index_to_Z] = torch.arange(len(index_to_Z))
        orbital_types = AijData.collect_orbital_types(self.folders, index_to_Z)
        return dict(spinful=spinful_values.pop(), index_to_Z=index_to_Z,
                    Z_to_index=Z_to_index, orbital_types=orbital_types)

    def __len__(self):
        return len(self.stru_ids)

    def set_mask(self, targets, del_Aij=True, convert_to_net=False):
        if convert_to_net:
            raise NotImplementedError('LazyAijData currently supports convert_net_out=False only')
        self._targets = targets
        self._equivariant_blocks, _, self._out_slices = process_targets(
            self.info['orbital_types'], self.info['index_to_Z'], targets
        )
        self._atom_num_orbital = [
            sum(2 * l + 1 for l in orbital_types)
            for orbital_types in self.info['orbital_types']
        ]
        return self._out_slices

    def __getitem__(self, index):
        if self._targets is None and not self.inference:
            raise RuntimeError('Call set_mask(targets) before reading a lazy training dataset')
        data = build_graph_from_folder(
            self.folders[index], self.radius, self.max_num_nbr, self.edge_Aij,
            self.default_dtype_torch, self.target_file_name,
            inference=self.inference, only_ij=self.only_ij,
        )
        data.x = self._encode_atomic_numbers(data.x)
        if data.Aij is not None:
            AijData.pad_Aij_to_global_basis([data], self.info['orbital_types'], self.info['spinful'])
            self._attach_labels(data)
        return data

    def _encode_atomic_numbers(self, numbers):
        numbers = numbers.to(torch.int64)
        if int(numbers.max()) >= len(self.info['Z_to_index']):
            raise ValueError(f'Unexpected element in {numbers.tolist()}')
        encoded = self.info['Z_to_index'][numbers]
        if torch.any(encoded < 0):
            raise ValueError(f'Unexpected element in {numbers.tolist()}')
        return encoded

    def _attach_labels(self, data):
        spinful = self.info['spinful']
        dtype = data.Aij.dtype
        out_dim = self._out_slices[-1]
        label = torch.zeros((data.num_edges, 4, out_dim), dtype=dtype) if spinful else torch.zeros((data.num_edges, out_dim), dtype=dtype)
        mask = torch.zeros_like(label, dtype=torch.bool)
        edge_i = data.x[data.edge_index[0]]
        edge_j = data.x[data.edge_index[1]]
        present_pairs = []
        for pair in torch.unique(torch.stack([edge_i, edge_j], dim=1), dim=0).tolist():
            i, j = map(int, pair)
            name = f'{self.info["index_to_Z"][i].item()} {self.info["index_to_Z"][j].item()}'
            edge_index = torch.nonzero((edge_i == i) & (edge_j == j), as_tuple=False).flatten()
            present_pairs.append((name, i, j, edge_index))
        for output_index, equivariant_block in enumerate(self._equivariant_blocks):
            out_slice = slice(self._out_slices[output_index], self._out_slices[output_index + 1])
            for name, i, j, edge_index in present_pairs:
                block = equivariant_block.get(name)
                if block is None:
                    continue
                si, sj = slice(block[0], block[1]), slice(block[2], block[3])
                if spinful:
                    ndi, ndj = self._atom_num_orbital[i], self._atom_num_orbital[j]
                    sid, sjd = slice(ndi + block[0], ndi + block[1]), slice(ndj + block[2], ndj + block[3])
                    label[edge_index, 0, out_slice] = data.Aij[:, si, sj].reshape(data.num_edges, -1)[edge_index]
                    label[edge_index, 1, out_slice] = data.Aij[:, si, sjd].reshape(data.num_edges, -1)[edge_index]
                    label[edge_index, 2, out_slice] = data.Aij[:, sid, sj].reshape(data.num_edges, -1)[edge_index]
                    label[edge_index, 3, out_slice] = data.Aij[:, sid, sjd].reshape(data.num_edges, -1)[edge_index]
                    mask[edge_index, :, out_slice] = True
                else:
                    label[edge_index, out_slice] = data.Aij[:, si, sj].reshape(data.num_edges, -1)[edge_index]
                    mask[edge_index, out_slice] = True
        data.label = label
        data.mask = mask
        del data.Aij
        del data.Aij_mask
