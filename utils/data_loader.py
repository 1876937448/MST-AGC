import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pickle


class AgriculturalDataset(Dataset):
    """Agricultural dataset - Adapted for new data structure"""

    def __init__(self, samples, static_feat_matrix, id_to_idx):
        """
        :param samples: List of samples
        :param static_feat_matrix: Static feature matrix [num_counties, feature_dim]
        :param id_to_idx: Mapping of county ID to index
        """
        # Ensure samples is a list
        if not isinstance(samples, list):
            raise TypeError(f"samples must be of type list, but got {type(samples)}")

        # === Key modification: Ensure static features are on CPU ===
        # Check if it's a tensor
        if isinstance(static_feat_matrix, torch.Tensor):
            # If the tensor is on GPU, move it to CPU
            if static_feat_matrix.is_cuda:
                static_feat_matrix = static_feat_matrix.cpu()
            # Ensure no gradient tracking
            static_feat_matrix = static_feat_matrix.detach()
        # If it's a numpy array, convert to CPU tensor
        elif isinstance(static_feat_matrix, np.ndarray):
            static_feat_matrix = torch.tensor(static_feat_matrix, dtype=torch.float32)
        # === End modification ===

        # Validate id_to_idx mapping
        if not isinstance(id_to_idx, dict):
            raise TypeError(f"id_to_idx must be of type dict, but got {type(id_to_idx)}")
        if len(id_to_idx) != 82:
            print(f"⚠️ Warning: id_to_idx mapping length is {len(id_to_idx)}, should be 82")
            # Create a default mapping from 0-81 indices
            self.id_to_idx = {i: i for i in range(82)}
            print("Default mapping created: 0-81 indices")
        else:
            # Check if the mapping contains all indices from 0-81
            missing_indices = [i for i in range(82) if i not in id_to_idx.values()]
            if missing_indices:
                print(f"⚠️ Warning: id_to_idx is missing the following indices: {missing_indices}")
                # Add missing indices
                for i in missing_indices:
                    self.id_to_idx[f'missing_{i}'] = i
                print("Added missing indices")
            else:
                self.id_to_idx = id_to_idx

        self.static_feat_matrix = static_feat_matrix
        self.valid_samples = []

        for i, sample in enumerate(samples):
            if not isinstance(sample, dict):
                print(f"⚠️ Warning: Sample {i} is not of type dict: {type(sample)}")
                print(f"Sample content: {str(sample)[:100]}")
                continue

            # Check for required keys
            required_keys = ['hist_annual', 'hist_monthly', 'current_daily', 'county_id', 'target']
            missing_keys = [key for key in required_keys if key not in sample]
            if missing_keys:
                print(f"⚠️ Warning: Sample {i} is missing keys: {missing_keys}")
                continue

            # Check if county_id is in the mapping
            county_id = sample['county_id']
            # The county_id in the sample is already an index, ensure it is within a valid range
            if not isinstance(county_id, int):
                print(f"⚠️ Warning: Sample {i} has a non-integer county_id: {type(county_id)}, value: {county_id}")
                continue
            if county_id < 0 or county_id >= len(self.id_to_idx):
                print(f"⚠️ Warning: Sample {i} has county_id {county_id} out of valid range [0, {len(self.id_to_idx)-1}]")
                print(f"Current id_to_idx length: {len(self.id_to_idx)}")
                print(f"Current id_to_idx mapping: {self.id_to_idx}")
                continue

            self.valid_samples.append(sample)

        print(f"Valid samples: {len(self.valid_samples)}/{len(samples)}")

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx):
        sample = self.valid_samples[idx]

        # Convert to tensors
        hist_annual = torch.tensor(sample['hist_annual'], dtype=torch.float32)
        hist_monthly = torch.tensor(sample['hist_monthly'], dtype=torch.float32)
        current_daily = torch.tensor(sample['current_daily'], dtype=torch.float32)

        # Get static features - directly using the county index from the sample
        county_idx = sample['county_id']
        static_feat = self.static_feat_matrix[county_idx].clone().detach()

        target = torch.tensor(sample['target'], dtype=torch.float32)

        # Ensure county_id is a tensor
        county_id_tensor = torch.tensor([county_idx], dtype=torch.long)

        return {
            'hist_annual': hist_annual,
            'hist_monthly': hist_monthly,
            'current_daily': current_daily,
            'static': static_feat,  # Add static feature
            'county_id': county_id_tensor,  # County index as tensor
            'target': target
        }

def create_data_loaders(dataset_dict, batch_size, num_workers=0, id_to_idx=None):
    """Create safe data loaders - Adapted for new data structure"""
    # Ensure the dataset contains the correct keys
    required_keys = ['train', 'val', 'test', 'static_feat_matrix']
    for key in required_keys:
        if key not in dataset_dict:
            raise KeyError(f"Dataset is missing required key '{key}'")

    # Get the static feature matrix
    static_feat_matrix = dataset_dict['static_feat_matrix']

    # If id_to_idx is not provided, get it from dataset_dict
    if id_to_idx is None:
        if 'id_to_idx' not in dataset_dict:
            raise KeyError("Dataset is missing required key 'id_to_idx'")
        id_to_idx = dataset_dict['id_to_idx']

    # === New Log: Record static feature device ===
    if isinstance(static_feat_matrix, torch.Tensor):
        device_str = f"GPU:{static_feat_matrix.get_device()}" if static_feat_matrix.is_cuda else "CPU"
        print(f"Static feature matrix device: {device_str}, shape: {static_feat_matrix.shape}")

    # Create datasets
    train_dataset = AgriculturalDataset(dataset_dict['train'], static_feat_matrix, id_to_idx)
    val_dataset = AgriculturalDataset(dataset_dict['val'], static_feat_matrix, id_to_idx)
    test_dataset = AgriculturalDataset(dataset_dict['test'], static_feat_matrix, id_to_idx)

    # Optimized collate function
    def safe_collate(batch):
        """Handle various potential data issues"""
        # Check batch type
        if not isinstance(batch, list) or len(batch) == 0:
            print(f"⚠️ Invalid batch: {type(batch)}")
            return {}

        # Initialize result dictionary
        collated = {}

        # Process each key
        for key in batch[0].keys():
            try:
                # Collect values for the key across all samples
                values = [item[key] for item in batch]

                # Special handling for county_id (needs to remain as an integer tensor)
                if key == 'county_id':
                    collated[key] = torch.stack(values)

                # Handle tensor types
                elif isinstance(values[0], torch.Tensor):
                    # For 3D data (e.g., hist_monthly), stack directly
                    if values[0].ndim >= 2:
                        collated[key] = torch.stack(values)
                    # For 1D data (e.g., static), stack directly
                    else:
                        collated[key] = torch.stack(values)

                # Handle other types
                else:
                    collated[key] = torch.tensor(np.array(values))

            except Exception as e:
                print(f"⚠️ Error processing batch key '{key}': {e}")
                # Add placeholder to avoid crashing
                collated[key] = torch.zeros(len(batch))

        return collated

    # Create data loaders
    loader_args = {
        'batch_size': batch_size,
        'pin_memory': True,
        'collate_fn': safe_collate,
        'num_workers': num_workers
    }

    return {
        'train': DataLoader(train_dataset, shuffle=True, **loader_args),
        'val': DataLoader(val_dataset, shuffle=False, **loader_args),
        'test': DataLoader(test_dataset, shuffle=False, **loader_args)
    }


def load_processed_dataset(file_path):
    """Load the processed dataset"""
    try:
        with open(file_path, 'rb') as f:
            dataset = pickle.load(f)

        # Check and add target_scaler (if missing)
        if 'target_scaler' not in dataset:
            print("Warning: Dataset is missing target_scaler!")
            # Create a default scaler (this is just a temporary solution)
            from sklearn.preprocessing import StandardScaler
            dataset['target_scaler'] = StandardScaler()
            print("Created default target_scaler")

        # Ensure all arrays are converted to Tensor
        tensor_keys = ['train_x', 'train_y', 'val_x', 'val_y', 'test_x', 'test_y', 'static_feat_matrix']
        for key in tensor_keys:
            if key in dataset and isinstance(dataset[key], np.ndarray):
                dataset[key] = torch.tensor(dataset[key], dtype=torch.float32)

        # Special handling for geo_adj
        if 'geo_adj' in dataset and isinstance(dataset['geo_adj'], np.ndarray):
            dataset['geo_adj'] = torch.tensor(dataset['geo_adj'], dtype=torch.float32)

        # Ensure id_to_idx exists and has length 82
        if 'id_to_idx' not in dataset:
            raise KeyError("Dataset is missing 'id_to_idx' mapping")
        elif len(dataset['id_to_idx']) != 82:
            print(f"⚠️ Warning: id_to_idx mapping length is {len(dataset['id_to_idx'])}, should be 82")
            # Create a default mapping from 0-81 indices
            dataset['id_to_idx'] = {i: i for i in range(82)}
            print("Created default mapping: 0-81 indices")

        return dataset
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

