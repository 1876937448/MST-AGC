import os
import sys
import json
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add project root directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../../'))
sys.path.append(project_root)
print(f"Project root directory: {project_root}")

from models.predictor import MultiScaleYieldPredictor
from utils.data_loader import create_data_loaders


def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def create_model(config, dataset_dict):
    model_params = config['model']

    # Get necessary information from the dataset
    static_feat_matrix = dataset_dict['static_feat_matrix']
    id_to_idx = dataset_dict['id_to_idx']
    num_counties = len(id_to_idx)

    # Get feature dimensions from feature_dims
    feature_dims = dataset_dict['feature_dims']
    annual_feat_dim = feature_dims['annual']
    monthly_feat_dim = feature_dims['monthly']
    daily_feat_dim = feature_dims['daily']
    print(f"Feature dimensions - Annual: {annual_feat_dim}, Monthly: {monthly_feat_dim}, Daily: {daily_feat_dim}")

    # Geographical adjacency matrix
    geo_adj = dataset_dict['geo_adj']
    geo_adj = torch.tensor(geo_adj, dtype=torch.float32)
    print(f"Adjacency matrix shape: {geo_adj.shape}")

    # Create model - Note: this model has 3 GNN layers, uses graph learner, no temporal encoder
    model = MultiScaleYieldPredictor(
        num_counties=num_counties,
        annual_feat_dim=annual_feat_dim,
        monthly_feat_dim=monthly_feat_dim,
        daily_feat_dim=daily_feat_dim,
        hidden_dim=model_params['hidden_dim'],
        num_gnn_layers=model_params['num_gnn_layers'],  # Should be 3
        static_feat_matrix=static_feat_matrix,
        geo_adj=geo_adj,
        id_to_idx=id_to_idx,
        temporal_encoder=model_params['temporal_encoder'],  # Should be False
        graph_learner=model_params['graph_learner'],  # Should be True
        fixed_graph=model_params['fixed_graph'],  # Should be False
        ema_update=model_params['ema_update'],
        county_adapter=model_params['county_adapter'],  # Should be True
        gnn_type=model_params['gnn_type']  # Should be 'gcn'
    )

    return model


def evaluate_model(model, test_loader, device, target_scaler=None):
    model.eval()
    all_predictions = []
    all_targets = []
    all_county_ids = []

    # Log the model components usage
    print(f"\nModel components usage:")
    print(f"  use_temporal_encoder: {model.temporal_encoder is not 'none'}")
    print(f"  use_graph_learner: {getattr(model, 'graph_learner', False)}")
    print(f"  fixed_graph: {getattr(model, 'fixed_graph', False)}")
    print(f"  ema_update: {getattr(model, 'ema_update', False)}")
    print(f"  num_gnn_layers: {getattr(model, 'num_gnn_layers', 0)}")
    print(f"  gnn_type: {getattr(model, 'gnn_type', 'none')}")
    print(f"  county_adapter: {getattr(model, 'county_adapter', False)}")

    with torch.no_grad():
        for batch in test_loader:
            # Move data to device
            hist_annual = batch['hist_annual'].to(device)
            hist_monthly = batch['hist_monthly'].to(device)
            current_daily = batch['current_daily'].to(device)
            county_ids = batch['county_id'].to(device)
            target = batch['target'].to(device)

            # Forward pass through the model
            output = model(hist_annual, hist_monthly, current_daily, county_ids)

            # Collect predictions, targets, and county IDs
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            all_county_ids.append(county_ids.cpu().numpy())

    # Concatenate results from all batches
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_county_ids = np.concatenate(all_county_ids, axis=0)

    return all_predictions, all_targets, all_county_ids


def save_predictions_and_targets(predictions, targets, county_ids, save_dir):
    """Save predictions and targets as .npy files"""
    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Save predictions
    predictions_path = os.path.join(save_dir, 'predictions.npy')
    np.save(predictions_path, predictions)
    print(f"Predictions saved to: {predictions_path}")

    # Save targets
    targets_path = os.path.join(save_dir, 'targets.npy')
    np.save(targets_path, targets)
    print(f"Targets saved to: {targets_path}")

    # Save county IDs
    county_ids_path = os.path.join(save_dir, 'county_ids.npy')
    np.save(county_ids_path, county_ids)
    print(f"County IDs saved to: {county_ids_path}")


def main():
    # Configuration paths - Use the config file in the current directory
    config_path = os.path.join(current_dir, 'config.json')
    model_path = os.path.join(current_dir, 'best_model.pth')
    save_dir = current_dir
    model_name = 'AGL+GCN'

    # Load configuration
    config = load_config(config_path)

    # Load dataset
    dataset_path = config['data']['dataset_path']
    print(f"Loading dataset: {dataset_path}")
    with open(dataset_path, 'rb') as f:
        dataset_dict = pickle.load(f)
    print(f"Dataset keys: {list(dataset_dict.keys())}")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config['system']['gpu'] != -1 else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = create_model(config, dataset_dict)
    model.to(device)

    # Load model weights
    checkpoint = torch.load(model_path, map_location=device)
    # Try to extract the model state_dict from the checkpoint
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f"Loaded model weights: {model_path}")

    # Create data loaders
    data_loaders = create_data_loaders(dataset_dict, config['training']['batch_size'],
                                       id_to_idx=dataset_dict['id_to_idx'])
    test_loader = data_loaders['test']
    print(f"Test set size: {len(test_loader.dataset)}")

    # Evaluate model and get predictions, targets, and county IDs
    print("Evaluating model and collecting predictions and targets...")
    predictions, targets, county_ids = evaluate_model(model, test_loader, device)

    # Use target_scaler for inverse transformation to get values in the original scale
    target_scaler = dataset_dict['target_scaler']
    if target_scaler is not None:
        print("Inverse transforming predictions and targets...")
        predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

        # Print debug info to confirm correct inverse transformation
        print(f"target_scaler mean: {target_scaler.mean_}")
        print(f"target_scaler scale: {target_scaler.scale_}")
        print(f"Inverse transformed prediction range: [{np.min(predictions_real):.2f}, {np.max(predictions_real):.2f}]")
        print(f"Inverse transformed target range: [{np.min(targets_real):.2f}, {np.max(targets_real):.2f}]")
    else:
        predictions_real = predictions
        targets_real = targets

    # Save predictions, targets, and county IDs
    save_predictions_and_targets(predictions_real, targets_real, county_ids, save_dir)

    print("Predictions and targets generated successfully!")


if __name__ == '__main__':
    main()
