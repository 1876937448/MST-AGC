import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from matplotlib import font_manager

# Add the project root directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../../'))
sys.path.append(project_root)
print(f"Project root: {project_root}")
print(f"Python path: {sys.path}")

from models.predictor import MultiScaleYieldPredictor
from utils.data_loader import create_data_loaders
from utils.visualization import plot_predictions_vs_actuals
from utils.metrics import MetricsCalculator

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Times New Roman font path

# Use the font path to set font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the plot font to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Solve the issue of negative sign display

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def create_model(config, dataset_dict):
    model_params = config['model']

    # Get necessary information from dataset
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

    model = MultiScaleYieldPredictor(
        num_counties=num_counties,
        annual_feat_dim=annual_feat_dim,
        monthly_feat_dim=monthly_feat_dim,
        daily_feat_dim=daily_feat_dim,
        hidden_dim=model_params['hidden_dim'],
        num_gnn_layers=model_params['num_gnn_layers'],
        static_feat_matrix=static_feat_matrix,
        geo_adj=geo_adj,
        id_to_idx=id_to_idx,
        temporal_encoder=model_params['temporal_encoder'],
        graph_learner=model_params['graph_learner'],
        fixed_graph=model_params['fixed_graph'],
        ema_update=model_params['ema_update'],
        county_adapter=model_params['county_adapter'],
        gnn_type=model_params['gnn_type']
    )

    return model


def evaluate_model(model, test_loader, device, target_scaler=None):
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in test_loader:
            # Move data to device
            hist_annual = batch['hist_annual'].to(device)
            hist_monthly = batch['hist_monthly'].to(device)
            current_daily = batch['current_daily'].to(device)
            county_ids = batch['county_id'].to(device)
            target = batch['target'].to(device)

            # Model forward pass
            output = model(hist_annual, hist_monthly, current_daily, county_ids)

            # Collect predictions and target values
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    # Combine all batch results
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # Use MetricsCalculator to compute evaluation metrics
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    metrics_calculator.update(all_predictions, all_targets)
    metrics = metrics_calculator.compute(denormalize=True)

    mae = metrics['mae']
    rmse = metrics['rmse']
    r2 = metrics['r2']

    print(f"Evaluation metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
    print(f"Other metrics: Pearson correlation: {metrics['pearson']:.4f}, MAPE: {metrics['mape']:.2f}%")

    return all_predictions, all_targets, r2


def plot_error_distribution(predictions, targets, save_path, model_name="MST-AGC"):
    errors = predictions - targets

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # Set histogram bin intervals to 100
    bins = np.arange(-2000, 2001, 100)  # Error range from -2000 to 2000, with 100 intervals

    # Plot histogram with more attractive styling
    n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

    # Set x-axis range from -2000 to 2000, with 500 interval
    plt.xlim(-2000, 2000)
    plt.xticks(np.arange(-2000, 2001, 500))

    # Set y-axis range from 0 to 14, with 2 interval
    plt.ylim(0, 14)
    plt.yticks(np.arange(0, 15, 2))

    # Add vertical dashed line at x=0
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error')

    # Set title and labels
    plt.title(f'{model_name} error distribution', fontsize=22)
    plt.xlabel('prediction error', fontsize=22)
    plt.ylabel('frequency', fontsize=22)

    # Add grid lines for better readability
    plt.grid(axis='y', alpha=0.75)

    # Add legend with modified font size
    plt.legend(fontsize=22)

    # Set axis tick font size
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # Save image
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_error_distribution.png'), dpi=300)
    plt.close()

    print(f"Error distribution plot saved to {os.path.join(save_path, f'{model_name}_error_distribution.png')}")


def save_results_to_csv(predictions, targets, county_ids, save_dir, model_name="MST-AGC"):
    """
    Save predictions, actual values, and county IDs as a CSV file

    Parameters:
        predictions: Array of predicted values
        targets: Array of actual values
        county_ids: Array of county IDs
        save_dir: Directory path to save the file
        model_name: Model name for the filename
    """
    # Ensure correct shape of arrays
    if len(predictions.shape) > 1:
        predictions = predictions.flatten()
    if len(targets.shape) > 1:
        targets = targets.flatten()
    if len(county_ids.shape) > 1:
        county_ids = county_ids.flatten()

    # Create DataFrame
    data_dict = {
        'County_ID': county_ids,
        'Actual_Yield': targets,
        'Predicted_Yield': predictions,
        'Residual': predictions - targets
    }

    df = pd.DataFrame(data_dict)

    # Save as CSV file
    csv_path = os.path.join(save_dir, f'{model_name}_results.csv')
    df.to_csv(csv_path, index=False)

    print(f"Results saved to CSV: {csv_path}")

    # Also save individual arrays as CSV
    # Save actual values
    targets_df = pd.DataFrame({'Actual_Yield': targets})
    targets_df.to_csv(os.path.join(save_dir, 'targets.csv'), index=False)
    print("Targets saved to CSV")

    # Save predicted values
    predictions_df = pd.DataFrame({'Predicted_Yield': predictions})
    predictions_df.to_csv(os.path.join(save_dir, 'predictions.csv'), index=False)
    print("Predictions saved to CSV")

    # Save county IDs
    county_ids_df = pd.DataFrame({'County_ID': county_ids})
    county_ids_df.to_csv(os.path.join(save_dir, 'county_ids.csv'), index=False)
    print("County IDs saved to CSV")


def main():
    # Configuration path - using current directory's config file
    config_path = os.path.join(current_dir, 'config.json')
    model_path = os.path.join(current_dir, 'best_model.pth')
    save_dir = current_dir
    model_name = 'MST-AGC'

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
    # Try to extract model state dict from checkpoint
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f"Model weights loaded from: {model_path}")

    # Create data loader
    data_loaders = create_data_loaders(dataset_dict, config['training']['batch_size'], id_to_idx=dataset_dict['id_to_idx'])
    test_loader = data_loaders['test']
    print(f"Test dataset size: {len(test_loader.dataset)}")
    print(f"Test dataset size: {len(dataset_dict['test'])}")

    # Evaluate the model
    target_scaler = dataset_dict['target_scaler']
    predictions, targets, r2_value = evaluate_model(model, test_loader, device, target_scaler=target_scaler)

    # Reverse transform using target_scaler to get values in original scale
    predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

    # Debugging information to check if reverse transformation is correct
    print(f"target_scaler mean: {target_scaler.mean_}")
    print(f"target_scaler scale: {target_scaler.scale_}")
    print(f"After inverse transform, predicted values range: [{np.min(predictions_real):.2f}, {np.max(predictions_real):.2f}]")
    print(f"After inverse transform, actual values range: [{np.min(targets_real):.2f}, {np.max(targets_real):.2f}]")

    # Define save directory
    save_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Image save directory: {save_dir}")

    # Plot predictions vs actual values
    plot_predictions_vs_actuals(
        predictions_real,
        targets_real,
        save_dir,
        r2=r2_value,
        title=model_name,  # Only use model name, not show title on top
        filename=f'{model_name}_predictions_vs_actuals.png'
    )

    # Plot error distribution using reverse transformed data to display in original units
    plot_error_distribution(predictions_real, targets_real, save_dir, model_name=model_name)

    # Load existing npy file and save as CSV format
    try:
        # Load county_ids.npy file
        county_ids_path = os.path.join(save_dir, 'county_ids.npy')
        if os.path.exists(county_ids_path):
            county_ids = np.load(county_ids_path)
            # Save results as CSV
            save_results_to_csv(predictions_real, targets_real, county_ids, save_dir, model_name=model_name)
        else:
            print(f"Warning: {county_ids_path} file not found. Cannot save complete CSV results.")
            # If no county_ids, create a simple index as replacement
            county_ids = np.arange(len(predictions_real))
            save_results_to_csv(predictions_real, targets_real, county_ids, save_dir, model_name=model_name)
    except Exception as e:
        print(f"Error saving results to CSV: {e}")

    print("Evaluation completed, plots have been saved.")


if __name__ == '__main__':
    main()
