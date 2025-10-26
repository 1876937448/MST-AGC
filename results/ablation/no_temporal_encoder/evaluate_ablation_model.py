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

# Add project root directory to Python path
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
font_path = "C:/Windows/Fonts/times.ttf"  # Path to Times New Roman font

# Use font path to set font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the font for plotting to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Solve issue with negative signs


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

    # Print model configuration
    print("Model Configuration:")
    print(f"  temporal_encoder: {model_params['temporal_encoder']}")
    print(f"  graph_learner: {model_params['graph_learner']}")
    print(f"  fixed_graph: {model_params['fixed_graph']}")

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


def evaluate_model(model, test_loader, device, target_scaler):
    model.eval()
    all_predictions = []
    all_targets = []

    # Log model components usage
    print("\nModel components usage:")
    print(f"  Using temporal encoder: {model.use_temporal_encoder}")
    print(f"  Using graph learner: {model.use_graph_learner}")
    print(f"  Using fixed graph: {model.fixed_graph}")
    print(f"  Using EMA update: {model.ema_update}")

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

            # Collect predictions and targets
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    # Concatenate results from all batches
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # Use MetricsCalculator to calculate evaluation metrics (with denormalized data)
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    metrics_calculator.update(all_predictions, all_targets)

    # Print debug info to ensure correct inverse normalization
    print(f"Does target_scaler exist: {target_scaler is not None}")
    if target_scaler is not None:
        print(f"target_scaler mean: {target_scaler.mean_}")
        print(f"target_scaler scale: {target_scaler.scale_}")

    # Compute metrics with and without denormalization for comparison
    metrics_denorm = metrics_calculator.compute(denormalize=True)
    metrics_norm = metrics_calculator.compute(denormalize=False)

    print("\nMetrics before denormalization:")
    print(f"MAE: {metrics_norm['mae']:.4f}, RMSE: {metrics_norm['rmse']:.4f}, R²: {metrics_norm['r2']:.4f}")
    print("Metrics after denormalization:")
    print(f"MAE: {metrics_denorm['mae']:.4f}, RMSE: {metrics_denorm['rmse']:.4f}, R²: {metrics_denorm['r2']:.4f}")

    metrics = metrics_denorm

    mae = metrics['mae']
    rmse = metrics['rmse']
    r2 = metrics['r2']

    print(f"Evaluation Metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
    print(f"Other metrics: Pearson Correlation: {metrics['pearson']:.4f}, MAPE: {metrics['mape']:.2f}%")

    return all_predictions, all_targets


def plot_error_distribution(predictions, targets, save_path, model_name="AGL+GCN"):
    errors = predictions - targets

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # Set histogram bins to 100 intervals
    bins = np.arange(-2000, 2001, 100)  # Error range from -2000 to 2000, with intervals of 100

    # Plot the histogram with a more aesthetic style
    n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

    # Set x-axis range from -2000 to 2000, with ticks every 500 units
    plt.xlim(-2000, 2000)
    plt.xticks(np.arange(-2000, 2001, 500))

    # Set y-axis range from 0 to 14, with ticks every 2 units
    plt.ylim(0, 14)
    plt.yticks(np.arange(0, 15, 2))

    # Add a vertical dashed line at zero error
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error')

    # Set title and labels
    plt.title(f'{model_name} error distribution', fontsize=22)
    plt.xlabel('Prediction error', fontsize=22)
    plt.ylabel('Frequency', fontsize=22)

    # Add grid lines for better readability
    plt.grid(axis='y', alpha=0.75)

    # Add legend with adjusted font size
    plt.legend(fontsize=22)

    # Set axis tick font sizes
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # Save the plot
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_error_distribution.png'), dpi=300)
    plt.close()

    print(f"Error distribution plot saved to {os.path.join(save_path, f'{model_name}_error_distribution.png')}")


def save_results(config, test_metrics, save_dir):
    """Save evaluation results to results.txt"""
    # Ensure the output directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Text results
    result_path = os.path.join(save_dir, 'results.txt')

    # Read existing configuration part
    config_content = []
    if os.path.exists(result_path):
        with open(result_path, 'r') as f:
            lines = f.readlines()
            config_end = 0
            for i, line in enumerate(lines):
                config_content.append(line)
                if line.startswith('logging:'):
                    config_end = i + 1
                    break
            # Keep only the configuration part
            config_content = lines[:config_end]

    with open(result_path, 'w') as f:
        if config_content:
            f.writelines(config_content)
        else:
            f.write("Training Results Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Configuration:\n")
            for key, value in config.items():
                f.write(f"  {key}: {value}\n")

        f.write("\nTotal Test Metrics (after denormalization):\n")
        for metric, value in test_metrics.items():
            if not np.isnan(value):
                f.write(f"  {metric.upper()}: {value:.4f}\n")
            else:
                f.write(f"  {metric.upper()}: NaN\n")

    print(f"Results saved to {result_path}")


def main():
    # Configuration paths
    config_path = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_temporal_encoder/config.json'
    model_path = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_temporal_encoder/best_model.pth'
    save_dir = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_temporal_encoder'
    model_name = 'AGL+GCN'  # Use a name that does not conflict with existing directories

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
    print(f"Test set size (from dataset_dict): {len(dataset_dict['test'])}")

    # Evaluate the model (pass target_scaler for denormalization)
    predictions, targets = evaluate_model(model, test_loader, device, dataset_dict['target_scaler'])

    # Use target_scaler to inverse transform and get values in the original scale
    target_scaler = dataset_dict['target_scaler']
    predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

    # Calculate denormalized metrics
    metrics_calculator = MetricsCalculator(target_scaler=dataset_dict['target_scaler'])
    metrics_calculator.update(predictions, targets)
    metrics_denorm = metrics_calculator.compute(denormalize=True)

    # Plot predictions vs actual values
    plot_predictions_vs_actuals(
        predictions_real,
        targets_real,
        save_dir,
        metrics_denorm['r2'],
        title=model_name,  # Only use the model name, no title on top of the plot
        filename=f'{model_name}_predictions_vs_actuals.png'
    )

    # Plot error distribution using denormalized data
    plot_error_distribution(predictions_real, targets_real, save_dir, model_name=f'{model_name}')

    # Save results to results.txt
    save_results(config, metrics_denorm, save_dir)

    print("Evaluation complete, plots and results saved.")


if __name__ == '__main__':
    main()