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

# Add the project root directory to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../../'))
sys.path.append(project_root)
print(f"Project root directory: {project_root}")
print(f"Python path: {sys.path}")

from models.predictor import MultiScaleYieldPredictor
from utils.data_loader import create_data_loaders
from utils.visualization import plot_predictions_vs_actuals
from utils.metrics import MetricsCalculator

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Path to Times New Roman font

# Use the font path to set the font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the plotting font to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Solve the negative sign display issue


def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def create_model(config, dataset_dict):
    model_params = config['model']

    # Print model configuration information
    print(f"Model configuration:")
    print(f"  temporal_encoder: {model_params['temporal_encoder']}")
    print(f"  graph_learner: {model_params['graph_learner']}")
    print(f"  fixed_graph: {model_params['fixed_graph']}")
    print(f"  num_gnn_layers: {model_params['num_gnn_layers']}")
    print(f"  gnn_type: {model_params['gnn_type']}")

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

    # Check if graph learner and GNN are used
    if model_params['graph_learner'] is False and model_params['num_gnn_layers'] == 0:
        print("Graph learner and GNN are disabled, using simplified model")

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

    # Print model component usage
    print(f"\nModel component usage:")
    print(f"  use_temporal_encoder: {model.temporal_encoder is not 'none'}")
    print(f"  use_graph_learner: {getattr(model, 'graph_learner', False)}")
    print(f"  fixed_graph: {getattr(model, 'fixed_graph', False)}")
    print(f"  ema_update: {getattr(model, 'ema_update', False)}")
    print(f"  num_gnn_layers: {getattr(model, 'num_gnn_layers', 0)}")
    print(f"  gnn_type: {getattr(model, 'gnn_type', 'none')}")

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

            # Collect predictions and targets
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    # Merge results from all batches
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # Use MetricsCalculator to calculate evaluation metrics (denormalized data)
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    metrics_calculator.update(all_predictions, all_targets)

    # Print debugging information, confirm if denormalization was applied correctly
    print(f"Is target_scaler present: {target_scaler is not None}")
    if target_scaler is not None:
        print(f"target_scaler mean: {target_scaler.mean_}")
        print(f"target_scaler scale: {target_scaler.scale_}")

    # Calculate metrics before and after denormalization for comparison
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

    print(f"Evaluation metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
    print(
        f"Other metrics: Pearson correlation: {metrics['pearson']:.4f}, MAPE: {metrics['mape']:.2f}%" if 'pearson' in metrics and 'mape' in metrics else "Other metrics: Pearson correlation: N/A, MAPE: N/A%")

    return all_predictions, all_targets, metrics_denorm


def save_results(metrics, config, save_path, model_name="Model"):
    # Create result string
    results_str = "Training Results Summary\n"
    results_str += "==================================================\n\n"

    # Add configuration information
    results_str += "Configuration:\n"
    for section, settings in config.items():
        results_str += f"  {section}: {settings}\n"
    results_str += "\n"

    # Add training metrics (if any)
    results_str += "Training Metrics:\n"
    results_str += "  Final training loss: N/A\n"
    results_str += "  Final validation loss: N/A\n\n"

    # Add test metrics
    results_str += "Total test metrics (after denormalization):\n"
    results_str += f"  MSE: {metrics.get('mse', 0):.4f}\n"
    results_str += f"  RMSE: {metrics.get('rmse', 0):.4f}\n"
    results_str += f"  MAE: {metrics.get('mae', 0):.4f}\n"
    results_str += f"  R2: {metrics.get('r2', 0):.4f}\n"
    results_str += f"  PEARSON: {metrics.get('pearson', 0):.4f}\n"
    results_str += f"  MAPE: {metrics.get('mape', 0):.4f}%\n"
    results_str += f"  MAX_PRED: {metrics.get('max_pred', 0):.4f}\n"
    results_str += f"  MIN_PRED: {metrics.get('min_pred', 0):.4f}\n"
    results_str += f"  MEDIAN_PRED: {metrics.get('median_pred', 0):.4f}\n"
    results_str += f"  STD_PRED: {metrics.get('std_pred', 0):.4f}\n"
    results_str += f"  MAX_TARGET: {metrics.get('max_target', 0):.4f}\n"
    results_str += f"  MIN_TARGET: {metrics.get('min_target', 0):.4f}\n"
    results_str += f"  MEDIAN_TARGET: {metrics.get('median_target', 0):.4f}\n"
    results_str += f"  STD_TARGET: {metrics.get('std_target', 0):.4f}\n"
    results_str += f"  NUM_SAMPLES: {metrics.get('num_samples', 0):.4f}\n"
    results_str += f"  AE_10: {metrics.get('ae_10', 0):.4f}\n"
    results_str += f"  AE_25: {metrics.get('ae_25', 0):.4f}\n"
    results_str += f"  AE_50: {metrics.get('ae_50', 0):.4f}\n"
    results_str += f"  AE_75: {metrics.get('ae_75', 0):.4f}\n"
    results_str += f"  AE_90: {metrics.get('ae_90', 0):.4f}\n\n"

    # Add county test metrics (simplified, can be added based on need)
    results_str += "County Test Metrics:\n\n"
    # In practice, metrics for each county can be added here
    results_str += "(County metrics omitted, can be added based on needs)\n"

    # Save results to file
    with open(os.path.join(save_path, 'results.txt'), 'w') as f:
        f.write(results_str)
    print(f"Results saved to {os.path.join(save_path, 'results.txt')}")


def plot_error_distribution(predictions, targets, save_path, model_name="MTE"):
    errors = predictions - targets

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")

    # Set the histogram bin width to 100
    bins = np.arange(-2000, 2001, 100)  # Error range from -2000 to 2000, each bin is 100 units wide

    # Plot the histogram with a more aesthetic style
    n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

    # Set x-axis range from -2000 to 2000, with ticks every 500
    plt.xlim(-2000, 2000)
    plt.xticks(np.arange(-2000, 2001, 500))

    # Set y-axis range from 0 to 14, with ticks every 2
    plt.ylim(0, 14)
    plt.yticks(np.arange(0, 15, 2))

    # Add a vertical dashed line at zero error
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error')

    # Set title and labels
    plt.title(f'{model_name} error distribution', fontsize=22)
    plt.xlabel('prediction error', fontsize=22)
    plt.ylabel('frequency', fontsize=22)

    # Add grid lines for better readability
    plt.grid(axis='y', alpha=0.75)

    # Add legend (with adjusted font size)
    plt.legend(fontsize=22)

    # Adjust font size for axis ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # Save the image
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'{model_name}_error_distribution.png'), dpi=300)
    plt.close()

    print(f"Error distribution plot saved to {os.path.join(save_path, f'{model_name}_error_distribution.png')}")


def main():
    # Configuration paths
    config_path = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_gnn_and_graph_learner/config.json'
    model_path = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_gnn_and_graph_learner/best_model.pth'
    save_dir = 'E:/pythonproject/MST-AGC/results/exp_simplified_encoder/ablation/no_gnn_and_graph_learner'
    model_name = 'MTE'  # Use a shorter name to avoid conflicts with existing directories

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
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Filter out keys not present in the current model
    model_state_dict = model.state_dict()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict}

    # Find layers with mismatched dimensions
    mismatch_keys = []
    for k, v in filtered_state_dict.items():
        if model_state_dict[k].shape != v.shape:
            mismatch_keys.append(k)
            print(
                f"Warning: Skipping layer with mismatched dimensions {k}: Model shape {model_state_dict[k].shape}, checkpoint shape {v.shape}")

    # Remove layers with mismatched dimensions from the filtered state dict
    for k in mismatch_keys:
        del filtered_state_dict[k]

    # Load the filtered state dict
    model.load_state_dict(filtered_state_dict, strict=False)
    print(f"Model weights loaded from: {model_path}")
    print(f"Successfully loaded layers: {len(filtered_state_dict)}/{len(model_state_dict)}")

    # Create data loaders
    data_loaders = create_data_loaders(dataset_dict, config['training']['batch_size'],
                                       id_to_idx=dataset_dict['id_to_idx'])
    test_loader = data_loaders['test']
    print(f"Test set size: {len(test_loader.dataset)}")
    print(f"Test set size: {len(dataset_dict['test'])} if 'test' in dataset_dict else 'N/A'")

    # Evaluate the model (pass target_scaler for denormalization)
    predictions, targets, metrics_denorm = evaluate_model(model, test_loader, device, dataset_dict['target_scaler'])

    # Perform inverse transformation using target_scaler to get real scale values
    target_scaler = dataset_dict['target_scaler']
    predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

    # Plot predictions vs actual values
    filename = f'{model_name}_predictions_vs_actuals.png'
    # Get R² value from metrics_denorm
    r2_value = metrics_denorm.get('r2', 0)
    plot_predictions_vs_actuals(
        predictions_real,
        targets_real,
        save_dir,
        r2_value,
        title=model_name,  # Pass model name to ensure correct name in legend
        filename=filename
    )

    # Plot error distribution (using denormalized data)
    plot_error_distribution(predictions_real, targets_real, save_dir, model_name=model_name)

    # Prepare the metrics data to save
    metrics = {
        'mse': metrics_denorm.get('mse', 0),
        'rmse': metrics_denorm.get('rmse', 0),
        'mae': metrics_denorm.get('mae', 0),
        'r2': metrics_denorm.get('r2', 0),
        'pearson': metrics_denorm.get('pearson', 0),
        'mape': metrics_denorm.get('mape', 0),
        'max_pred': predictions_real.max(),
        'min_pred': predictions_real.min(),
        'median_pred': np.median(predictions_real),
        'std_pred': predictions_real.std(),
        'max_target': targets_real.max(),
        'min_target': targets_real.min(),
        'median_target': np.median(targets_real),
        'std_target': targets_real.std(),
        'num_samples': len(predictions_real),
        'ae_10': np.percentile(np.abs(predictions_real - targets_real), 10),
        'ae_25': np.percentile(np.abs(predictions_real - targets_real), 25),
        'ae_50': np.percentile(np.abs(predictions_real - targets_real), 50),
        'ae_75': np.percentile(np.abs(predictions_real - targets_real), 75),
        'ae_90': np.percentile(np.abs(predictions_real - targets_real), 90),
    }

    # Save results to results.txt
    save_results(metrics, config, save_dir, model_name=model_name)

    print("Evaluation complete, charts and results saved.")


if __name__ == '__main__':
    main()
