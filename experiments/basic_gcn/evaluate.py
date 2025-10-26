import os
import sys
import time
import logging
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.basic_gcn import BasicGCNSpatioTemporalPredictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from utils.data_loader import create_data_loaders, load_processed_dataset
from utils.visualization import plot_predictions_vs_actuals, plot_error_distribution
from matplotlib import font_manager

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Path to Times New Roman font

# Use the font path to set the font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the font for the plot to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Fix for displaying minus signs


def setup_logging(output_dir):
    """Setup logging"""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'evaluation.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    return logger


def create_model(config, dataset_info, device):
    """Create and initialize model"""
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("geo_adj is missing from the dataset info!")
        return None

    # Move the static feature matrix to the device
    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)
    # Keep geo_adj on CPU because PyG library requires it when handling graphs
    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    # Create the Basic GCN model
    model = BasicGCNSpatioTemporalPredictor(
        num_counties=len(dataset_info['id_to_idx']),
        annual_feat_dim=dataset_info['feature_dims']['annual'],
        monthly_feat_dim=dataset_info['feature_dims']['monthly'],
        daily_feat_dim=dataset_info['feature_dims']['daily'],
        hidden_dim=config['model']['hidden_dim'],
        num_gnn_layers=config['model']['num_gnn_layers'],
        static_feat_matrix=static_feat_matrix,
        geo_adj=geo_adj
    ).to(device)

    # Model device check
    model_device = next(model.parameters()).device
    logging.info(f"Model loaded to device: {model_device}")

    return model


def evaluate_model(model, loader, device, logger, target_scaler):
    """Evaluate model performance"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_county_ids = []
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    county_metrics = {}
    valid_batches = 0

    # Check if loader is valid
    if not loader:
        logger.error("Evaluation loader is empty!")
        return {}, [], [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # Skip empty batches
            if not batch:
                continue

            # Move all tensor fields to the device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Batch device transfer error: {str(e)}")
                continue

            try:
                # Forward pass
                predictions = model(
                    batch['hist_annual'],
                    batch['hist_monthly'],
                    batch['current_daily'],
                    batch['county_id']
                )

                # Collect predictions and targets
                preds_np = predictions.cpu().numpy()
                targets_np = batch['target'].cpu().numpy()
                county_ids_np = batch['county_id'].cpu().numpy()

                all_predictions.append(preds_np)
                all_targets.append(targets_np)
                all_county_ids.append(county_ids_np)

                # Update metrics calculator
                metrics_calculator.update(preds_np, targets_np)
                valid_batches += 1

                # Update county metrics
                county_ids_flat = county_ids_np.flatten()
                for i, county_id in enumerate(county_ids_flat):
                    if county_id not in county_metrics:
                        county_metrics[county_id] = MetricsCalculator(target_scaler=target_scaler)
                    county_metrics[county_id].update(preds_np[i:i + 1], targets_np[i:i + 1])

            except Exception as e:
                logger.error(f"Evaluation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid evaluation batches!")
        return {}, [], [], []

    # Compute metrics
    metrics = metrics_calculator.compute(denormalize=True)

    # Compute county metrics
    county_results = {}
    for county_id, calc in county_metrics.items():
        # Convert NumPy int64 to Python int
        county_results[int(county_id)] = calc.compute(denormalize=True)

    # Concatenate all batches' results
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_county_ids = np.concatenate(all_county_ids, axis=0)

    logger.info(f"Evaluation complete, average MSE: {metrics['mse']:.4f}")
    logger.info(f"Evaluation metrics: RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}, MAE={metrics['mae']:.4f}")

    return metrics, county_results, all_predictions, all_targets, all_county_ids


def save_results(config, metrics, county_results, predictions, targets, county_ids, output_dir, dataset_info, logger,
                 target_scaler):
    """Save evaluation results"""
    # Save metrics
    metrics_path = os.path.join(output_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Evaluation metrics saved to {metrics_path}")

    # Save county metrics
    county_metrics_path = os.path.join(output_dir, 'county_test_metrics.json')
    with open(county_metrics_path, 'w') as f:
        json.dump(county_results, f, indent=4)
    logger.info(f"County evaluation metrics saved to {county_metrics_path}")

    # Save predictions and targets
    predictions_path = os.path.join(output_dir, 'predictions.npy')
    targets_path = os.path.join(output_dir, 'targets.npy')
    county_ids_path = os.path.join(output_dir, 'county_ids.npy')

    np.save(predictions_path, np.array(predictions))
    np.save(targets_path, np.array(targets))
    np.save(county_ids_path, np.array(county_ids))

    logger.info(f"Predictions, targets, and county IDs saved to {predictions_path}, {targets_path}, {county_ids_path}")

    # Save results text
    results_path = os.path.join(output_dir, 'results.txt')
    with open(results_path, 'w') as f:
        f.write("Evaluation results:\n")
        f.write(f"  Average MSE: {metrics['mse']:.4f}\n")
        f.write(f"  RMSE: {metrics['rmse']:.4f}\n")
        f.write(f"  R2: {metrics['r2']:.4f}\n")
        f.write(f"  MAE: {metrics['mae']:.4f}\n")
        if 'mape' in metrics:
            f.write(f"  MAPE: {metrics['mape']:.4f}\n")
        f.write("\nCounty evaluation metrics:\n")
        for county_id in sorted(county_results.keys()):
            county_metrics = county_results[county_id]
            f.write(f"\nCounty {county_id}:\n")
            f.write(f"    Average MSE: {county_metrics['mse']:.4f}\n")
            f.write(f"    RMSE: {county_metrics['rmse']:.4f}\n")
            f.write(f"    R2: {county_metrics['r2']:.4f}\n")
            f.write(f"    MAE: {county_metrics['mae']:.4f}\n")
            if 'mape' in county_metrics:
                f.write(f"    MAPE: {county_metrics['mape']:.4f}\n")

    # Denormalize predictions and targets
    logger.info("Denormalizing predictions and targets...")
    if target_scaler is not None:
        # Assuming target_scaler has an inverse_transform method
        predictions_denorm = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        targets_denorm = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()
        logger.info(f"Denormalized predictions range: [{np.min(predictions)}, {np.max(predictions)}]")
        logger.info(f"Denormalized targets range: [{np.min(targets)}, {np.max(targets)}]")

        # Save denormalized predictions and targets
        predictions_denorm_path = os.path.join(output_dir, 'predictions_denorm.npy')
        targets_denorm_path = os.path.join(output_dir, 'targets_denorm.npy')
        np.save(predictions_denorm_path, predictions_denorm)
        np.save(targets_denorm_path, targets_denorm)
        logger.info(
            f"Denormalized predictions and targets saved to {predictions_denorm_path} and {targets_denorm_path}")
    else:
        predictions_denorm = predictions
        targets_denorm = targets
        logger.warning("No target_scaler found, using raw values for plotting")

    # Try to plot predictions vs actual values
    try:
        logger.info("Starting to plot predictions vs actuals...")
        model_name = 'GCN'
        plot_predictions_vs_actuals(
            predictions_denorm,
            targets_denorm,
            output_dir,
            metrics['r2'],
            title=model_name,
            filename=f'{model_name}_predictions_vs_actuals.png'
        )
        logger.info(
            f"Predictions vs actuals plot saved to {os.path.join(output_dir, f'{model_name}_predictions_vs_actuals.png')}")
    except Exception as e:
        logger.error(f"Failed to plot predictions vs actuals: {str(e)}")
        import traceback
        logger.error(f"Error stack: {traceback.format_exc()}")

    # Try to plot error distribution
    try:
        logger.info("Starting to plot error distribution...")
        model_name = 'GCN'
        error_path = os.path.join(output_dir, f'{model_name}_error_distribution.png')
        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")

        errors = predictions_denorm - targets_denorm

        bins = np.arange(-2000, 2000 + 100, 100)
        n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error')

        plt.title(f'{model_name} error distribution', fontsize=22)
        plt.xlabel('prediction error', fontsize=22)
        plt.ylabel('frequency', fontsize=22)

        plt.xlim(-2000, 2000)
        plt.xticks(np.arange(-2000, 2001, 500), fontsize=20)

        plt.ylim(0, 14)
        plt.yticks(np.arange(0, 15, 2), fontsize=20)

        plt.grid(axis='y', alpha=0.75)

        plt.legend(fontsize=22)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{model_name}_error_distribution.png'), dpi=300)
        plt.close()

        logger.info(
            f"Error distribution plot saved to {os.path.join(output_dir, f'{model_name}_error_distribution.png')}")

        logger.info("Error bin statistics:")
        for i in range(len(bins) - 1):
            bin_count = np.sum((errors >= bins[i]) & (errors < bins[i + 1]))
            if bin_count > 0:
                logger.info(f"Error range [{bins[i]}, {bins[i + 1]}): {bin_count} samples")

    except Exception as e:
        logger.error(f"Failed to plot error distribution: {str(e)}")
        import traceback
        logger.error(f"Error stack: {traceback.format_exc()}")


def main(config):
    # Set random seed
    torch.manual_seed(config['system']['seed'])
    np.random.seed(config['system']['seed'])

    # Device configuration
    device = torch.device(f"cuda:{config['system']['gpu']}"
                          if torch.cuda.is_available() and config['system']['gpu'] != -1
                          else "cpu")
    logger = setup_logging(config['system']['output_dir'])

    # Log configuration
    logger.info("Starting evaluation...")
    logger.info(f"Model type: {config['model']['type']}")
    for key, value in config.items():
        logger.info(f"{key}: {value}")

    # Load dataset
    dataset_path = config.get('data', {}).get('dataset_path', '../../data/processed_data')
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = load_processed_dataset(dataset_path)

    # Log device info
    logger.info(f"Model will use device: {device}")

    # Log dataset details
    logger.info("\nDataset details:")
    for key, value in dataset.items():
        if isinstance(value, np.ndarray):
            logger.info(f"  {key}: ndarray, shape: {value.shape}, type: {value.dtype}")
        elif torch.is_tensor(value):
            logger.info(f"  {key}: Tensor, shape: {value.shape}, type: {value.dtype}")
        elif isinstance(value, list):
            logger.info(f"  {key}: list, length: {len(value)}")
        else:
            logger.info(f"  {key}: {type(value)}")

    # Ensure geo_adj exists
    if 'geo_adj' not in dataset:
        logger.error("Missing 'geo_adj' key in dataset!")
        logger.error(f"Available keys: {list(dataset.keys())}")
        return

    # Create data loaders
    try:
        loaders = create_data_loaders(
            dataset_dict=dataset,
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            id_to_idx=dataset['id_to_idx']
        )

        test_loader = loaders['test']

        # Check if the data loader is valid
        if len(test_loader.dataset) == 0:
            logger.error("Test dataset is empty!")
            return

    except Exception as e:
        logger.error(f"Error creating data loader: {e}")
        return

    # Initialize model
    model = create_model(config, dataset, device)
    if model is None:
        logger.error("Model creation failed!")
        return

    # Load model weights
    model_path = os.path.abspath(os.path.join(project_root, 'results', 'exp_basic_gcn', 'adjusted_model.pth'))
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path), strict=False)
            logger.info(f"Loaded model weights from: {model_path}")
            logger.info("Using strict=False to adapt to different feature dimensions")
        except Exception as e:
            logger.error(f"Failed to load model weights: {str(e)}")
            return
    else:
        logger.error(f"Model weights file does not exist: {model_path}")
        return

    # Evaluate model
    logger.info("Starting model evaluation...")
    metrics, county_results, predictions, targets, county_ids = evaluate_model(
        model, test_loader, device, logger, dataset.get('target_scaler')
    )

    if not metrics:
        logger.error("Evaluation failed, no metrics obtained!")
        return

    # Save results
    output_dir = os.path.abspath(os.path.join(project_root, 'results', 'exp_basic_gcn'))
    save_results(config, metrics, county_results, predictions, targets, county_ids, output_dir, dataset, logger,
                 dataset.get('target_scaler'))

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    # Get configuration and ensure loading the config.json under basic_gcn directory
    import sys
    import os

    config_file_path = os.path.join(os.path.dirname(__file__), 'config.json')
    sys.argv.extend(['--config', config_file_path])
    config = get_config()
    main(config)
