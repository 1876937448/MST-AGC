import os
import sys
import logging
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Add the project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from models.cnn_transformer import CNNTransformerPredictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from utils.data_loader import load_processed_dataset, create_data_loaders
from utils.visualization import plot_predictions_vs_actuals, plot_error_distribution
from matplotlib import font_manager

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Path to Times New Roman font

# Use the font path to set font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the font for plotting to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Resolve issue with negative sign display

def setup_logging(output_dir):
    """Set up logging"""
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

    return logging.getLogger(__name__)


def create_model(config, dataset_info, device):
    """Create and initialize the model"""
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("Missing 'geo_adj' in dataset information!")
        return None

    # Move static feature matrix to device
    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)
    # geo_adj stays on CPU because DGL library does not support CUDA devices
    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    # Choose model type based on configuration
    if config['model']['type'] == 'cnn_transformer':
        model = CNNTransformerPredictor(
            num_counties=len(dataset_info['id_to_idx']),
            annual_feat_dim=dataset_info['feature_dims']['annual'],
            monthly_feat_dim=dataset_info['feature_dims']['monthly'],
            daily_feat_dim=dataset_info['feature_dims']['daily'],
            hidden_dim=config['model']['hidden_dim'],
            cnn_hidden_dims=config['model']['cnn_hidden_dims'],
            transformer_d_model=config['model']['transformer_d_model'],
            transformer_nhead=config['model']['nhead'],
            transformer_num_layers=config['model']['num_encoder_layers'],
            dropout=config['training']['dropout']
        ).to(device)
    else:
        # Default to original model
        model = MultiScaleYieldPredictor(
            num_counties=len(dataset_info['id_to_idx']),
            annual_feat_dim=dataset_info['feature_dims']['annual'],
            monthly_feat_dim=dataset_info['feature_dims']['monthly'],
            daily_feat_dim=dataset_info['feature_dims']['daily'],
            hidden_dim=config['model']['hidden_dim'],
            num_gnn_layers=config['model']['num_gnn_layers'],
            static_feat_matrix=static_feat_matrix,
            geo_adj=geo_adj,
            id_to_idx=dataset_info['id_to_idx'],
            temporal_encoder=config['model']['temporal_encoder'],
            graph_learner=config['model']['graph_learner'],
            fixed_graph=config['model']['fixed_graph'],
            ema_update=config['model']['ema_update'],
            county_adapter=config['model']['county_adapter'],
            gnn_type=config['model']['gnn_type']
        ).to(device)

    return model


def evaluate_model(model, loader, criterion, device, logger, target_scaler, static_feat):
    """Evaluate model performance"""
    model.eval()
    total_loss = 0.0
    total_metrics = MetricsCalculator(target_scaler=target_scaler)
    county_metrics = {}
    all_predictions = []
    all_targets = []
    all_county_ids = []
    valid_batches = 0

    # Check if loader is valid
    if not loader:
        logger.error("Evaluation loader is empty!")
        return float('inf'), {}, {}, [], [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # Skip empty batches
            if not batch:
                continue

            # Move tensor fields to device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Error transferring batch to device: {str(e)}")
                continue

            try:
                # Forward pass
                # Move static_feat to device
                static_feat_device = static_feat.to(device) if torch.is_tensor(static_feat) else torch.tensor(static_feat, dtype=torch.float32).to(device)
                predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                    batch['county_id'], static_feat_device)

                # Calculate loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Collect metrics
                preds_np = predictions.cpu().numpy()
                targets_np = batch['target'].cpu().numpy()
                county_ids_np = batch['county_id'].cpu().numpy().flatten()

                total_metrics.update(preds_np, targets_np)
                all_predictions.extend(preds_np.flatten())
                all_targets.extend(targets_np.flatten())
                all_county_ids.extend(county_ids_np)

                # Collect county metrics
                for i, county_id in enumerate(county_ids_np):
                    if county_id not in county_metrics:
                        county_metrics[county_id] = MetricsCalculator(target_scaler=target_scaler)
                    county_metrics[county_id].update(preds_np[i:i+1], targets_np[i:i+1])

            except Exception as e:
                logger.error(f"Evaluation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid evaluation batches!")
        # Return empty arrays with error flags
        return float('inf'), {}, {}, [], [], []

    # Ensure prediction and target arrays are not empty
    if len(all_predictions) == 0 or len(all_targets) == 0:
        logger.error("Prediction array or target array is empty!")
        return float('inf'), {}, {}, [], [], []

    # Compute average loss
    avg_loss = total_loss / valid_batches
    total_metrics = total_metrics.compute(denormalize=True)

    # Compute county metrics
    county_results = {}
    for county_id, metrics in county_metrics.items():
        county_results[county_id] = metrics.compute(denormalize=True)

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_county_ids = np.array(all_county_ids)

    return avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids


def save_results(config, avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids, target_scaler):
    """Save evaluation results"""
    # Ensure output directory exists
    output_dir = config['system']['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # Text results
    result_path = os.path.join(output_dir, 'evaluation_results.txt')
    with open(result_path, 'w') as f:
        f.write("Evaluation Results Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")

        f.write("\nOverall Evaluation Metrics:\n")
        f.write(f"  Average Loss: {avg_loss:.4f}\n")
        for metric, value in total_metrics.items():
            if not np.isnan(value):
                f.write(f"  {metric.upper()}: {value:.4f}\n")
            else:
                f.write(f"  {metric.upper()}: NaN\n")

        # Write county results
        f.write("\nCounty-wise Evaluation Metrics:\n")
        for county_id in sorted(county_results.keys()):
            metrics = county_results[county_id]
            f.write(f"\nCounty {county_id}:\n")
            for metric in ['rmse', 'r2', 'mae', 'pearson', 'mape']:
                if metric in metrics and not np.isnan(metrics[metric]):
                    f.write(f"    {metric.upper()}: {metrics[metric]:.4f}\n")
                else:
                    f.write(f"    {metric.upper()}: NaN\n")

    # Save overall metrics to JSON
    total_json_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(total_json_path, 'w') as f:
        json.dump(total_metrics, f, indent=4)

    # Save county metrics to JSON
    county_json_path = os.path.join(output_dir, 'county_evaluation_metrics.json')
    converted_county_metrics = {int(county_id): metrics for county_id, metrics in county_results.items()}
    with open(county_json_path, 'w') as f:
        json.dump(converted_county_metrics, f, indent=4)

    # Save predictions and targets
    predictions_path = os.path.join(output_dir, 'predictions.npy')
    targets_path = os.path.join(output_dir, 'targets.npy')
    county_ids_path = os.path.join(output_dir, 'county_ids.npy')

    np.save(predictions_path, np.array(all_predictions))
    np.save(targets_path, np.array(all_targets))
    np.save(county_ids_path, np.array(all_county_ids))

    logging.info(f"Results saved to {result_path}, {total_json_path}, {county_json_path}")
    logging.info(f"Predictions, targets, and county IDs saved to {predictions_path}, {targets_path}, {county_ids_path}")

    # Check if predictions and targets arrays are empty
    if len(all_predictions) == 0 or len(all_targets) == 0:
        logging.warning("Prediction array or target array is empty, skipping visualization")
        return

    # Inverse transform using target_scaler if available
    if target_scaler is not None:
        logging.info("Inverse transforming predictions and targets")
        all_predictions_2d = np.array(all_predictions).reshape(-1, 1)
        all_targets_2d = np.array(all_targets).reshape(-1, 1)

        # Inverse transform
        all_predictions_real = target_scaler.inverse_transform(all_predictions_2d).flatten()
        all_targets_real = target_scaler.inverse_transform(all_targets_2d).flatten()
    else:
        logging.warning("Target scaler not found, using raw predictions and targets")
        all_predictions_real = all_predictions
        all_targets_real = all_targets

    # Generate visualizations
    model_name = 'CNN-Transformer'
    try:
        # Add model name to the prediction vs actual plot title
        r2_value = total_metrics.get('r2', float('nan'))
        plot_predictions_vs_actuals(
            all_predictions_real,
            all_targets_real,
            output_dir,
            r2_value,
            title=model_name  # Only model name, no title displayed above the plot
        )
    except Exception as e:
        logging.error(f"Failed to plot prediction vs actuals: {str(e)}")

    try:
        # Directly plot error distribution
        logging.info("Starting to plot error distribution...")
        error_path = os.path.join(output_dir, f'{model_name}_error_distribution.png')

        # Plot using matplotlib and seaborn
        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")

        # Calculate errors
        errors = np.array(all_predictions_real) - np.array(all_targets_real)

        # Set bins: from -2000 to 2000, with 100 intervals
        bins = np.arange(-2000, 2000 + 100, 100)

        # Plot histogram with more aesthetic style
        n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

        # Add vertical dashed line for zero error
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error')

        # Set title and labels
        plt.title(f'{model_name} error distribution', fontsize=22)
        plt.xlabel('prediction error', fontsize=22)
        plt.ylabel('frequency', fontsize=22)

        # Set x and y axis limits and ticks
        plt.xlim(-2000, 2000)
        plt.xticks(np.arange(-2000, 2001, 500), fontsize=20)
        plt.ylim(0, 14)
        plt.yticks(np.arange(0, 15, 2), fontsize=20)

        # Add gridlines and legend
        plt.grid(axis='y', alpha=0.75)
        plt.legend(fontsize=22)

        # Save the figure
        plt.tight_layout()
        plt.savefig(error_path, dpi=300)
        plt.close()

        logging.info(f"Error distribution plot saved to {error_path}")

        # Print bin statistics for debugging
        logging.info("Error bin statistics:")
        for i in range(len(bins) - 1):
            bin_count = np.sum((errors >= bins[i]) & (errors < bins[i + 1]))
            if bin_count > 0:
                logging.info(f"Error range [{bins[i]}, {bins[i + 1]}): {bin_count} samples")

    except Exception as e:
        logging.error(f"Failed to plot error distribution: {str(e)}")


def main(config):
    # Set random seed
    torch.manual_seed(config['system'].get('seed', 42))
    np.random.seed(config['system'].get('seed', 42))

    # Device configuration
    device = torch.device(f"cuda:{config['system'].get('gpu', 0)}"
                          if torch.cuda.is_available() and config['system'].get('gpu', -1) != -1
                          else "cpu")
    output_dir = config['system']['output_dir']
    logger = setup_logging(output_dir)

    # Log the configuration
    logger.info(f"Evaluation Configuration:")
    for key, value in config.items():
        logger.info(f"{key}: {value}")
    logger.info(f"Using device: {device}")

    # Load dataset
    dataset_path = config.get('data', {}).get('dataset_path', '../../data/processed_data')
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = load_processed_dataset(dataset_path)

    # Log dataset information
    logger.info("Dataset Contents:")
    for key, value in dataset.items():
        if isinstance(value, np.ndarray):
            logger.info(f"  {key}: ndarray, shape: {value.shape}")
        elif torch.is_tensor(value):
            logger.info(f"  {key}: Tensor, shape: {value.shape}")
        else:
            logger.info(f"  {key}: {type(value)}")

    # Ensure geo_adj exists
    if 'geo_adj' not in dataset:
        logger.error("Missing 'geo_adj' in dataset!")
        logger.error(f"Available keys: {list(dataset.keys())}")
        return

    # Check if static_feat_matrix or static_feat exists
    if 'static_feat_matrix' in dataset:
        static_feat = dataset['static_feat_matrix']
    elif 'static_feat' in dataset:
        static_feat = dataset['static_feat']
    else:
        logger.error("Missing 'static_feat_matrix' or 'static_feat' in dataset!")
        logger.error(f"Available keys: {list(dataset.keys())}")
        return

    # Create data loaders
    try:
        if 'id_to_idx' not in dataset:
            logger.error("Missing 'id_to_idx' in dataset!")
            return

        loaders = create_data_loaders(
            dataset_dict=dataset,
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            id_to_idx=dataset['id_to_idx']
        )

        test_loader = loaders['test']

        # Check if test loader is valid
        if len(test_loader.dataset) == 0:
            logger.error("Test dataset is empty!")
            return

    except Exception as e:
        logger.error(f"Error creating data loader: {e}")
        return

    # Create model
    model = create_model(config, dataset, device)

    # Debugging info: Log model type
    logger.info(f"Configured model type: {config['model']['type']}")

    # Load model weights
    default_model_path = os.path.join(config['system']['output_dir'], 'best_model.pth')
    model_path = args.model_path if args.model_path else default_model_path
    logger.info(f"Model weights file path: {model_path}")

    # Check if model weights file exists
    if not os.path.exists(model_path):
        logger.error(f"Model weights file does not exist: {model_path}")
        return

    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        logger.info(f"Successfully loaded checkpoint: {model_path}")
        logger.info(f"Checkpoint keys: {list(checkpoint.keys())}")

        # Check if 'model_state_dict' is in checkpoint
        if 'model_state_dict' not in checkpoint:
            logger.error(f"Checkpoint does not contain 'model_state_dict'")
            return

        # Load model state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Successfully loaded model weights: {model_path}")
    except Exception as e:
        logger.error(f"Error loading model weights: {str(e)}")
        return

    # Loss function
    criterion = torch.nn.HuberLoss()

    # Get target scaler
    target_scaler = dataset.get('target_scaler', None)

    # Evaluate model
    logger.info("Starting model evaluation...")
    avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids = evaluate_model(
            model, test_loader, criterion, device, logger, target_scaler, static_feat
        )

    # Detailed log of total metrics
    logger.info("=" * 50)
    logger.info("Evaluation Results Summary:")
    logger.info(f"Average Loss: {avg_loss:.4f}")

    # Key metrics
    key_metrics = ['rmse', 'r2', 'mae', 'pearson', 'mape']
    missing_metrics = [m for m in key_metrics if m not in total_metrics]

    if missing_metrics:
        logger.warning(f"Warning: Missing metrics {missing_metrics}, please check the metrics calculation process!")

    # Log all available metrics
    for metric, value in total_metrics.items():
        if not np.isnan(value):
            logger.info(f"{metric.upper()}: {value:.4f}")

    # Log county-level metrics
    logger.info("\nCounty Evaluation Metrics:")
    for county_id in sorted(county_results.keys()):
        metrics = county_results[county_id]
        logger.info(f"\nCounty {county_id}:")
        for metric in key_metrics:
            if metric in metrics and not np.isnan(metrics[metric]):
                logger.info(f"    {metric.upper()}: {metrics[metric]:.4f}")
            else:
                logger.info(f"    {metric.upper()}: NaN")

    logger.info("=" * 50)

    # Save evaluation results
    save_results(config, avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids, target_scaler)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate CNN-Transformer Model')
    parser.add_argument('--config', type=str, default=os.path.join(os.path.dirname(__file__), 'config.json'),
                        help='Path to configuration file')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to model weights file, defaults to best_model.pth in the output_dir')
    args = parser.parse_args()

    # Load configuration - pass the config file path
    config = get_config()

    # Load config from command line args or default config path
    config_file = args.config if args.config else os.path.join(os.path.dirname(__file__), 'config.json')
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            json_config = json.load(f)
            for key, value in json_config.items():
                if key in config:
                    config[key].update(value)
                else:
                    config[key] = value
        print(f"Successfully loaded config file: {config_file}")
    else:
        print(f"Config file not found: {config_file}")

    # Update config with model path if provided
    if args.model_path:
        config['system']['model_path'] = args.model_path

    try:
        main(config)
    except Exception as e:
        import traceback
        logging.error("Error during evaluation:")
        traceback.print_exc()
        error_log_path = os.path.join(config['system']['output_dir'], 'evaluation_error.log')
        with open(error_log_path, 'w') as f:
            traceback.print_exc(file=f)
        logging.error(f"Error details saved to {error_log_path}")
