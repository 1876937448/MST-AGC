import os
import sys
import logging

# Set log level before importing matplotlib
logging.basicConfig(level=logging.INFO)
logging.getLogger('matplotlib').setLevel(logging.ERROR)
logging.getLogger('matplotlib').propagate = False

import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from models.cnn_transformer import CNNTransformerPredictor
from models.am_cnn_lstm import AM_CNN_LSTM_Predictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from utils.data_loader import load_processed_dataset, create_data_loaders
from utils.visualization import plot_predictions_vs_actuals, visualize_adjacency_matrix, plot_error_distribution
from matplotlib import font_manager

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Path to Times New Roman font

# Set the font using the font path
font_prop = font_manager.FontProperties(fname=font_path)

# Set plot font to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Fix the issue with negative signs

def setup_logging(output_dir):
    """Set up logging"""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'evaluation.log')

    # Create logger
    logger = logging.getLogger('evaluation')
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    if logger.handlers:
        logger.handlers.clear()

    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)

    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Strengthen matplotlib log settings
    matplotlib_logger = logging.getLogger('matplotlib')
    matplotlib_logger.setLevel(logging.ERROR)
    matplotlib_logger.propagate = False

    logger.info(f"Logging system set up, output file: {log_file}")
    logger.info(f"matplotlib log level: {matplotlib_logger.level}")

    return logger


def create_model(config, dataset_info, device):
    """Create and initialize the model"""
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("Missing 'geo_adj' in dataset info!")
        return None

    # Move static feature matrix to device
    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)
    # Keep geo_adj on CPU, as DGL library doesn't support CUDA
    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    # Choose model type based on config
    if config['model']['type'] == 'am_cnn_lstm':
        model = AM_CNN_LSTM_Predictor(
            num_counties=len(dataset_info['id_to_idx']),
            annual_feat_dim=dataset_info['feature_dims']['annual'],
            monthly_feat_dim=dataset_info['feature_dims']['monthly'],
            daily_feat_dim=dataset_info['feature_dims']['daily'],
            hidden_dim=config['model']['hidden_dim'],
            am_hidden_dim=config['model']['am_hidden_dim'],
            cnn_out_channels=config['model']['cnn_out_channels'],
            cnn_kernel_size=config['model']['cnn_kernel_size'],
            lstm_hidden_dim=config['model']['lstm_hidden_dim'],
            lstm_num_layers=config['model']['lstm_num_layers'],
            dropout=config['training']['dropout']
        ).to(device)
    elif config['model']['type'] == 'cnn_transformer':
        model = CNNTransformerPredictor(
            num_counties=len(dataset_info['id_to_idx']),
            annual_feat_dim=dataset_info['feature_dims']['annual'],
            monthly_feat_dim=dataset_info['feature_dims']['monthly'],
            daily_feat_dim=dataset_info['feature_dims']['daily'],
            hidden_dim=config['model']['hidden_dim'],
            static_feat_matrix=static_feat_matrix,
            geo_adj=geo_adj,
            id_to_idx=dataset_info['id_to_idx'],
            cnn_hidden_dims=config['model']['cnn_hidden_dims'],
            transformer_d_model=config['model']['transformer_d_model'],
            transformer_nhead=config['model']['transformer_nhead'],
            transformer_num_layers=config['model']['transformer_num_layers'],
            dropout=config['training']['dropout']
        ).to(device)
    else:
        # Default model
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
    """Evaluate the model performance"""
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

            # Move all tensor fields to device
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
                # Move static_feat to device
                static_feat_device = static_feat.to(device) if torch.is_tensor(static_feat) else torch.tensor(
                    static_feat, dtype=torch.float32).to(device)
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

                # Collect county-specific metrics
                for i, county_id in enumerate(county_ids_np):
                    if county_id not in county_metrics:
                        county_metrics[county_id] = MetricsCalculator(target_scaler=target_scaler)
                    county_metrics[county_id].update(preds_np[i:i + 1], targets_np[i:i + 1])

            except Exception as e:
                logger.error(f"Evaluation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid evaluation batches!")
        return float('inf'), {}, {}, [], [], []

    # Calculate average loss
    avg_loss = total_loss / valid_batches
    total_metrics = total_metrics.compute(denormalize=True)

    # Calculate county-specific metrics
    county_results = {}
    for county_id, metrics in county_metrics.items():
        county_results[county_id] = metrics.compute(denormalize=True)

    # Inverse transform predictions and targets
    if target_scaler is not None:
        logger.info("Inverse transforming predictions and targets in evaluate_model")
        try:
            # Inverse transform
            all_predictions = target_scaler.inverse_transform(np.array(all_predictions).reshape(-1, 1)).flatten()
            all_targets = target_scaler.inverse_transform(np.array(all_targets).reshape(-1, 1)).flatten()
            logger.info(f"Inverse transformed - Predictions range: [{np.min(all_predictions)}, {np.max(all_predictions)}]")
            logger.info(f"Inverse transformed - Targets range: [{np.min(all_targets)}, {np.max(all_targets)}]")
        except Exception as e:
            logger.error(f"Error during inverse transformation: {str(e)}")

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_county_ids = np.array(all_county_ids)

    return avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids


def save_results(config, avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids):
    # Ensure output directory exists
    output_dir = config['system']['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger('evaluation')
    logger.info(f"Saving evaluation results to: {output_dir}")

    # Save results in text format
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

        # Write county-specific metrics
        f.write("\nCounty Evaluation Metrics:\n")
        for county_id in sorted(county_results.keys()):
            metrics = county_results[county_id]
            f.write(f"\nCounty {county_id}:\n")
            for metric in ['rmse', 'r2', 'mae', 'pearson', 'mape']:
                if metric in metrics and not np.isnan(metrics[metric]):
                    f.write(f"    {metric.upper()}: {metrics[metric]:.4f}\n")
                else:
                    f.write(f"    {metric.upper()}: NaN\n")

    # Save overall evaluation metrics as JSON
    total_json_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(total_json_path, 'w') as f:
        json.dump(total_metrics, f, indent=4)

    # Save county evaluation metrics as JSON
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

    logger.info(f"Results saved to {result_path}, {total_json_path}, {county_json_path}")
    logger.info(f"Predictions, targets, and county IDs saved to {predictions_path}, {targets_path}, {county_ids_path}")

    # Check if predictions or targets are empty
    if len(all_predictions) == 0 or len(all_targets) == 0:
        logger.warning("Predictions or targets are empty, skipping visualization step")
        return

    # Plot predictions vs actual values
    plot_path = os.path.join(output_dir, 'pred_vs_true.png')
    logger.info(f"Plotting predictions vs actuals: {plot_path}")
    try:
        # Get R² value from overall metrics
        r2_value = total_metrics.get('r2', float('nan'))
        plot_predictions_vs_actuals(
            all_predictions,
            all_targets,
            output_dir,
            r2_value,
            title='Prediction vs Actuals',  # Use the model name
            filename='pred_vs_true.png'
        )
        logger.info(f"Prediction vs actuals plot saved to: {plot_path}")
    except Exception as e:
        logger.error(f"Error plotting predictions vs actuals: {str(e)}")

    # Plot error distribution
    error_plot_path = os.path.join(output_dir, 'error_distribution.png')
    logger.info(f"Plotting error distribution: {error_plot_path}")
    try:
        # Plot error distribution
        plt.figure(figsize=(10, 6))
        sns.set_style("whitegrid")

        # Calculate error
        errors = all_predictions - all_targets

        # Plot histogram
        bins = 30
        n, bins, patches = plt.hist(errors, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)

        # Add vertical line for zero error
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')

        # Set labels and title
        plt.title('Error Distribution', fontsize=16)
        plt.xlabel('Prediction Error', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)

        # Add grid
        plt.grid(axis='y', alpha=0.75)

        # Add legend
        plt.legend()

        # Save plot
        plt.tight_layout()
        plt.savefig(error_plot_path, dpi=300)
        plt.close()

        logger.info(f"Error distribution plot saved to: {error_plot_path}")
    except Exception as e:
        logger.error(f"Error plotting error distribution: {str(e)}")


def main(config):
    # Set random seed
    torch.manual_seed(config['system']['seed'])
    np.random.seed(config['system']['seed'])

    # Parse dataset path as absolute path
    if not os.path.isabs(config['data']['dataset_path']):
        config['data']['dataset_path'] = os.path.abspath(os.path.join(
            os.path.dirname(__file__), config['data']['dataset_path']))

    # Parse output directory as absolute path
    if not os.path.isabs(config['system']['output_dir']):
        config['system']['output_dir'] = os.path.abspath(os.path.join(
            os.path.dirname(__file__), config['system']['output_dir']))

    # Device setup
    # Use default GPU or CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logging(config['system']['output_dir'])

    # Log device information
    logger.info(f"Model will use device: {device}")

    # Log config details
    logger.info(f"Dataset path: {config['data']['dataset_path']}")
    logger.info(f"Output directory: {config['system']['output_dir']}")
    logger.info(f"Model type: {config['model']['type']}")

    # Load dataset
    dataset_path = config['data']['dataset_path']
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = load_processed_dataset(dataset_path)

    # Log device information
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
        logger.error("Missing 'geo_adj' in dataset!")
        logger.error(f"Available keys: {list(dataset.keys())}")
        return

    # Use feature dimensions from the dataset
    if 'feature_dims' in dataset:
        logger.info(f"Using dataset feature dimensions: {dataset['feature_dims']}")
    else:
        logger.error("Missing 'feature_dims' in dataset!")
        return

    # Check static features
    static_feat = None
    if 'static_feat_matrix' in dataset:
        static_feat = dataset['static_feat_matrix']
        logger.info("Using 'static_feat_matrix' as static features")
    elif 'static_feat' in dataset:
        static_feat = dataset['static_feat']
        logger.info("Using 'static_feat' as static features")
    else:
        logger.error("Missing static features in dataset! Continuing anyway...")

    # Add static features to dataset_info
    dataset['static_feat'] = static_feat

    # Create data loaders
    try:
        # Ensure dataset contains id_to_idx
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
        logger.error(f"Error creating data loaders: {str(e)}")
        return

    # Initialize the model
    model = create_model(config, dataset, device)

    # Loss function
    criterion = torch.nn.HuberLoss()

    # Load model weights
    model_path = os.path.join(config['system']['output_dir'], 'best_model.pth')
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Successfully loaded model weights: {model_path}")
        except Exception as e:
            logger.error(f"Error loading model weights: {str(e)}")
            return
    else:
        logger.error(f"Model weights file not found: {model_path}")
        return

    # Evaluate the model
    target_scaler = dataset.get('target_scaler', None)
    logger.info("Starting model evaluation...")
    avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids = evaluate_model(
        model, test_loader, criterion, device, logger, target_scaler, static_feat
    )

    # Ensure output directory exists
    output_dir = config['system']['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Results will be saved to: {output_dir}")

    # Save evaluation results
    save_results(config, avg_loss, total_metrics, county_results, all_predictions, all_targets, all_county_ids)

    # Log overall metrics


if __name__ == "__main__":
    print("Fetching configuration...")
    # Set command line parameters to use the specified config file
    import sys

    sys.argv.extend(['--config', os.path.join(os.path.dirname(__file__), 'config.json')])
    config = get_config()  # Fetch configuration
    print(f"Using model type: {config['model']['type']}")
    print(f"Complete configuration: {config}")

    try:
        main(config)  # Main function for evaluation
    except Exception as e:
        import traceback

        logging.error("Error occurred during evaluation:")
        traceback.print_exc()  # Output detailed stack trace
        # Try to save the error log
        error_log_path = os.path.join(config['system']['output_dir'],
                                      'evaluation_error.log') if 'system' in config else 'evaluation_error.log'
        with open(error_log_path, 'w') as f:
            traceback.print_exc(file=f)
        logging.error(f"Error details saved to {error_log_path}")
