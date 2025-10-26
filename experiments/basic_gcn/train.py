import os
import sys
import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import json

# Add project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from models.basic_gcn import BasicGCNSpatioTemporalPredictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from utils.early_stopping import EarlyStopping
from utils.visualization import plot_loss_curves
from utils.data_loader import create_data_loaders, load_processed_dataset


def setup_logging(output_dir):
    """Set up logging"""
    # Ensure using absolute path
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, 'training.log')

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
    """Create and initialize model"""
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("Missing 'geo_adj' in dataset information!")
        return None

    # Move static feature matrix to device
    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)
    # Keep geo_adj on CPU as PyG library requires it when handling graphs
    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    # Choose model type based on configuration
    if config['model']['type'] == 'basic_gcn':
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
            temporal_encoder='default',
            graph_learner=False,
            fixed_graph=True,
            ema_update=False,
            county_adapter=False
        ).to(device)

    # Model device check
    model_device = next(model.parameters()).device
    logging.info(f"Model loaded to device: {model_device}")

    # Print model structure
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Number of model parameters: {num_params:,}")

    return model


def create_optimizer(model, config):
    """Create optimizer and learning rate scheduler"""
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config['training']['lr_factor'],
        patience=config['training']['lr_patience'],
        verbose=True,
        min_lr=1e-6
    )

    return optimizer, scheduler


def train_epoch(model, loader, criterion, optimizer, device, epoch, logger, target_scaler):
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    start_time = time.time()
    valid_batches = 0

    # Check if loader is valid
    if not loader:
        logger.error("Training loader is empty!")
        return float('inf'), {}

    for batch_idx, batch in enumerate(loader):
        # Skip empty batches
        if not batch:
            logger.warning(f"Empty batch: {batch_idx}")
            continue

        # Move all tensor-type fields to device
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

            # Compute loss
            loss = criterion(predictions.squeeze(), batch['target'])
            total_loss += loss.item()
            valid_batches += 1

            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Collect metrics
            preds_np = predictions.detach().cpu().numpy()
            targets_np = batch['target'].cpu().numpy()
            metrics_calculator.update(preds_np, targets_np)

            # Log progress
            if batch_idx % 100 == 0:
                logger.info(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")

        except Exception as e:
            logger.error(f"Training error: {str(e)}")
            continue

    if valid_batches == 0:
        logger.error("No valid training batches!")
        return float('inf'), {}

    # Compute average loss
    avg_loss = total_loss / valid_batches
    metrics = metrics_calculator.compute(denormalize=True)

    elapsed_time = time.time() - start_time
    logger.info(f"Epoch {epoch} complete, Avg. loss: {avg_loss:.4f}, Time: {elapsed_time:.2f}s")

    return avg_loss, metrics


def validate_model(model, loader, criterion, device, logger, target_scaler):
    """Validate model performance"""
    model.eval()
    total_loss = 0.0
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    valid_batches = 0

    # Check if loader is valid
    if not loader:
        logger.error("Validation loader is empty!")
        return float('inf'), {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # Skip empty batches
            if not batch:
                continue

            # Move all tensor-type fields to device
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

                # Compute loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Collect metrics
                preds_np = predictions.cpu().numpy()
                targets_np = batch['target'].cpu().numpy()
                metrics_calculator.update(preds_np, targets_np)

            except Exception as e:
                logger.error(f"Validation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid validation batches!")
        return float('inf'), {}

    # Compute average loss
    avg_loss = total_loss / valid_batches
    metrics = metrics_calculator.compute(denormalize=True)

    logger.info(f"Validation complete, Avg. loss: {avg_loss:.4f}")
    logger.info(f"Validation metrics: RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}")

    return avg_loss, metrics


def save_results(config, model, epoch, train_loss, val_loss, train_metrics, val_metrics, output_dir, min_val_loss,
                 logger):
    """Save training results"""
    # Ensure using absolute path
    output_dir = os.path.abspath(output_dir)
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    # Save model weights
    model_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss
    }, model_path)
    logger.info(f"Model weights saved to {model_path}")

    # Save best model
    if val_loss == min_val_loss:
        best_model_path = os.path.join(output_dir, 'best_model.pth')
        torch.save(model.state_dict(), best_model_path)
        logger.info(f"Best model saved to {best_model_path}")

    # Save configuration
    config_path = os.path.join(output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

    # Record metrics
    results_path = os.path.join(output_dir, 'results.txt')
    with open(results_path, 'a') as f:
        f.write(f"Epoch {epoch}:\n")
        f.write(f"  Train Loss: {train_loss:.4f}\n")
        f.write(f"  Validation Loss: {val_loss:.4f}\n")
        f.write(f"  Train Metrics: RMSE={train_metrics['rmse']:.4f}, R2={train_metrics['r2']:.4f}\n")
        f.write(f"  Validation Metrics: RMSE={val_metrics['rmse']:.4f}, R2={val_metrics['r2']:.4f}\n\n")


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
    logger.info("Starting training...")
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
        logger.error("Missing 'geo_adj' in dataset!")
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

        train_loader = loaders['train']
        val_loader = loaders['val']
        test_loader = loaders['test']

        # Check if data loaders are valid
        if len(train_loader.dataset) == 0:
            logger.error("Training dataset is empty!")
            return
        if len(val_loader.dataset) == 0:
            logger.error("Validation dataset is empty!")
            return

    except Exception as e:
        logger.error(f"Error creating data loaders: {e}")
        return

    # Initialize model
    model = create_model(config, dataset, device)
    if model is None:
        logger.error("Model creation failed!")
        return

    # Loss function
    criterion = torch.nn.HuberLoss()

    # Optimizer and scheduler
    optimizer, scheduler = create_optimizer(model, config)

    # Early stopping mechanism
    early_stopping = EarlyStopping(
        patience=config['training']['patience'],
        delta=config['training']['min_delta'],
        verbose=True
    )

    # Training history
    train_losses = []
    val_losses = []
    min_val_loss = float('inf')

    # Start training loop
    for epoch in range(1, config['training']['epochs'] + 1):
        # Train one epoch
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, logger, dataset.get('target_scaler')
        )

        # Validate model
        val_loss, val_metrics = validate_model(
            model, val_loader, criterion, device, logger, dataset.get('target_scaler')
        )

        # Update learning rate
        scheduler.step(val_loss)

        # Record losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save results
        if val_loss < min_val_loss:
            min_val_loss = val_loss
            save_results(config, model, epoch, train_loss, val_loss, train_metrics, val_metrics,
                         config['system']['output_dir'], min_val_loss, logger)

        # Early stopping check
        if early_stopping(val_loss, model, optimizer, scheduler, epoch):
            logger.info("Early stopping triggered, stopping training!")
            break

    # Plot loss curves
    plot_loss_curves(train_losses, val_losses, config['system']['output_dir'])
    logger.info(f"Loss curves saved to {config['system']['output_dir']}/loss_curves.png")

    # Load best model and evaluate on test set
    try:
        model = early_stopping.load_best_model(model)
        logger.info("Loaded best model")

        # Save best model to file
        best_model_path = os.path.join(config['system']['output_dir'], 'best_model.pth')
        torch.save(model.state_dict(), best_model_path)
        logger.info(f"Best model saved to: {best_model_path}")

        try:
            # Evaluate on test set
            test_loss, test_metrics = validate_model(
                model, test_loader, criterion, device, logger, dataset.get('target_scaler')
            )

            # Log test results
            logger.info("Test results: RMSE={:.4f}, R2={:.4f}".format(test_metrics['rmse'], test_metrics['r2']))

            # Save test results to file
            results_path = os.path.join(config['system']['output_dir'], 'results.txt')
            with open(results_path, 'a') as f:
                f.write("\nFinal test metrics:\n")
                for metric_name, metric_value in test_metrics.items():
                    if isinstance(metric_value, float):
                        f.write(f"  {metric_name.upper()}: {metric_value:.4f}\n")
                    else:
                        f.write(f"  {metric_name.upper()}: {metric_value}\n")

            # Per-county evaluation
            logger.info("Starting per-county evaluation...")
            # Initialize county metrics calculator
            county_metrics = {}
            model.eval()
            with torch.no_grad():
                for batch in test_loader:
                    # Move data to device
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                    # Forward pass
                    predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                        batch['county_id'])

                    # Get batch data
                    preds_np = predictions.cpu().numpy()
                    targets_np = batch['target'].cpu().numpy()
                    county_ids_np = batch['county_id'].cpu().numpy().flatten()

                    # Update per-county metrics
                    for i, county_id in enumerate(county_ids_np):
                        if county_id not in county_metrics:
                            county_metrics[county_id] = MetricsCalculator(target_scaler=dataset.get('target_scaler'))
                        county_metrics[county_id].update(preds_np[i:i + 1], targets_np[i:i + 1])

            # Compute per-county metrics
            county_results = {}
            for county_id, metrics in county_metrics.items():
                county_results[county_id] = metrics.compute(denormalize=True)

            # Save per-county evaluation results
            with open(results_path, 'a') as f:
                f.write("\nPer-county test metrics:\n\n")
                for county_id, metrics in county_metrics.items():
                    f.write(f"County {county_id}:\n")
                    for metric_name, metric_value in metrics.items():
                        if isinstance(metric_value, float):
                            f.write(f"    {metric_name.upper()}: {metric_value:.4f}\n")
                        else:
                            f.write(f"    {metric_name.upper()}: {metric_value}\n")
                    f.write("\n")
        except Exception as e:
            logger.error(f"Test evaluation error: {str(e)}")
    except Exception as e:
        logger.error(f"Best model loading error: {str(e)}")

    # Test evaluation complete
    logger.info("Training process complete")


if __name__ == '__main__':
    # Get the current script's directory
    import sys
    import os

    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.json')

    # Modify command-line arguments to ensure the correct config file is loaded
    sys.argv.extend(['--config', config_path])

    config = get_config()
    main(config)
