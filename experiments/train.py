import os
import sys
import time
import logging
import numpy as np
import torch
import torch.nn as nn


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.rho = rho

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = self.rho / (grad_norm + 1e-12)

            for p in group['params']:
                if p.grad is None: continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]['e_w'] = e_w

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                p.sub_(self.state[p]['e_w'])

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    def step(self, closure=None):
        raise NotImplementedError("SAM requires calling first_step() and second_step() methods")

    def _grad_norm(self):
        shared_device = self.param_groups[0]['params'][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group['params']
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
from torch.utils.tensorboard import SummaryWriter
import json


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from data.data_processing import TemporalDataProcessor
from utils.early_stopping import EarlyStopping
from utils.visualization import plot_loss_curves, visualize_adjacency_matrix
from utils.data_loader import create_data_loaders, load_processed_dataset


def setup_logging(output_dir):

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
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("geo_adj is missing in dataset info!")
        return None

    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)

    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    model = MultiScaleYieldPredictor(
        num_counties=len(dataset_info['id_to_idx']),
        annual_feat_dim=dataset_info['feature_dims']['annual'],
        monthly_feat_dim=dataset_info['feature_dims']['monthly'],
        daily_feat_dim=dataset_info['feature_dims']['daily'],
        hidden_dim=config['model']['hidden_dim'],
        num_gnn_layers=config['model']['num_gnn_layers'],
        static_feat_matrix=static_feat_matrix,  # Already moved to device
        geo_adj=geo_adj,  # Keep it on CPU
        id_to_idx=dataset_info['id_to_idx'],
        temporal_encoder=config['model']['temporal_encoder'],
        graph_learner=config['model']['graph_learner'],
        fixed_graph=config['model']['fixed_graph'],
        ema_update=config['model']['ema_update'],
        county_adapter=config['model']['county_adapter'],
        gnn_type=config['model']['gnn_type']
    ).to(device)

    model_device = next(model.parameters()).device
    logging.info(f"Model loaded onto device: {model_device}")

    static_device = dataset_info['static_feat_matrix'].device

    if hasattr(dataset_info['geo_adj'], 'device'):
        geo_adj_device = dataset_info['geo_adj'].device
        if geo_adj_device.type == 'cuda':
            logging.warning(f"Warning: geo_adj is on {geo_adj_device}, but DGL library requires it to be on CPU")
        else:
            logging.info(f"geo_adj is on {geo_adj_device}, this is normal as DGL library requires it to be on CPU")
    else:
        logging.info("geo_adj is not a tensor or does not have device attribute")

    if static_device != model_device:
        logging.warning(f"Warning: static_feat_matrix is on {static_device}, but the model is on {model_device}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model parameter count: {num_params:,}")

    return model


def create_optimizer(model, config):
    # Optimizer
    if config['training']['optimizer'] == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
    elif config['training']['optimizer'] == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )
    elif config['training']['optimizer'] == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay'],
            momentum=0.9
        )
    elif config['training']['optimizer'] == 'ranger':
        try:
            from ranger import Ranger
            optimizer = Ranger(
                model.parameters(),
                lr=config['training']['lr'],
                weight_decay=config['training']['weight_decay']
            )
        except ImportError:
            logging.warning(
                "ranger library is not installed, falling back to AdamW. Please run: pip install ranger-optimizer")
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config['training']['lr'],
                weight_decay=config['training']['weight_decay']
            )
    elif config['training']['optimizer'] == 'sam':

        base_optimizer = torch.optim.SGD  # Can be replaced with another base optimizer
        optimizer = SAM(
            model.parameters(),
            base_optimizer,
            lr=config['training']['lr'],
            momentum=0.9,
            weight_decay=config['training']['weight_decay']
        )
    else:
        logging.warning(f"Unknown optimizer: {config['training']['optimizer']}, falling back to AdamW")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )

    scheduler_type = config['training'].get('lr_scheduler', 'plateau')
    if scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training']['epochs'],
            eta_min=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config['training']['lr_factor'],
            patience=config['training']['lr_patience'],
            verbose=True,
            min_lr=1e-6  # Adding a minimum learning rate limit
        )

    return optimizer, scheduler


def train_epoch(model, loader, criterion, optimizer, device, epoch, logger, target_scaler, accumulation_steps=1):

    model.train()
    total_loss = 0.0
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    start_time = time.time()
    valid_batches = 0

    # Check if the loader is valid
    if not loader:
        logger.error("Training loader is empty!")
        return float('inf'), {}

    # Gradient accumulation counter
    accumulation_counter = 0

    is_sam = isinstance(optimizer, SAM)

    for batch_idx, batch in enumerate(loader):

        if not batch:
            logger.warning(f"Empty batch: {batch_idx}")
            continue

        try:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
        except Exception as e:
            logger.error(f"Error in transferring batch to device: {str(e)}")
            continue

        try:

            batch = {k: v.to(device) for k, v in batch.items()}

            predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'], batch['county_id'])

            loss = criterion(predictions.squeeze(), batch['target']) / accumulation_steps
            total_loss += loss.item() * accumulation_steps
            valid_batches += 1

            metrics_calculator.update(predictions.detach().cpu().numpy(),
                                      batch['target'].detach().cpu().numpy())

            loss.backward()
            accumulation_counter += 1

            if accumulation_counter % accumulation_steps == 0 or batch_idx == len(loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if is_sam:
                    # SAM optimizer requires special handling
                    optimizer.first_step(zero_grad=True)

                    # Second forward pass
                    with torch.no_grad():
                        predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'], batch['county_id'])
                        loss = criterion(predictions.squeeze(), batch['target'])

                    # Second backward pass
                    loss.backward()
                    optimizer.second_step(zero_grad=True)
                else:
                    # Regular optimizer
                    optimizer.step()
                    optimizer.zero_grad()

                accumulation_counter = 0

            # Print progress
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(loader)} | Loss: {loss.item() * accumulation_steps:.4f}")

        except Exception as e:
            logger.error(f"Training error: {str(e)}")
            continue

    if valid_batches == 0:
        logger.error("No valid batches!")
        return float('inf'), {}

    avg_loss = total_loss / valid_batches
    metrics = metrics_calculator.compute(denormalize=True)
    epoch_time = time.time() - start_time

    # Safe print metrics
    rmse_val = metrics.get('rmse', float('nan'))
    rmse_str = f"{rmse_val:.4f}" if not np.isnan(rmse_val) else "N/A"

    logger.info(f"Epoch {epoch} | Train Loss: {avg_loss:.4f} | RMSE: {rmse_str} | Time: {epoch_time:.2f}s")
    return avg_loss, metrics


def validate_epoch(model, loader, criterion, device, logger, target_scaler):
    """Validation epoch"""
    model.eval()
    total_loss = 0.0
    metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
    valid_batches = 0

    # Check if the loader is valid
    if not loader:
        logger.error("Validation loader is empty!")
        return float('inf'), {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # Skip empty batches
            if not batch:
                continue

            # === New code starts ===
            # Transfer all tensor fields to the device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Error in transferring validation batch to device: {str(e)}")
                continue

            try:
                # Forward pass for each batch
                predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                    batch['county_id'])

                # Calculate loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Collect metrics
                metrics_calculator.update(predictions.cpu().numpy(),
                                          batch['target'].cpu().numpy())

            except Exception as e:
                logger.error(f"Validation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid validation batches!")
        return float('inf'), {}

    # Calculate average loss
    avg_loss = total_loss / valid_batches
    metrics = metrics_calculator.compute(denormalize=True)

    # Safe print metrics
    rmse_val = metrics.get('rmse', float('nan'))
    r2_val = metrics.get('r2', float('nan'))

    rmse_str = f"{rmse_val:.4f}" if not np.isnan(rmse_val) else "N/A"
    r2_str = f"{r2_val:.4f}" if not np.isnan(r2_val) else "N/A"

    logger.info(f"Validation Loss: {avg_loss:.4f} | RMSE: {rmse_str} | R²: {r2_str}")
    return avg_loss, metrics


def test_model(model, loader, criterion, device, logger, target_scaler):
    """Full model testing, calculating overall test results and county-level test results"""
    model.eval()
    total_metrics = MetricsCalculator(target_scaler=target_scaler)
    county_metrics = {}
    total_loss = 0.0
    valid_batches = 0

    # Check if the loader is valid
    if not loader:
        logger.error("Test loader is empty!")
        return float('inf'), {}, {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # Skip empty batches
            if not batch:
                continue

            # Transfer all tensor fields to the device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Error in transferring batch to device: {str(e)}")
                continue

            try:
                # Transfer all tensors to the device for each batch
                batch = {k: v.to(device) for k, v in batch.items()}

                # Forward pass
                predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                    batch['county_id'])

                # Calculate loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Collect overall metrics
                total_metrics.update(predictions.cpu().numpy(),
                                     batch['target'].cpu().numpy())

                # Collect county-level metrics
                county_ids = batch['county_id'].cpu().numpy().flatten()
                preds = predictions.cpu().numpy()
                targets = batch['target'].cpu().numpy()

                for i, county_id in enumerate(county_ids):
                    if county_id not in county_metrics:
                        county_metrics[county_id] = MetricsCalculator(target_scaler=target_scaler)
                    county_metrics[county_id].update(preds[i:i+1], targets[i:i+1])

            except Exception as e:
                logger.error(f"Testing error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid test batches!")
        return float('inf'), {}, {}

    # Calculate average loss
    avg_loss = total_loss / valid_batches
    total_metrics = total_metrics.compute(denormalize=True)

    # Calculate county-level metrics
    county_results = {}
    for county_id, metrics in county_metrics.items():
        county_results[county_id] = metrics.compute(denormalize=True)

    # Detailed logging of total metrics
    logger.info("=" * 50)
    logger.info("Test Results Summary:")
    logger.info(f"Test Loss: {avg_loss:.4f}")

    # Define key metrics
    key_metrics = ['rmse', 'r2', 'mae', 'pearson', 'mape']
    missing_metrics = [m for m in key_metrics if m not in total_metrics]

    if missing_metrics:
        logger.warning(f"Warning: Missing test metrics {missing_metrics}, please check the metric calculation process!")

    # Log all available metrics
    for metric, value in total_metrics.items():
        if not np.isnan(value):
            logger.info(f"{metric.upper()}: {value:.4f}")

    # Log county-level metrics
    logger.info("\nCounty-Level Test Metrics:")
    for county_id in sorted(county_results.keys()):
        metrics = county_results[county_id]
        logger.info(f"\nCounty {county_id}:")
        for metric in key_metrics:
            if metric in metrics and not np.isnan(metrics[metric]):
                logger.info(f"    {metric.upper()}: {metrics[metric]:.4f}")
            else:
                logger.info(f"    {metric.upper()}: NaN")

    logger.info("=" * 50)

    return avg_loss, total_metrics, county_results


def main(config):
    # Set random seed
    torch.manual_seed(config['system']['seed'])
    np.random.seed(config['system']['seed'])

    # Device configuration
    # Device configuration - use CPU if GPU is -1 or CUDA is unavailable
    device = torch.device("cpu")
    if config['system']['gpu'] != -1 and torch.cuda.is_available():
        device = torch.device(f"cuda:{config['system']['gpu']}")
    logger = setup_logging(config['system']['output_dir'])

    # Log configuration
    logger.info(f"Dataset path: {config['data']['dataset_path']}")
    for key, value in config.items():
        logger.info(f"{key}: {value}")

    # Load dataset
    dataset_path = config['data']['dataset_path']
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = load_processed_dataset(dataset_path)

    # === New code starts ===
    # Device configuration
    device = torch.device(f"cuda:{config['system']['gpu']}"
                          if torch.cuda.is_available() and config['system']['gpu'] != -1
                          else "cpu")

    # Static tensors do not need to be transferred here, this has already been handled in the create_model function
    # Create model
    model = create_model(config, dataset, device)

    # Log device info
    logger.info(f"Model will use device: {device}")
    logger.info(f"static_feat_matrix device: {dataset['static_feat_matrix'].device}")
    logger.info(f"geo_adj device: {dataset['geo_adj'].device}")

    # Detailed logging of dataset content
    logger.info("\nDataset detailed content:")
    for key, value in dataset.items():
        if isinstance(value, np.ndarray):
            logger.info(f"  {key}: ndarray, shape: {value.shape}, dtype: {value.dtype}")
        elif torch.is_tensor(value):
            logger.info(f"  {key}: Tensor, shape: {value.shape}, dtype: {value.dtype}")
        elif isinstance(value, list):
            logger.info(f"  {key}: list, length: {len(value)}")
        else:
            logger.info(f"  {key}: {type(value)}")

    # Ensure 'geo_adj' exists
    if 'geo_adj' not in dataset:
        logger.error("Missing 'geo_adj' key in dataset!")
        logger.error(f"Available keys: {list(dataset.keys())}")
        return

    # Convert geo_adj to Tensor
    if isinstance(dataset['geo_adj'], np.ndarray):
        geo_adj = torch.tensor(dataset['geo_adj'], dtype=torch.float32)
        dataset['geo_adj'] = geo_adj
        logger.info(f"geo_adj has been converted to torch.Tensor, shape: {geo_adj.shape}")
    elif torch.is_tensor(dataset['geo_adj']):
        logger.info(f"geo_adj is already a torch.Tensor, shape: {dataset['geo_adj'].shape}")
    else:
        logger.error(f"geo_adj format error, expected ndarray or Tensor, but got {type(dataset['geo_adj'])}")
        return

    # Dataset structure check
    logger.info("\nDataset structure check:")
    logger.info(f"geo_adj type: {type(dataset['geo_adj'])}")
    logger.info(f"geo_adj shape: {dataset['geo_adj'].shape}")

    # Create data loaders
    try:
        # Ensure dataset contains id_to_idx
        if 'id_to_idx' not in dataset:
            logger.error("Dataset is missing 'id_to_idx'!")
            return

        loaders = create_data_loaders(
            dataset_dict=dataset,
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            id_to_idx=dataset['id_to_idx']
        )

        train_loader = loaders['train']
        val_loader = loaders['val']
        test_loader = loaders['test']

        # Check if data loader is valid
        if len(train_loader.dataset) == 0:
            logger.error("Training dataset is empty!")
            return

        # Try loading a sample
        try:
            sample = next(iter(train_loader))
            logger.info(f"Successfully loaded batch, type: {type(sample)}")
            if isinstance(sample, dict):
                logger.info(f"Batch contains keys: {list(sample.keys())}")

                # === New code starts ===
                # Check the device of the first batch
                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        logger.info(f"Batch field '{key}' device: {value.device} shape: {value.shape}")
                    else:
                        logger.info(f"Batch field '{key}' type: {type(value)}")
                # === New code ends ===
        except Exception as e:
            logger.error(f"Error loading sample: {e}")
            return
    except Exception as e:
        logger.error(f"Error creating data loader: {e}")
        return

    # Model initialization - ensure geo_adj is passed
    model = create_model(config, dataset, device)

    # Loss function
    criterion = nn.HuberLoss()

    # Optimizer and learning rate scheduler
    optimizer, scheduler = create_optimizer(model, config)

    # Early stopping mechanism
    early_stopping = EarlyStopping(
        patience=config['training']['patience'],
        delta=config['training']['min_delta'],
        verbose=True
    )

    # TensorBoard logger
    writer = SummaryWriter(log_dir=os.path.join(config['system']['output_dir'], 'logs'))

    # Training loop
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    # Gradient accumulation steps (optional)
    accumulation_steps = 4 if config['training']['batch_size'] < 16 else 1

    # Log the configured epochs value
    logger.info(f"Configured training epochs: {config['training']['epochs']}")

    for epoch in range(config['training']['epochs']):
        logger.info(f"Starting training epoch {epoch + 1}/{config['training']['epochs']}")

        # Training phase
        # Get the target scaler
        target_scaler = dataset.get('target_scaler', None)
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, logger, target_scaler, accumulation_steps
        )
        train_losses.append(train_loss)

        # Validation phase
        val_loss, val_metrics = validate_epoch(
            model, val_loader, criterion, device, logger, target_scaler
        )
        val_losses.append(val_loss)

        # Learning rate adjustment
        scheduler.step(val_loss)

        # Log results to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        for metric, value in train_metrics.items():
            if not np.isnan(value):
                writer.add_scalar(f'Train/{metric}', value, epoch)
        for metric, value in val_metrics.items():
            if not np.isnan(value):
                writer.add_scalar(f'Val/{metric}', value, epoch)

        # Early stopping check
        early_stopping(val_loss, model, optimizer, scheduler, epoch)
        if early_stopping.early_stop:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

        # Save best model (already saved through EarlyStopping class)

        # Save regular checkpoints
        if epoch % 5 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, config, is_best=False)

    # Load the best model
    model = early_stopping.load_best_model(model)

    # Save the complete state of the best model
    output_dir = config['system']['output_dir']
    best_model_path = os.path.join(output_dir, 'best_model.pth')
    checkpoint = {
        'epoch': early_stopping.best_epoch,
        'model_state_dict': early_stopping.best_model,
        'optimizer_state_dict': early_stopping.get_best_optimizer_state(),
        'scheduler_state_dict': early_stopping.get_best_scheduler_state(),
        'val_loss': early_stopping.val_loss_min,
        'config': config
    }
    torch.save(checkpoint, best_model_path)
    logging.info(f"Saved the complete state of the best model to {best_model_path}, validation loss: {early_stopping.val_loss_min:.4f}")

    # Test the model
    test_loss, total_test_metrics, county_test_metrics = test_model(
        model, test_loader, criterion, device, logger, target_scaler
    )

    # Save final results
    save_results(config, train_losses, val_losses, total_test_metrics, county_test_metrics)

    # Visualization
    plot_loss_curves(train_losses, val_losses, config['system']['output_dir'])

    # Visualize adjacency matrix
    try:
        adj = model.graph_learner(
            dataset['static_feat_matrix'].to(device),
            model.global_node_feats
        )
        visualize_adjacency_matrix(adj.cpu(), config['system']['output_dir'])
    except Exception as e:
        logger.error(f"Error visualizing adjacency matrix: {str(e)}")

    writer.close()


def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, config, is_best=False):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': val_loss,
        'config': config
    }

    os.makedirs(config['system']['output_dir'], exist_ok=True)

    if is_best:
        # Save the best model
        path = os.path.join(config['system']['output_dir'], 'best_model.pth')
        torch.save(checkpoint, path)
        logging.info(f"Saved best model to {path}, validation loss: {val_loss:.4f}")
    else:
        # Save regular checkpoint
        path = os.path.join(config['system']['output_dir'], f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, path)
        logging.info(f"Saved checkpoint for epoch {epoch} to {path}")


def save_results(config, train_losses, val_losses, test_metrics, county_test_metrics=None):
    """Save training results"""
    # Ensure output directory exists
    os.makedirs(config['system']['output_dir'], exist_ok=True)

    # Save results to text file
    result_path = os.path.join(config['system']['output_dir'], 'results.txt')
    with open(result_path, 'w') as f:
        f.write("Training Results Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")

        f.write("\nTraining Metrics:\n")
        f.write(f"  Final training loss: {train_losses[-1]:.6f}\n")
        f.write(f"  Final validation loss: {val_losses[-1]:.6f}\n")

        f.write("\nOverall Test Metrics:\n")
        for metric, value in test_metrics.items():
            if not np.isnan(value):
                f.write(f"  {metric.upper()}: {value:.4f}\n")
            else:
                f.write(f"  {metric.upper()}: NaN\n")

        # If county-level metrics are provided, write them to the file
        if county_test_metrics:
            f.write("\nCounty-level Test Metrics:\n")
            for county_id in sorted(county_test_metrics.keys()):
                metrics = county_test_metrics[county_id]
                f.write(f"\nCounty {county_id}:\n")
                for metric in ['rmse', 'r2', 'mae', 'pearson', 'mape']:
                    if metric in metrics and not np.isnan(metrics[metric]):
                        f.write(f"    {metric.upper()}: {metrics[metric]:.4f}\n")
                    else:
                        f.write(f"    {metric.upper()}: NaN\n")

    # Save overall test metrics to JSON
    total_json_path = os.path.join(config['system']['output_dir'], 'test_metrics.json')
    with open(total_json_path, 'w') as f:
        json.dump(test_metrics, f, indent=4)

    # If county-level metrics are provided, save them to JSON
    if county_test_metrics:
        county_json_path = os.path.join(config['system']['output_dir'], 'county_test_metrics.json')
        # Convert county_test_metrics int64 keys to normal int
        converted_county_metrics = {int(county_id): metrics for county_id, metrics in county_test_metrics.items()}
        with open(county_json_path, 'w') as f:
            json.dump(converted_county_metrics, f, indent=4)

    logging.info(f"Results have been saved to {result_path}, {total_json_path}")
    if county_test_metrics:
        logging.info(f"County-level test metrics have been saved to {county_json_path}")


if __name__ == "__main__":
      print("Starting to fetch configuration...")
      config = get_config()  # Fetch configuration
      print(f"Actual configuration used - epochs: {config['training']['epochs']}")
      print(f"Actual configuration used - num_gnn_layers: {config['model']['num_gnn_layers']}")
      print(f"Full configuration: {config}")

      try:
        main(config)  # Main function for training
      except Exception as e:
          import traceback

          logging.error("An error occurred during training:")
          traceback.print_exc()  # Print detailed error stack trace
          # Try saving error information
          error_log_path = os.path.join(config['system']['output_dir'],
                                        'error.log') if 'system' in config else 'error.log'
          with open(error_log_path, 'w') as f:
              traceback.print_exc(file=f)
          logging.error(f"Error details have been saved to {error_log_path}")
