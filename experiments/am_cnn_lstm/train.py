import os
import sys
import time
import logging
import numpy as np
import torch
import torch.nn as nn

# Simple implementation of SAM optimizer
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

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from models.cnn_transformer import CNNTransformerPredictor
from models.am_cnn_lstm import AM_CNN_LSTM_Predictor
from utils.config import get_config
from utils.metrics import MetricsCalculator
from data.data_processing import TemporalDataProcessor
from utils.early_stopping import EarlyStopping
from utils.visualization import plot_loss_curves, visualize_adjacency_matrix
from utils.data_loader import create_data_loaders, load_processed_dataset


def setup_logging(output_dir):
    """Set up logging"""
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
    """Create and initialize the model"""
    # Ensure geo_adj exists
    if 'geo_adj' not in dataset_info:
        logging.error("Missing geo_adj in dataset info!")
        return None

    # Move static feature matrix to device
    static_feat_matrix = dataset_info['static_feat_matrix'].to(device)
    # geo_adj remains on CPU as DGL library does not support CUDA devices
    geo_adj = dataset_info['geo_adj']
    if hasattr(geo_adj, 'is_cuda') and geo_adj.is_cuda:
        geo_adj = geo_adj.cpu()

    # Select model type based on config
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

    # Model device check
    model_device = next(model.parameters()).device
    logging.info(f"Model loaded to device: {model_device}")

    # Check static tensor device
    static_device = dataset_info['static_feat_matrix'].device

    # Check geo_adj device - ensure it is on CPU
    if hasattr(dataset_info['geo_adj'], 'device'):
        geo_adj_device = dataset_info['geo_adj'].device
        if geo_adj_device.type == 'cuda':
            logging.warning(f"Warning: geo_adj is on {geo_adj_device}, but DGL library requires it on CPU.")
        else:
            logging.info(f"geo_adj is on {geo_adj_device}, which is normal as DGL library needs it on CPU.")
    else:
        logging.info("geo_adj is not a tensor or lacks device attribute")

    if static_device != model_device:
        logging.warning(f"Warning: static_feat_matrix is on {static_device}, but model is on {model_device}")

    # Print model structure
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model parameter count: {num_params:,}")

    return model

def create_optimizer(model, config):
    """Create optimizer and learning rate scheduler"""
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
            logging.warning("ranger library is not installed, using AdamW as a fallback. Please run: pip install ranger-optimizer")
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config['training']['lr'],
                weight_decay=config['training']['weight_decay']
            )
    elif config['training']['optimizer'] == 'sam':
        # Simple SAM optimizer implementation
        base_optimizer = torch.optim.SGD  # Can be replaced with other base optimizers
        optimizer = SAM(
            model.parameters(),
            base_optimizer,
            lr=config['training']['lr'],
            momentum=0.9,
            weight_decay=config['training']['weight_decay']
        )
    else:
        logging.warning(f"Unknown optimizer: {config['training']['optimizer']}, using AdamW as a fallback.")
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
            min_lr=1e-6  # 添加最小学习率限制
        )

    return optimizer, scheduler


def train_epoch(model, loader, criterion, optimizer, device, epoch, logger, target_scaler, accumulation_steps=1):
    """Train for one epoch"""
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

    # Check if the optimizer is SAM
    is_sam = isinstance(optimizer, SAM)

    for batch_idx, batch in enumerate(loader):
        # Skip empty batches
        if not batch:
            logger.warning(f"Empty batch: {batch_idx}")
            continue

        # Move all tensor fields to the device
        try:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Special handling for county_id (may be a list of integers)
            if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
        except Exception as e:
            logger.error(f"Batch device transfer error: {str(e)}")
            continue

        try:
            # Move all tensors in the batch to the current device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass
            predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'], batch['county_id'],
                                batch['static'])

            # Compute loss
            loss = criterion(predictions.squeeze(), batch['target']) / accumulation_steps
            total_loss += loss.item() * accumulation_steps
            valid_batches += 1

            # Update metrics
            metrics_calculator.update(predictions.detach().cpu().numpy(),
                                      batch['target'].detach().cpu().numpy())

            # Backward pass (gradient accumulation)
            loss.backward()
            accumulation_counter += 1

            # Perform parameter update (after accumulation steps or last batch)
            if accumulation_counter % accumulation_steps == 0 or batch_idx == len(loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if is_sam:
                    # SAM optimizer requires special handling
                    optimizer.first_step(zero_grad=True)

                    # Second forward pass
                    with torch.no_grad():
                        predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                            batch['county_id'], batch['static'])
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
    """Validate for one epoch"""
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

            # Move all tensor fields to the device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Validation batch device transfer error: {str(e)}")
                continue

            try:
                # Move all tensors in the batch to the current device
                batch = {k: v.to(device) for k, v in batch.items()}

                # Forward pass
                predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                    batch['county_id'], batch['static'])

                # Compute loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Update metrics
                metrics_calculator.update(predictions.cpu().numpy(),
                                          batch['target'].cpu().numpy())

            except Exception as e:
                logger.error(f"Validation error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid validation batches!")
        return float('inf'), {}

    # Compute average loss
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
    """Complete test the model, compute overall and county-wise test results"""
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

            # Move all tensor fields to the device
            try:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                if 'county_id' in batch and not isinstance(batch['county_id'], torch.Tensor):
                    batch['county_id'] = torch.tensor(batch['county_id'], dtype=torch.long).to(device)
            except Exception as e:
                logger.error(f"Validation batch device transfer error: {str(e)}")
                continue

            try:
                # Move all tensors in the batch to the current device
                batch = {k: v.to(device) for k, v in batch.items()}

                # Forward pass
                predictions = model(batch['hist_annual'], batch['hist_monthly'], batch['current_daily'],
                                    batch['county_id'], batch['static'])

                # Compute loss
                loss = criterion(predictions.squeeze(), batch['target'])
                total_loss += loss.item()
                valid_batches += 1

                # Update total metrics
                total_metrics.update(predictions.cpu().numpy(),
                                     batch['target'].cpu().numpy())

                # Update county-wise metrics
                county_ids = batch['county_id'].cpu().numpy().flatten()
                preds = predictions.cpu().numpy()
                targets = batch['target'].cpu().numpy()

                for i, county_id in enumerate(county_ids):
                    if county_id not in county_metrics:
                        county_metrics[county_id] = MetricsCalculator(target_scaler=target_scaler)
                    county_metrics[county_id].update(preds[i:i + 1], targets[i:i + 1])

            except Exception as e:
                logger.error(f"Testing error: {str(e)}")
                continue

    if valid_batches == 0:
        logger.error("No valid test batches!")
        return float('inf'), {}, {}

    # Compute average loss
    avg_loss = total_loss / valid_batches
    total_metrics = total_metrics.compute(denormalize=True)

    # Compute county-wise metrics
    county_results = {}
    for county_id, metrics in county_metrics.items():
        county_results[county_id] = metrics.compute(denormalize=True)

    # Log overall results
    logger.info("=" * 50)
    logger.info("Test Results Summary:")
    logger.info(f"Test Loss: {avg_loss:.4f}")

    # Define key metrics
    key_metrics = ['rmse', 'r2', 'mae', 'pearson', 'mape']
    missing_metrics = [m for m in key_metrics if m not in total_metrics]

    if missing_metrics:
        logger.warning(f"Warning: Missing metrics {missing_metrics}, please check the metrics computation!")

    # Log all available metrics
    for metric, value in total_metrics.items():
        if not np.isnan(value):
            logger.info(f"{metric.upper()}: {value:.4f}")

    # Log county-wise results
    logger.info("\nCounty-wise Test Metrics:")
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
    device = torch.device(f"cuda:{config['system']['gpu']}"
                          if torch.cuda.is_available() and config['system']['gpu'] != -1
                          else "cpu")
    logger = setup_logging(config['system']['output_dir'])

    # Log configuration
    logger.info(f"Dataset path: {config['data']['dataset_path']}")
    for key, value in config.items():
        logger.info(f"{key}: {value}")

    # Load dataset
    dataset_path = config['data']['dataset_path']
    logger.info(f"Loading dataset: {dataset_path}")
    dataset = load_processed_dataset(dataset_path)

    # Log device information
    logger.info(f"Model will use device: {device}")
    logger.info(f"static_feat_matrix device: {dataset['static_feat_matrix'].device}")
    logger.info(f"geo_adj device: {dataset['geo_adj'].device}")

    # Detailed dataset content logging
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

    # Convert geo_adj to Tensor
    if isinstance(dataset['geo_adj'], np.ndarray):
        geo_adj = torch.tensor(dataset['geo_adj'], dtype=torch.float32)
        dataset['geo_adj'] = geo_adj
        logger.info(f"geo_adj converted to torch.Tensor, shape: {geo_adj.shape}")
    elif torch.is_tensor(dataset['geo_adj']):
        logger.info(f"geo_adj is already a torch.Tensor, shape: {dataset['geo_adj'].shape}")
    else:
        logger.error(f"Invalid geo_adj format, expected ndarray or Tensor, got {type(dataset['geo_adj'])}")
        return

    # Dataset structure check
    logger.info("\nDataset structure check:")
    logger.info(f"geo_adj type: {type(dataset['geo_adj'])}")
    logger.info(f"geo_adj shape: {dataset['geo_adj'].shape}")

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

        train_loader = loaders['train']
        val_loader = loaders['val']
        test_loader = loaders['test']

        # Check if the data loaders are valid
        if len(train_loader.dataset) == 0:
            logger.error("Training dataset is empty!")
            return

        # Try loading a sample
        try:
            sample = next(iter(train_loader))
            logger.info(f"Successfully loaded batch, type: {type(sample)}")
            if isinstance(sample, dict):
                logger.info(f"Batch contains keys: {list(sample.keys())}")

                # Check device of the first batch
                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        logger.info(f"Batch field '{key}' device: {value.device} shape: {value.shape}")
                    else:
                        logger.info(f"Batch field '{key}' type: {type(value)}")
        except Exception as e:
            logger.error(f"Error loading sample: {e}")
            return
    except Exception as e:
        logger.error(f"Error creating data loaders: {e}")
        return

    # Model initialization
    model = create_model(config, dataset, device)

    # Loss function
    criterion = nn.HuberLoss()

    # Optimizer and learning rate scheduler
    optimizer, scheduler = create_optimizer(model, config)

    # Early stopping mechanism
    early_stopping = EarlyStopping(
        patience=config['training']['patience'],
        delta=config['training']['delta'],
        verbose=True
    )

    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(config['system']['output_dir'], 'logs'))

    # Training loop
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    # Gradient accumulation steps
    accumulation_steps = 4 if config['training']['batch_size'] < 16 else 1

    # Log configured number of epochs
    logger.info(f"Configured number of epochs: {config['training']['epochs']}")

    for epoch in range(config['training']['epochs']):
        logger.info(f"Starting training epoch {epoch + 1}/{config['training']['epochs']}")

        # Training phase
        # Get target scaler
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

        # Save regular checkpoints
        if epoch % 5 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, config, is_best=False)

    # Load best model
    model = early_stopping.load_best_model(model)

    # Save the full state of the best model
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
    logging.info(f"Saved best model full state to {best_model_path}, validation loss: {early_stopping.val_loss_min:.4f}")

    # Test the model
    test_loss, total_test_metrics, county_test_metrics = test_model(
        model, test_loader, criterion, device, logger, target_scaler
    )

    # Save final results
    save_results(config, train_losses, val_losses, total_test_metrics, county_test_metrics)

    # Visualization
    plot_loss_curves(train_losses, val_losses, config['system']['output_dir'])

    # Visualize adjacency matrix (if the model has a graph_learner)
    try:
        if hasattr(model, 'graph_learner'):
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

    # Text results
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

        f.write("\nTotal Test Metrics:\n")
        for metric, value in test_metrics.items():
            if not np.isnan(value):
                f.write(f"  {metric.upper()}: {value:.4f}\n")
            else:
                f.write(f"  {metric.upper()}: NaN\n")

        # If county test metrics are provided, write them to file
        if county_test_metrics:
            f.write("\nCounty Test Metrics:\n")
            for county_id in sorted(county_test_metrics.keys()):
                metrics = county_test_metrics[county_id]
                f.write(f"\nCounty {county_id}:\n")
                for metric in ['rmse', 'r2', 'mae', 'pearson', 'mape']:
                    if metric in metrics and not np.isnan(metrics[metric]):
                        f.write(f"    {metric.upper()}: {metrics[metric]:.4f}\n")
                    else:
                        f.write(f"    {metric.upper()}: NaN\n")

    # Save total test metrics as JSON
    total_json_path = os.path.join(config['system']['output_dir'], 'test_metrics.json')
    with open(total_json_path, 'w') as f:
        json.dump(test_metrics, f, indent=4)

    # If county test metrics are provided, save them as JSON
    if county_test_metrics:
        county_json_path = os.path.join(config['system']['output_dir'], 'county_test_metrics.json')
        # Convert county_test_metrics' int64 keys to regular int
        converted_county_metrics = {int(county_id): metrics for county_id, metrics in county_test_metrics.items()}
        with open(county_json_path, 'w') as f:
            json.dump(converted_county_metrics, f, indent=4)

    logging.info(f"Results saved to {result_path}, {total_json_path}")
    if county_test_metrics:
        logging.info(f"County test metrics saved to {county_json_path}")


if __name__ == "__main__":
    print("Starting to get configuration...")
    # Set command line arguments to use the specified configuration file
    import sys

    sys.argv.extend(['--config', os.path.join(os.path.dirname(__file__), 'config.json')])
    config = get_config()  # Get the configuration
    print(f"Using configuration - epochs: {config['training']['epochs']}")
    print(f"Using configuration - model type: {config['model']['type']}")
    print(f"Complete configuration: {config}")

    try:
        main(config)  # Main training function
    except Exception as e:
        import traceback

        logging.error("Error occurred during training:")
        traceback.print_exc()  # Output detailed error stack trace
        # Attempt to save error information
        error_log_path = os.path.join(config['system']['output_dir'],
                                      'error.log') if 'system' in config else 'error.log'
        with open(error_log_path, 'w') as f:
            traceback.print_exc(file=f)
        logging.error(f"Error details saved to {error_log_path}")
