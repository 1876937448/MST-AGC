import argparse
import os
import json
import logging
import argparse

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_config():
    """Get and parse configuration parameters"""
    parser = argparse.ArgumentParser(description='Agricultural Yield Prediction Model')

    # System parameters
    parser.add_argument('--output_dir', type=str, default='results/experiment',
                        help='Output directory')
    parser.add_argument('--gpu', type=int, default=-1, help='GPU ID, set to -1 to use CPU')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Data parameters
    parser.add_argument('--dataset_path', type=str,
                        default="/data/rhq/AgroGNN_prediction/data/processed_data/dataset_annual_climate_annual_seasonal_climate_annual_ndvi_annual_agri_inputs_monthly_climate_monthly_ndvi_daily_climate.pkl",
                        help='Dataset path')
    parser.add_argument('--data_aug', type=str, default='none',
                        choices=['none', 'crop_rotation', 'weather_perturb'],
                        help='Data augmentation strategy')
    parser.add_argument('--hist_len', type=int, default=3,
                        help='Length of historical data (in years)')

    # Validation strategy parameters
    parser.add_argument('--cv_type', type=str, default='none',
                        choices=['none', 'kfold', 'leave_one_year'],
                        help='Cross-validation type')
    parser.add_argument('--cv_folds', type=int, default=5,
                        help='Number of cross-validation folds')

    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden layer dimension')
    parser.add_argument('--num_gnn_layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--topk', type=int, default=15, help='Number of neighbors kept by the graph learner')
    parser.add_argument('--use_gat', action='store_true', help='Whether to use GAT instead of GCN')
    parser.add_argument('--temporal_encoder', type=str, default='default',
                        choices=['default', 'simplified'],
                        help='Type of temporal encoder: default or simplified')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd', 'rmsprop'],
                        help='Optimizer type')

    # Early stopping and learning rate adjustment
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--min_delta', type=float, default=0.001, help='Minimum improvement for early stopping')
    parser.add_argument('--lr_factor', type=float, default=0.5, help='Learning rate decay factor')
    parser.add_argument('--lr_patience', type=int, default=10, help='Learning rate decay patience')

    # Advanced parameters
    parser.add_argument('--ema_alpha', type=float, default=0.1, help='EMA update coefficient')
    parser.add_argument('--log_interval', type=int, default=100, help='Interval for logging')
    parser.add_argument('--save_interval', type=int, default=5, help='Interval for saving the model')

    # Configuration file override
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON configuration file (overrides other parameters)')

    # Add num_workers parameter
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loader')

    args = parser.parse_args()

    # Basic configuration
    config = {
        'system': {
            'output_dir': args.output_dir,
            'gpu': args.gpu,
            'seed': args.seed,
            'log_interval': args.log_interval,
            'save_interval': args.save_interval
        },
        'data': {
            'dataset_path': args.dataset_path,
            'augmentation': args.data_aug,
            'hist_len': args.hist_len,
            'cv_type': args.cv_type,
            'cv_folds': args.cv_folds
        },
        'model': {
            'type': 'basic_gcn',  # Default model type
            'hidden_dim': args.hidden_dim,
            'num_gnn_layers': args.num_gnn_layers,
            'topk': args.topk,
            'use_gat': args.use_gat,
            'temporal_encoder': 'default',
            'graph_learner': True,
            'fixed_graph': False,
            'ema_update': True,
            'county_adapter': True,
            'gnn_type': 'gcn'
        },
        'training': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'optimizer': args.optimizer,
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'patience': args.patience,
            'min_delta': args.min_delta,
            'lr_factor': args.lr_factor,
            'lr_patience': args.lr_patience,
            'ema_alpha': args.ema_alpha,
            'num_workers': args.num_workers  # Add num_workers parameter
        }
    }

    # Override with config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            file_config = json.load(f)
            logger.info(f"Loaded epochs from config file: {file_config.get('training', {}).get('epochs')}")
            logger.info(f"Loaded num_gnn_layers from config file: {file_config.get('model', {}).get('num_gnn_layers')}")
            # Deep merge configurations
            config = deep_merge(config, file_config)
            logger.info(f"After merge, epochs: {config['training']['epochs']}")
            logger.info(f"After merge, num_gnn_layers: {config['model']['num_gnn_layers']}")

    # Create output directory
    os.makedirs(config['system']['output_dir'], exist_ok=True)

    # Save final configuration
    config_path = os.path.join(config['system']['output_dir'], 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    return config

def deep_merge(base, update):
    """Deeply merge two configuration dictionaries"""
    result = base.copy()
    for key, value in update.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
