import torch
import numpy as np
from scipy.stats import pearsonr


class MetricsCalculator:
    def __init__(self, target_scaler=None):
        self.predictions = []
        self.targets = []
        self.target_scaler = target_scaler

    """Compute and track evaluation metrics"""

    def update(self, preds, targets):
        """Update batch results"""
        # Ensure inputs are numpy arrays
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        self.predictions.extend(preds.flatten().tolist())
        self.targets.extend(targets.flatten().tolist())

    def compute(self, denormalize=False):
        """Compute all metrics"""
        try:
            if len(self.predictions) == 0 or len(self.targets) == 0:
                print("Warning: No predictions or targets available to compute metrics")
                return {}

            preds = np.array(self.predictions)
            targets = np.array(self.targets)

            # Denormalize
            if denormalize and self.target_scaler is not None:
                # Ensure preds and targets are 2D arrays
                if preds.ndim == 1:
                    preds = preds.reshape(-1, 1)
                if targets.ndim == 1:
                    targets = targets.reshape(-1, 1)

                # Denormalize
                preds = self.target_scaler.inverse_transform(preds).flatten()
                targets = self.target_scaler.inverse_transform(targets).flatten()
                print("Denormalization applied to the original scale")

            # Ensure consistent lengths
            if len(preds) != len(targets):
                print(f"Warning: Prediction ({len(preds)}) and target ({len(targets)}) lengths are inconsistent")
                min_len = min(len(preds), len(targets))
                preds = preds[:min_len]
                targets = targets[:min_len]

            # Compute basic metrics
            mse = np.mean((preds - targets) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(preds - targets))

            # Compute R² - handle case of zero denominator
            ss_total = np.sum((targets - np.mean(targets)) ** 2)
            if ss_total < 1e-10:  # Prevent division by zero
                r2 = float('nan')  # Invalid value
            else:
                ss_residual = np.sum((targets - preds) ** 2)
                r2 = 1 - (ss_residual / ss_total)

            # Pearson correlation coefficient
            if len(preds) < 2:
                print(f"Warning: Insufficient samples ({len(preds)}) to compute Pearson correlation")
                pearson_corr = float('nan')
            else:
                pearson_corr, _ = pearsonr(preds, targets)

            # Mean absolute percentage error - handle zero denominator
            abs_targets = np.abs(targets)
            valid_idx = abs_targets > 1e-8  # Ignore target values close to zero
            if np.any(valid_idx):
                mape = np.mean(np.abs((targets[valid_idx] - preds[valid_idx]) / abs_targets[valid_idx])) * 100
            else:
                mape = float('nan')

            # Compute other statistics
            stats = {
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'pearson': pearson_corr,
                'mape': mape,
                'max_pred': np.max(preds),
                'min_pred': np.min(preds),
                'median_pred': np.median(preds),
                'std_pred': np.std(preds),
                'max_target': np.max(targets),
                'min_target': np.min(targets),
                'median_target': np.median(targets),
                'std_target': np.std(targets),
                'num_samples': len(preds)
            }

            # Add absolute error percentiles
            errors = np.abs(preds - targets)
            for percentile in [10, 25, 50, 75, 90]:
                stats[f'ae_{percentile}'] = np.percentile(errors, percentile)

            return stats

        except Exception as e:
            print(f"Error while computing metrics: {str(e)}")
            return {}

    def reset(self):
        """Reset metrics"""
        self.predictions = []
        self.targets = []
