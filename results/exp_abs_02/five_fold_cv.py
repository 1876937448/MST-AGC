import os
import sys
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import shutil
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import pandas as pd

# Add project root directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../../'))
sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from utils.data_loader import create_data_loaders
from utils.visualization import plot_predictions_vs_actuals
from utils.metrics import MetricsCalculator
from utils.early_stopping import EarlyStopping

# Set font display - prefer using English fonts
plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "FreeSans", "Arial Unicode MS"]
plt.rcParams['axes.unicode_minus'] = False  # Correctly display negative sign


class FiveFoldCV:
    def __init__(self, config_path, save_dir):
        self.config_path = config_path
        self.save_dir = save_dir
        self.config = self.load_config()
        self.dataset_dict = self.load_dataset()
        self.device = self.set_device()
        self.results = {}
        self.metrics_history = {}
        self.num_folds = 5  # 5-fold cross-validation

        # Create save directory
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            print(f"Created save directory: {self.save_dir}")

    def load_config(self):
        with open(self.config_path, 'r') as f:
            config = json.load(f)
        print(f"Loaded config: {self.config_path}")
        return config

    def load_dataset(self):
        dataset_path = self.config['data']['dataset_path']
        print(f"Loading dataset: {dataset_path}")
        with open(dataset_path, 'rb') as f:
            dataset_dict = pickle.load(f)
        print(f"Dataset keys: {list(dataset_dict.keys())}")
        return dataset_dict

    def set_device(self):
        device = torch.device('cuda' if torch.cuda.is_available() and self.config['system']['gpu'] != -1 else 'cpu')
        print(f"Using device: {device}")
        return device

    def create_model(self):
        model_params = self.config['model']

        # Get necessary information from the dataset
        static_feat_matrix = self.dataset_dict['static_feat_matrix']
        id_to_idx = self.dataset_dict['id_to_idx']
        num_counties = len(id_to_idx)

        # Get feature dimensions from feature_dims
        feature_dims = self.dataset_dict['feature_dims']
        annual_feat_dim = feature_dims['annual']
        monthly_feat_dim = feature_dims['monthly']
        daily_feat_dim = feature_dims['daily']

        # Geographical adjacency matrix
        geo_adj = self.dataset_dict['geo_adj']
        geo_adj = torch.tensor(geo_adj, dtype=torch.float32)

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

    def split_data_by_fold(self, all_data, train_indices, val_indices, test_indices):
        # Create training, validation, and test sets for cross-validation
        train_dataset = Subset(all_data, train_indices)
        val_dataset = Subset(all_data, val_indices)
        test_dataset = Subset(all_data, test_indices)

        print(
            f"Training set size={len(train_dataset)}, Validation set size={len(val_dataset)}, Test set size={len(test_dataset)}")

        # Check if the training set is empty
        if len(train_dataset) == 0:
            raise ValueError(f"Training set is empty! There might be an issue with data splitting.")

        return train_dataset, val_dataset, test_dataset

    def train_model(self, model, train_loader, val_loader, fold):
        # Set training parameters
        epochs = self.config['training']['epochs']
        lr = self.config['training']['lr']
        weight_decay = self.config['training']['weight_decay']
        patience = self.config['training']['patience']

        # Define optimizer and loss function
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        # Ensure save directory exists
        fold_save_dir = os.path.join(self.save_dir, f'fold_{fold}')
        if not os.path.exists(fold_save_dir):
            os.makedirs(fold_save_dir)
            print(f"Created fold save directory: {fold_save_dir}")

        # Implement early stopping logic manually
        best_val_loss = float('inf')
        model_path = os.path.join(fold_save_dir, 'best_model.pth')

        # Training loop
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0

            for batch in train_loader:
                # Move data to device and convert to Float type
                hist_annual = batch['hist_annual'].to(self.device).float()
                hist_monthly = batch['hist_monthly'].to(self.device).float()
                current_daily = batch['current_daily'].to(self.device).float()
                county_ids = batch['county_id'].to(self.device)
                target = batch['target'].to(self.device).float()

                # Forward pass
                output = model(hist_annual, hist_monthly, current_daily, county_ids)
                loss = criterion(output, target)

                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch['target'].size(0)

            # Compute average training loss
            train_loss = train_loss / len(train_loader.dataset)

            # Evaluate on validation set
            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for batch in val_loader:
                    hist_annual = batch['hist_annual'].to(self.device)
                    hist_monthly = batch['hist_monthly'].to(self.device)
                    current_daily = batch['current_daily'].to(self.device)
                    county_ids = batch['county_id'].to(self.device)
                    target = batch['target'].to(self.device)

                    output = model(hist_annual, hist_monthly, current_daily, county_ids)
                    loss = criterion(output, target)

                    val_loss += loss.item() * batch['target'].size(0)

            # Compute average validation loss
            val_loss = val_loss / len(val_loader.dataset)

            print(
                f'Fold {fold} - Epoch {epoch + 1}/{epochs}, Training loss: {train_loss:.4f}, Validation loss: {val_loss:.4f}')

            # Save best model
            if epoch == 0 or val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict()
                # Save best model
                model_path = os.path.join(fold_save_dir, 'best_model.pth')
                torch.save(best_model_state, model_path)
                print(f"Epoch {epoch + 1}: Saving new best model, Validation loss: {val_loss:.4f}")

        # Load best model
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded best model: {model_path}")

        return model

    def evaluate_model(self, model, test_loader, target_scaler=None):
        model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in test_loader:
                # Move data to device and convert to Float type
                hist_annual = batch['hist_annual'].to(self.device).float()
                hist_monthly = batch['hist_monthly'].to(self.device).float()
                current_daily = batch['current_daily'].to(self.device).float()
                county_ids = batch['county_id'].to(self.device)
                target = batch['target'].to(self.device).float()

                output = model(hist_annual, hist_monthly, current_daily, county_ids)

                # Collect predictions and target values
                all_predictions.append(output.cpu().numpy())
                all_targets.append(target.cpu().numpy())

        # Merge results from all batches
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        # Use MetricsCalculator to compute evaluation metrics
        metrics_calculator = MetricsCalculator(target_scaler=target_scaler)
        metrics_calculator.update(all_predictions, all_targets)
        metrics = metrics_calculator.compute(denormalize=True)

        return all_predictions, all_targets, metrics

    def plot_error_distribution(self, predictions, targets, save_path, model_name="Model"):
        errors = predictions - targets

        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title(f'{model_name} Error Distribution')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"Error distribution plot saved to {save_path}")

    def visualize_cv_results(self):
        # Create a performance comparison plot (consistent with the leave-one-out cross-validation plot style)
        folds = list(self.metrics_history.keys())
        r2_scores = [self.metrics_history[fold]['r2'] for fold in folds]
        rmse_scores = [self.metrics_history[fold]['rmse'] for fold in folds]

        # Set the same font and style settings as the leave-one-out cross-validation plot
        def set_font_for_plot():
            plt.rcParams['font.sans-serif'] = ['Arial']
            plt.rcParams['axes.unicode_minus'] = False
            plt.rcParams['figure.figsize'] = (12, 6)
            plt.rcParams['axes.labelcolor'] = 'black'  # Label color set to black
            plt.rcParams['xtick.color'] = 'black'  # X-axis tick color set to black
            plt.rcParams['ytick.color'] = 'black'  # Y-axis tick color set to black
            # Set uniform font and size for all text elements
            plt.rcParams['legend.fontsize'] = 10
            plt.rcParams['xtick.labelsize'] = 12
            plt.rcParams['ytick.labelsize'] = 12
            plt.rcParams['axes.titlesize'] = 12
            plt.rcParams['axes.labelsize'] = 12
            plt.rcParams['font.size'] = 12  # Set global default font size

        # Apply the style settings
        set_font_for_plot()
        plt.rcParams['axes.facecolor'] = 'white'  # Light background color
        plt.rcParams['figure.facecolor'] = 'white'  # Light background color

        # Create the plot
        fig, ax1 = plt.subplots(figsize=(12, 6))

        # R² Bar chart - using the same colors and style as the leave-one-out cross-validation plot
        bar_width = 0.4
        r2_color = '#7BAFD4'  # Light blue color, consistent with the leave-one-out cross-validation plot
        ax1.set_xlabel('Fold', color='black')
        ax1.set_ylabel('R² Score', color='black')
        ax1.bar(folds, r2_scores, width=bar_width, color=r2_color, label='R²', edgecolor='black', linewidth=1)
        ax1.set_ylim(0, 1.05)  # Set R² range 0-1.05, consistent with the leave-one-out cross-validation plot
        ax1.tick_params(axis='y', labelcolor='black')

        # Create a second Y-axis for RMSE
        ax2 = ax1.twinx()
        rmse_color = '#F4B183'  # Light orange color, consistent with the leave-one-out cross-validation plot
        ax2.set_ylabel('RMSE (kg/ha)', color='black')
        ax2.bar([x + bar_width for x in folds], rmse_scores, width=bar_width, color=rmse_color, label='RMSE',
                edgecolor='black', linewidth=1)
        ax2.set_ylim(0, 400)  # Set RMSE range 0-400 (adjust based on data range)
        ax2.tick_params(axis='y', labelcolor='black')

        # Set X-axis ticks, consistent with the leave-one-out cross-validation plot style
        plt.xticks([x + bar_width / 2 for x in folds], folds, color='black')

        # Merge legends, keeping the same position and style as the leave-one-out cross-validation plot
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

        # Remove title, consistent with the leave-one-out cross-validation plot
        # plt.title('Model Performance Across Folds')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'five_fold_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Five-fold performance plot saved to {os.path.join(self.save_dir, 'five_fold_performance.png')}")

        # Compute average metrics
        avg_metrics = {
            'mae': np.mean([self.metrics_history[fold]['mae'] for fold in folds]),
            'rmse': np.mean([self.metrics_history[fold]['rmse'] for fold in folds]),
            'r2': np.mean([self.metrics_history[fold]['r2'] for fold in folds]),
            'pearson': np.mean([self.metrics_history[fold]['pearson'] for fold in folds]),
            'mape': np.mean([self.metrics_history[fold]['mape'] for fold in folds])
        }

        print("Five-Fold Cross-Validation Average Metrics:")
        print(f"MAE: {avg_metrics['mae']:.4f}")
        print(f"RMSE: {avg_metrics['rmse']:.4f}")
        print(f"R²: {avg_metrics['r2']:.4f}")
        print(f"Pearson Correlation: {avg_metrics['pearson']:.4f}")
        print(f"MAPE: {avg_metrics['mape']:.2f}%")

        # Save average metrics to file
        with open(os.path.join(self.save_dir, 'five_fold_cv_metrics_summary.json'), 'w') as f:
            json.dump(avg_metrics, f, indent=4)

        # Save detailed metrics for each fold to file
        with open(os.path.join(self.save_dir, 'five_fold_cv_detailed_metrics.json'), 'w') as f:
            json.dump(self.metrics_history, f, indent=4)

        print(
            f"Cross-validation metrics summary saved to {os.path.join(self.save_dir, 'five_fold_cv_metrics_summary.json')}")
        print(
            f"Detailed cross-validation metrics saved to {os.path.join(self.save_dir, 'five_fold_cv_detailed_metrics.json')}")

    def run(self):
        # Merge all datasets
        all_data = self.dataset_dict['train'] + self.dataset_dict['val'] + self.dataset_dict['test']
        total_samples = len(all_data)
        print(f"Total samples for cross-validation: {total_samples}")

        # Create 5-fold cross-validation splitter
        kf = KFold(n_splits=self.num_folds, shuffle=True, random_state=42)

        # Perform cross-validation for each fold
        for fold, (train_val_indices, test_indices) in enumerate(kf.split(all_data), 1):
            print(f"\n===== Starting Five-Fold Cross-Validation - Fold {fold}/{self.num_folds} =====")

            # Further split the train+val dataset into a validation set (10% as validation)
            val_split = 0.1
            val_size = int(len(train_val_indices) * val_split)
            np.random.shuffle(train_val_indices)
            val_indices = train_val_indices[:val_size]
            train_indices = train_val_indices[val_size:]

            # Split the data by fold
            train_dataset, val_dataset, test_dataset = self.split_data_by_fold(
                all_data, train_indices, val_indices, test_indices
            )

            # Create data loaders
            batch_size = self.config['training']['batch_size']
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

            # Create the model
            model = self.create_model()
            model.to(self.device)

            # Train the model
            model = self.train_model(model, train_loader, val_loader, fold)

            # Evaluate the model
            target_scaler = self.dataset_dict['target_scaler']
            predictions, targets, metrics = self.evaluate_model(model, test_loader, target_scaler=target_scaler)

            # Save metrics
            self.metrics_history[fold] = metrics

            # Inverse transform using target_scaler to get values in the real scale
            predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
            targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

            # Save results
            fold_save_dir = os.path.join(self.save_dir, f'fold_{fold}')
            if not os.path.exists(fold_save_dir):
                os.makedirs(fold_save_dir)

            # Save predictions and targets
            np.save(os.path.join(fold_save_dir, 'predictions.npy'), predictions_real)
            np.save(os.path.join(fold_save_dir, 'targets.npy'), targets_real)

            # Save metrics to file
            with open(os.path.join(fold_save_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=4)

            # Plot predictions vs actual values
            plot_predictions_vs_actuals(
                predictions_real,
                targets_real,
                fold_save_dir,
                metrics['r2'],  # Add r2 parameter
                title=f'STAG-Net Fold {fold} Predicted vs Actual Yield',
                filename=f'stag_net_fold_{fold}_predictions_vs_actuals.png'
            )

            # Plot error distribution
            self.plot_error_distribution(
                predictions_real,
                targets_real,
                os.path.join(fold_save_dir, f'stag_net_fold_{fold}_error_distribution.png'),
                model_name='STAG-Net'
            )

            print(f"===== Completed Five-Fold Cross-Validation - Fold {fold}/{self.num_folds} =====")

        # Visualize cross-validation results
        self.visualize_cv_results()

        print("\nAll Five-Fold Cross-Validation Completed!")


class PretrainedModelFiveFoldCV(FiveFoldCV):
    def __init__(self, config_path, save_dir, model_path):
        super().__init__(config_path, save_dir)
        self.model_path = model_path

    def create_model(self):
        # Use the parent class's method to create the model
        model = super().create_model()

        # Load pretrained weights
        checkpoint = torch.load(self.model_path, map_location=self.device)
        # Try to extract the model state dictionary from the checkpoint
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded pretrained model weights: {self.model_path}")

        return model

    def train_model(self, model, train_loader, val_loader, fold):
        # For the pretrained model, we can choose to freeze some layers or fine-tune all layers
        # In this simplified version, we directly return the model with pretrained weights
        # without any further training
        print(f"Using pretrained model for Fold {fold}, no additional training")
        return model


# Main function - for standard 5-fold cross-validation
def run_standard_5fcv():
    # Configuration path
    config_path = os.path.join(current_dir, 'config.json')
    save_dir = os.path.join(current_dir, 'five_fold_cv')

    # Create and run 5-fold cross-validation
    cv = FiveFoldCV(config_path, save_dir)
    cv.run()


# Main function - for 5-fold cross-validation using pretrained model
def run_pretrained_5fcv():
    # Configuration path
    config_path = os.path.join(current_dir, 'config.json')
    save_dir = os.path.join(current_dir, 'pretrained_five_fold_cv')
    model_path = os.path.join(current_dir, 'best_model.pth')

    # Create and run 5-fold cross-validation using pretrained model
    cv = PretrainedModelFiveFoldCV(config_path, save_dir, model_path)
    cv.run()


def main():
    # Run 5-fold cross-validation with pretrained model to verify model robustness
    print("Running 5-fold cross-validation with pretrained model to verify model robustness")
    run_pretrained_5fcv()


if __name__ == '__main__':
    main()