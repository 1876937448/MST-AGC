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
from sklearn.model_selection import LeaveOneGroupOut
import pandas as pd

# Add the project root directory to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../../'))
sys.path.append(project_root)

from models.predictor import MultiScaleYieldPredictor
from utils.data_loader import create_data_loaders
from utils.visualization import plot_predictions_vs_actuals
from utils.metrics import MetricsCalculator
from utils.early_stopping import EarlyStopping

# Set font for plotting - prioritize using English fonts
plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "FreeSans", "Arial Unicode MS"]
plt.rcParams['axes.unicode_minus'] = False  # Correctly display minus signs


class LeaveOneYearOutCV:
    def __init__(self, config_path, save_dir):
        self.config_path = config_path
        self.save_dir = save_dir
        self.config = self.load_config()
        self.dataset_dict = self.load_dataset()
        self.years = self.get_unique_years()
        self.device = self.set_device()
        self.results = {}
        self.metrics_history = {}

        # Create save directory if it doesn't exist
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

    def get_unique_years(self):
        # Extract year information from the dataset
        if 'year' in self.dataset_dict['train'][0]:
            all_years = [item['year'] for item in self.dataset_dict['train']] + \
                        [item['year'] for item in self.dataset_dict['val']] + \
                        [item['year'] for item in self.dataset_dict['test']]
        else:
            # If no direct year information is found, assume the data is in chronological order
            print("Warning: No year information found in dataset, using index instead")
            total_samples = len(self.dataset_dict['train']) + len(self.dataset_dict['val']) + len(
                self.dataset_dict['test'])
            all_years = list(range(2011, 2011 + total_samples // 82))  # Assuming 82 counties' data per year

        unique_years = sorted(list(set(all_years)))
        print(f"Unique years: {unique_years}")
        return unique_years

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

    def split_data_by_year(self, year):
        # Create training, validation, and test sets for leave-one-year-out cross-validation
        train_indices = []
        val_indices = []
        test_indices = []

        # Combine all data
        all_data = self.dataset_dict['train'] + self.dataset_dict['val'] + self.dataset_dict['test']

        # Split by year
        for idx, item in enumerate(all_data):
            if 'year' in item:
                item_year = item['year']
            else:
                # Temporary workaround
                item_year = 2011 + idx // 82

            if item_year == year:
                test_indices.append(idx)
            else:
                # All years except the left-out year are used for training
                train_indices.append(idx)

        # Split a portion of the training data for validation (10% as validation set)
        val_split = 0.1
        val_size = int(len(train_indices) * val_split)
        np.random.shuffle(train_indices)
        val_indices = train_indices[:val_size]
        train_indices = train_indices[val_size:]

        # Create subsets
        train_dataset = Subset(all_data, train_indices)
        val_dataset = Subset(all_data, val_indices)
        test_dataset = Subset(all_data, test_indices)

        print(
            f"Year {year}: Training set size={len(train_dataset)}, Validation set size={len(val_dataset)}, Test set size={len(test_dataset)}")

        # Check if the training set is empty
        if len(train_dataset) == 0:
            raise ValueError(
                f"Training set is empty! The left-out year {year} may be the earliest year in the dataset with insufficient historical data.")

        return train_dataset, val_dataset, test_dataset

    def train_model(self, model, train_loader, val_loader, year):
        # Set training parameters
        epochs = self.config['training']['epochs']
        lr = self.config['training']['lr']
        weight_decay = self.config['training']['weight_decay']
        patience = self.config['training']['patience']

        # Define optimizer and loss function
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        # Ensure the save directory exists
        year_save_dir = os.path.join(self.save_dir, f'year_{year}')
        if not os.path.exists(year_save_dir):
            os.makedirs(year_save_dir)
            print(f"Created year save directory: {year_save_dir}")

        # Manually implement early stopping logic
        best_val_loss = float('inf')
        model_path = os.path.join(year_save_dir, 'best_model.pth')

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
                f'Year {year} - Epoch {epoch + 1}/{epochs}, Training loss: {train_loss:.4f}, Validation loss: {val_loss:.4f}')

            # Since the early stopping implementation doesn't match, we manually save the best model
            if epoch == 0 or val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict()
                # Save the best model
                model_path = os.path.join(year_save_dir, 'best_model.pth')
                torch.save(best_model_state, model_path)
                print(f"Epoch {epoch + 1}: Saving new best model, Validation loss: {val_loss:.4f}")

        # Load the best model
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded best model: {model_path}")

        return model

    def evaluate_model(self, model, test_loader, target_scaler=None):
        model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:

                hist_annual = batch['hist_annual'].to(self.device).float()
                hist_monthly = batch['hist_monthly'].to(self.device).float()
                current_daily = batch['current_daily'].to(self.device).float()
                county_ids = batch['county_id'].to(self.device)
                target = batch['target'].to(self.device).float()
                
                output = model(hist_annual, hist_monthly, current_daily, county_ids)
                

                all_predictions.append(output.cpu().numpy())
                all_targets.append(target.cpu().numpy())
        

        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        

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

        years = list(self.metrics_history.keys())
        r2_scores = [self.metrics_history[year]['r2'] for year in years]
        rmse_scores = [self.metrics_history[year]['rmse'] for year in years]
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        

        color = 'tab:blue'
        ax1.set_xlabel('Year')
        ax1.set_ylabel('R²', color=color)
        ax1.plot(years, r2_scores, 'o-', color=color, label='R²')
        ax1.tick_params(axis='y', labelcolor=color)
        

        ax2 = ax1.twinx()
        color = 'tab:orange'
        ax2.set_ylabel('RMSE (kg/ha)', color=color)
        ax2.plot(years, rmse_scores, 's-', color=color, label='RMSE')
        ax2.tick_params(axis='y', labelcolor=color)
        

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
        
        plt.title('Model Performance Across Years')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'yearly_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Yearly performance plot saved to {os.path.join(self.save_dir, 'yearly_performance.png')}")
        

        avg_metrics = {
            'mae': np.mean([self.metrics_history[year]['mae'] for year in years]),
            'rmse': np.mean([self.metrics_history[year]['rmse'] for year in years]),
            'r2': np.mean([self.metrics_history[year]['r2'] for year in years]),
            'pearson': np.mean([self.metrics_history[year]['pearson'] for year in years]),
            'mape': np.mean([self.metrics_history[year]['mape'] for year in years])
        }
        
        print("Leave-One-Year-Out Cross-Validation Average Metrics:")
        print(f"MAE: {avg_metrics['mae']:.4f}")
        print(f"RMSE: {avg_metrics['rmse']:.4f}")
        print(f"R²: {avg_metrics['r2']:.4f}")
        print(f"Pearson Correlation: {avg_metrics['pearson']:.4f}")
        print(f"MAPE: {avg_metrics['mape']:.2f}%")
        

        with open(os.path.join(self.save_dir, 'cv_metrics_summary.json'), 'w') as f:
            json.dump(avg_metrics, f, indent=4)
        
        print(f"Cross-validation metrics summary saved to {os.path.join(self.save_dir, 'cv_metrics_summary.json')}")

    def run(self):

        for year in self.years:
            print(f"\n===== Starting Leave-One-Year-Out Cross-Validation - Year Left Out: {year} =====")
            

            train_dataset, val_dataset, test_dataset = self.split_data_by_year(year)
            

            batch_size = self.config['training']['batch_size']
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
            

            model = self.create_model()
            model.to(self.device)
            

            model = self.train_model(model, train_loader, val_loader, year)
            

            target_scaler = self.dataset_dict['target_scaler']
            predictions, targets, metrics = self.evaluate_model(model, test_loader, target_scaler=target_scaler)
            

            self.metrics_history[year] = metrics
            

            predictions_real = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
            targets_real = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()
            

            year_save_dir = os.path.join(self.save_dir, f'year_{year}')
            if not os.path.exists(year_save_dir):
                os.makedirs(year_save_dir)
            

            np.save(os.path.join(year_save_dir, 'predictions.npy'), predictions_real)
            np.save(os.path.join(year_save_dir, 'targets.npy'), targets_real)
            

            with open(os.path.join(year_save_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=4)
            

            plot_predictions_vs_actuals(
                predictions_real, 
                targets_real, 
                year_save_dir, 
                metrics['r2'],
                title=f'AgroGNN {year} Predicted vs Actual Yield',
                filename=f'agro_gnn_{year}_predictions_vs_actuals.png'
            )
            

            self.plot_error_distribution(
                predictions_real, 
                targets_real, 
                os.path.join(year_save_dir, f'agro_gnn_{year}_error_distribution.png'), 
                model_name='AgroGNN'
            )
            
            print(f"===== Completed Leave-One-Year-Out Cross-Validation - Year Left Out: {year} =====")
        

        self.visualize_cv_results()
        
        print("\nAll Leave-One-Year-Out Cross-Validation Completed!")


def main():

    config_path = os.path.join(current_dir, 'config.json')
    save_dir = os.path.join(current_dir, 'leave_one_year_out_cv')
    

    cv = LeaveOneYearOutCV(config_path, save_dir)
    cv.run()


if __name__ == '__main__':
    main()