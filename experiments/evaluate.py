import os
import torch
import json
import numpy as np
from utils.config import get_config
from utils.visualization import plot_predictions_vs_actuals
from utils.data_loader import load_processed_dataset, create_data_loaders
from models.predictor import MultiScaleYieldPredictor


def evaluate_model(config, model_path, dataset_path, output_dir):

    gpu_id = config['system']['gpu']
    if gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")


    dataset = load_processed_dataset(dataset_path)
    _, _, test_loader = create_data_loaders(
        dataset,
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers']
    )


    id_to_idx = {county_id: idx for idx, county_id in enumerate(dataset['county_ids'])}
    
    model = MultiScaleYieldPredictor(
        num_counties=len(dataset['county_ids']),
        annual_feat_dim=dataset['feature_dims']['annual'],
        monthly_feat_dim=dataset['feature_dims']['monthly'],
        daily_feat_dim=dataset['feature_dims']['daily'],
        hidden_dim=config['model']['hidden_dim'],
        num_gnn_layers=config['model']['num_gnn_layers'],
        static_feat_matrix=dataset['static_feat_matrix'],
        geo_adj=dataset['geo_adj'],
        id_to_idx=id_to_idx
    ).to(device)

    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()


    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in test_loader:
            hist_annual = batch['hist_annual'].to(device)
            hist_monthly = batch['hist_monthly'].to(device)
            current_daily = batch['current_daily'].to(device)
            county_ids = batch['county_id'].to(device)
            targets = batch['target'].to(device)

            predictions = model(hist_annual, hist_monthly, current_daily, county_ids)

            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.unsqueeze(-1).cpu().numpy())


    predictions = np.concatenate(all_predictions).flatten()
    targets = np.concatenate(all_targets).flatten()


    from utils.metrics import MetricsCalculator
    metrics_calculator = MetricsCalculator()
    metrics_calculator.update(predictions, targets)
    metrics = metrics_calculator.compute()


    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    plot_predictions_vs_actuals(predictions, targets, output_dir)

    print("Evaluation Results:")

    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:.4f}")

    return metrics


if __name__ == "__main__":
    config = get_config()
    model_path = os.path.join(config['system']['output_dir'], 'best_model.pth')
    dataset_path = config['data']['dataset_path']
    output_dir = os.path.join(config['system']['output_dir'], 'evaluation')

    evaluate_model(config, model_path, dataset_path, output_dir)