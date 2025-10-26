import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from matplotlib import font_manager

# Set font path
font_path = "C:/Windows/Fonts/times.ttf"  # Path to the Times New Roman font

# Use the font path to set the font
font_prop = font_manager.FontProperties(fname=font_path)

# Set the font for plotting to Times New Roman
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False  # Solve the issue of displaying negative signs


def plot_predictions_vs_actuals(predictions, targets, output_dir, r2, title='', filename='predictions_vs_actuals.png'):
    """Plot predictions vs actual values"""
    plt.figure(figsize=(10, 8))

    # Calculate errors
    errors = predictions - targets
    abs_errors = np.abs(errors)

    # Calculate regression line range
    min_val = min(np.min(predictions), np.min(targets))
    max_val = max(np.max(predictions), np.max(targets))
    range_val = max_val - min_val
    # Extend the range by 5% to make the plot more visually appealing
    min_val_extended = min_val - 0.05 * range_val
    max_val_extended = max_val + 0.05 * range_val

    # Plot scatter plot, color representing the magnitude of the error
    scatter = plt.scatter(targets, predictions, c=abs_errors, alpha=0.7, cmap='viridis')
    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Error (kg/ha)', fontsize=20)

    # Plot 1:1 line
    plt.plot([min_val_extended, max_val_extended], [min_val_extended, max_val_extended], 'r--', linewidth=2, label='1:1 line')

    # Plot reference lines for error <= 1000 kg/ha
    plt.plot([min_val_extended, max_val_extended], [min_val_extended+1000, max_val_extended+1000], 'b--', linewidth=1, label='error<=1000 kg/ha')
    plt.plot([min_val_extended, max_val_extended], [min_val_extended-1000, max_val_extended-1000], 'b--', linewidth=1)

    # Set axis labels (no bold)
    plt.xlabel('Official yield records (kg/ha)', fontsize=22)
    plt.ylabel('Estimation yield (kg/ha)', fontsize=22)
    plt.grid(True, linestyle='--', alpha=0.7)

    # Get model name and add it to the legend
    model_name = title.split(' ')[0] if title else 'Model'
    # Create an invisible proxy artist to display model name in the legend
    import matplotlib.lines as mlines
    model_proxy = mlines.Line2D([], [], color='none', label=model_name)
    # Get current legend items and add model name
    handles, labels = plt.gca().get_legend_handles_labels()
    handles.append(model_proxy)
    labels.append(model_name)
    plt.legend(handles, labels, loc='upper left', fontsize=22)  # Legend font size

    # Add evaluation metrics (passed from evaluation script)
    from sklearn.metrics import mean_squared_error
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    # Force format the input R² value to 4 decimal places to ensure trailing zeros are displayed
    r2_formatted = '{0:.4f}'.format(r2)
    text_str = f'R² = {r2_formatted}\nRMSE = {rmse:.2f} kg/ha'
    print(f'Text to be rendered: {text_str}')
    # Adjust text position and font size to ensure the 4 decimal places are fully visible
    plt.text(0.5, 0.05, f'R² = {r2_formatted}\nRMSE = {rmse:.2f} kg/ha',
             transform=plt.gca().transAxes, fontsize=20, verticalalignment='bottom',
             fontname='monospace',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, pad=0.8))

    # Set axis tick font size
    plt.xticks(fontsize=20)  # X-axis tick font size
    plt.yticks(fontsize=20)  # Y-axis tick font size

    # Ensure the image is saved with a high enough dpi to clearly display decimals
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=600, bbox_inches='tight')

    # Save image
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def plot_loss_curves(train_losses, val_losses, output_dir):
    """Plot training and validation loss curves"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Save image
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'loss_curves.png'))
    plt.close()


def visualize_adjacency_matrix(adj_matrix, output_dir, title='Adjacency Matrix'):
    """Visualize adjacency matrix"""
    plt.figure(figsize=(12, 10))
    plt.imshow(adj_matrix.detach().cpu().numpy(), cmap='viridis')

    plt.colorbar()
    plt.title(title)

    # Save image
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'adjacency_matrix.png'))
    plt.close()


def plot_error_distribution(predictions, targets, output_dir, title='Error Distribution', filename='error_distribution.png'):
    """Plot error distribution"""
    errors = predictions - targets
    plt.figure(figsize=(10, 6))
    # Add border line and specify color
    plt.hist(errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    # Add vertical line at x=0
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title(title)
    # Set grid line style
    plt.grid(True, linestyle='--', alpha=0.7)
    # Ensure elements do not overlap
    plt.tight_layout()

    # Save image
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()
