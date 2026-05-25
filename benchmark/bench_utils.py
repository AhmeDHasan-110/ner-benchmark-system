import os
import random
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from resources.config import RANDOM_SEED

def setup_benchmark_environment():
    """Sets up the environment for benchmarking by fixing random seeds and configuring CuDNN."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def save_test_results(dir_path: Path, metrics: dict, model_name: str):
    """Saves the test evaluation metrics to a text file.

    Args:
        dir_path (Path): Directory where the results file will be saved.
        metrics (dict): Dictionary containing the evaluation metrics.
        model_name (str): The name of the model being evaluated.
    """
    res_file = dir_path / 'test_results.txt'

    with open(res_file, 'w') as f:
        f.write(f'Evaluation results on the test set for: {model_name} model.\n\n')
        f.write('Loss: ' + str(metrics['loss']) + '\n')
        f.write('Entity f1score: ' + str(metrics['entity_f1score']) + '\n')
        f.write('Accuracy: ' + str(metrics['accuracy']) + '%' + '\n\n')
        f.write("Classification Report:\n")
        f.write(metrics['cls_report'])
    
    print(f'Evaluation metrics for {model_name} saved successfully.')

def plot_model_comparison(dict1, dict2, label1="BERT", label2="BiLSTM-CRF", cols=3, save_path=None):
    """Plots a grid of bar charts comparing numerical values from two dictionaries.

    Args:
        dict1 (dict): First dictionary of metrics (e.g., BERT results).
        dict2 (dict): Second dictionary of metrics (e.g., BiLSTM results).
        label1 (str, optional): Label for the first dictionary. Defaults to "BERT".
        label2 (str, optional): Label for the second dictionary. Defaults to "BiLSTM-CRF".
        cols (int, optional): Number of columns in the grid. Defaults to 3.
        save_path (str | Path, optional): Path to save the generated plot. Defaults to None.
    """
    keys = list(dict1.keys())
    n_metrics = len(keys)
    
    rows = math.ceil(n_metrics / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    colors = ['#468432', '#124170'] 
    
    for i, key in enumerate(keys):
        ax = axes[i]
        val1 = dict1.get(key, 0)
        val2 = dict2.get(key, 0)
        
        x_positions = [0.35, 0.65] 
        bars = ax.bar(x_positions, [val1, val2], color=colors, width=0.14)
        
        ax.set_xlim(0, 1) 
        ax.set_xticks([])
        
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9, fontweight='bold', color='#333333')
        
        if '/' in key:
            category, metric = key.split('/', 1)
            ax.set_title(category, fontsize=12, pad=22, fontweight='medium', color='#222222')
            ax.text(0.5, 1.04, metric, transform=ax.transAxes, ha='center', va='bottom', fontsize=9, color='#444444')
        else:
            ax.set_title(key, fontsize=11, pad=15)
        
        ax.set_yticks([]) 
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        max_val = max(val1, val2)
        ax.set_ylim(0, max_val * 1.2 if max_val > 0 else 1)
        
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.legend(bars, [label1, label2], loc='upper center', ncol=2, 
                bbox_to_anchor=(0.5, 1.05), frameon=False, fontsize=10)
    
    plt.tight_layout(h_pad=5.0, w_pad=3.0)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()