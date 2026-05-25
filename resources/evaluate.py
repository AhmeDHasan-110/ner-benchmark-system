import numpy as np
import matplotlib.pyplot as plt
import math
import torch
from seqeval.metrics import f1_score, accuracy_score, classification_report


def calc_metrics(labels, preds, total_loss, strlabels, loss_divisor):
    """Calculates evaluation metrics including loss, accuracy, and F1-score.

    Args:
        labels (list of lists): True labels for each sequence.
        preds (list of lists): Predicted labels or indices for each sequence.
        total_loss (float): Total accumulated loss.
        strlabels (dict or list): Mapping from label index to string label.
        loss_divisor (int or float): Value to divide total_loss by to get the average.

    Returns:
        dict: A dictionary containing 'loss', 'accuracy', 'entity_f1score',
            and 'cls_report' (classification report string).
    """
    loss = total_loss / loss_divisor
    
    preds = [[strlabels[idx] for idx in seq_pred] for seq_pred in preds]
    
    accuracy = accuracy_score(labels, preds)
    entity_f1score = f1_score(labels, preds) # the "micro" entity-level f1 score
    cls_report = classification_report(labels, preds)

    return {
        'loss' : np.round(loss, 4), 
        'accuracy' : np.round(accuracy * 100, 2), 
        'entity_f1score' : np.round(entity_f1score, 4), 
        'cls_report' : cls_report 
    }

def evaluate_model(model, dataloader, device, model_name, print_results = True):
    """Evaluates a given model on a dataset using its dataloader.

    Args:
        model (torch.nn.Module): The model to evaluate.
        dataloader (DataLoader): DataLoader providing the evaluation data.
        device (torch.device): Device to run evaluation on.
        model_name (str): The name of the model ('bert' or 'bilstm_crf').
        print_results (bool, optional): Whether to print metrics to stdout. Defaults to True.

    Returns:
        dict: The computed evaluation metrics.
    """
    model.eval()
    model.to(device)

    if model_name == 'bert':
        all_labels, all_preds, total_loss = _evaluate_bert(model, dataloader, device)
    else:
        all_labels, all_preds, total_loss = _evaluate_bilstm_crf(model, dataloader)

    metrics = calc_metrics(
        all_labels, all_preds, 
        total_loss, dataloader.dataset.strlabels,
        dataloader.dataset.total_num_tokens if model_name == 'bert' else len(all_preds)
    )

    if print_results:
        print(
f'Evaluation results -> \
loss: {metrics["loss"]}  |  \
accuracy: {metrics["accuracy"]}%  |  \
entity-f1score: {metrics["entity_f1score"]}\n'
)
        
        print(f'Detailed evaluation report:\n\n {metrics["cls_report"]}')

    return metrics


def _evaluate_bert(model, dataloader, device):
    """Internal function to evaluate the BERT model.

    Args:
        model (torch.nn.Module): The BERT model.
        dataloader (DataLoader): DataLoader for evaluation data.
        device (torch.device): The device to run evaluation on.

    Returns:
        tuple: (all_labels, all_preds, total_loss) where labels and preds are lists of sequences.
    """
    all_labels, all_preds = [], []
    total_loss = 0
    
    with torch.inference_mode():
        for batch in dataloader:
            label_names = batch.pop('label_names')
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(**batch)
        
            labels_mask = (batch['labels'] != -100)
            
            total_loss += (outputs.loss.item() * labels_mask.sum().item())
    
            preds = torch.argmax(outputs.logits, dim=2)
            
            all_labels.extend(label_names)
            all_preds.extend([seq_preds[seq_mask].tolist() for seq_preds, seq_mask in zip(preds, labels_mask)])

    return all_labels, all_preds, total_loss

def _evaluate_bilstm_crf(model, dataloader):
    """Internal function to evaluate the BiLSTM-CRF model.

    Args:
        model (torch.nn.Module): The BiLSTM-CRF model.
        dataloader (DataLoader): DataLoader for evaluation data.

    Returns:
        tuple: (all_labels, all_preds, total_loss) where labels and preds are lists of sequences.
    """
    all_labels, all_preds = [], []
    total_loss = 0
    
    with torch.inference_mode():
        for batch in dataloader:
            tag_names = batch.pop('label_names')
            loss, preds = model(**batch)

            total_loss += (loss.item() * len(batch['labels']))

            all_labels.extend(tag_names)
            all_preds.extend(preds)

    return all_labels, all_preds, total_loss

def plot_training_metrics(metrics, names, figsize=(12, 9), title="Training Metrics", save_path=None):
    """Plots multiple metric lists in a grid layout.

    Args:
        metrics (list of lists): A list containing lists of metric values per epoch 
            (e.g., [[0.9, 0.7], [0.6, 0.8]]).
        names (list of str): Names corresponding to each metric list.
        figsize (tuple, optional): Figure size for the plot. Defaults to (12, 9).
        title (str, optional): Main figure title. Defaults to "Training Metrics".
        save_path (str or Path, optional): Path to save the plot. Defaults to None.
    """
    plt.style.use('grayscale')

    if len(metrics) != len(names):
        raise ValueError("metrics and names must have the same length")

    n = len(metrics)

    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (values, name) in enumerate(zip(metrics, names)):
        ax = axes[i]

        epochs = range(1, len(values) + 1)

        ax.plot(epochs, values, marker='o', linewidth=1.5, color='r')

        ax.set_title(name, fontsize=13)
        ax.set_xlabel("Epoch", fontsize=12)
        # ax.set_ylabel(name)

        ax.grid(True, linestyle='--', alpha=0.6)

    for j in range(n, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()