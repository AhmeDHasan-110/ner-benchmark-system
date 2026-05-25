import time
from tqdm import tqdm
from pathlib import Path
import os
from typing import Any
import torch

from .model import LstmCrfTokenClassifier
from .setup_bilstm_objs import get_train_objs
from resources.evaluate import evaluate_model
from resources.evaluate import plot_training_metrics
from resources.process_data import read_pickle_df
from resources.config import (
    get_config, 
    DEFAULT_DEVICE,
    MODELS_DIR, 
    WORD_PAD_ID, 
    CHAR_PAD_ID,
    CHARS,
    set_training_seed
    )

def train_bilstm_crf(
    model: LstmCrfTokenClassifier,
    optimizer: torch.optim.AdamW,
    dataloaders: dict,
    save_dir: Path,
    cp_name: str,
    device: Any = None,
    epochs: int = 5,
):
    """Trains the BiLSTM-CRF model for NER.

    Args:
        model (LstmCrfTokenClassifier): The BiLSTM-CRF model to train.
        optimizer (torch.optim.Optimizer): The optimizer for training.
        dataloaders (dict): A dictionary containing 'train_loader' and 'val_loader'.
        save_dir (Path): The directory to save the trained model checkpoint.
        cp_name (str): The filename for the saved checkpoint.
        device (torch.device | str, optional): The device to use for training. Defaults to None.
        epochs (int, optional): The number of training epochs. Defaults to 5.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.to(device)
    val_metrics_data = []

    for epoch in tqdm(range(epochs), desc='Training...'):
        model.train()
        
        total_loss = 0
        n_seqs = 0

        for batch in dataloaders['train_loader']:
            loss = model(**batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += (loss.item() * len(batch['labels']))
            n_seqs += len(batch['labels'])

        loss = total_loss / n_seqs

        print('\n', f'Epoch({epoch + 1}/{epochs})'.center(70, '-'))
        print(f'Train Loss: {loss:.4f}')
        
        val_metrics = evaluate_model(model, dataloaders['val_loader'], device, 'bilstm')

        val_metrics_data.append((
            val_metrics['loss'],
            val_metrics['accuracy'],
            val_metrics['entity_f1score']
        ))
        
        # time.sleep(1)
        
    cp_path = save_dir / cp_name 
    torch.save(model.state_dict(), cp_path)
    print(f'Model saved successfully at: {cp_path}')

    plot_training_metrics(
        tuple(zip(*val_metrics_data)), 
        ('Validation Loss', 'Validation Accuracy', 'Validation f1-score'),
        save_path=save_dir / 'bilstm_crf_training_metrics.png',
        title='BiLSTM Training Metrics'
    )


if __name__ == '__main__':

    train_df = read_pickle_df('train.pkl')
    val_df = read_pickle_df('val.pkl')

    config = get_config('bilstm_crf')

    set_training_seed()

    objs = get_train_objs(train_df, val_df, config)

    train_bilstm_crf(
        **objs,
        save_dir=config.results_dir,
        cp_name=config.checkpoint_name,
        device=DEFAULT_DEVICE,
        epochs=config.epochs
    )