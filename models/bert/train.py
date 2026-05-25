import time
import os
from tqdm import tqdm
import torch

from resources.evaluate import calc_metrics
from resources.evaluate import evaluate_model, plot_training_metrics
from resources.process_data import read_pickle_df
from resources.config import (
    DEFAULT_DEVICE, 
    MODELS_DIR, 
    get_config, 
    set_training_seed
    )

from .setup_bert_objs import get_train_objs

def train_bert(model, optimizer, scheduler, dataloaders, save_dir, cp_name, device=None, epochs=5):
    """Trains the BERT model for NER.

    Args:
        model (torch.nn.Module): The BERT model to train.
        optimizer (torch.optim.Optimizer): The optimizer for training.
        scheduler (torch.optim.lr_scheduler.LRScheduler): The learning rate scheduler.
        dataloaders (dict): A dictionary containing 'train_loader' and 'val_loader'.
        save_dir (Path): The directory to save the trained model checkpoint.
        cp_name (str): The filename for the saved checkpoint.
        device (torch.device | str, optional): The device to use for training. Defaults to None.
        epochs (int, optional): The number of training epochs. Defaults to 5.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.to(device)
    
    strlabels = dataloaders['train_loader'].dataset.strlabels
    total_num_tokens = dataloaders['train_loader'].dataset.total_num_tokens

    val_metrics_data = []
    
    for epoch in tqdm(range(1, epochs+1), desc='Training...'):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        for batch in dataloaders['train_loader']:
            label_names = batch.pop('label_names')
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)

            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            labels_mask = (batch['labels'] != -100)

            total_loss += (loss.item() * labels_mask.sum().item())
            
            preds = torch.argmax(outputs.logits, dim=2)

            all_labels.extend(label_names)
            all_preds.extend(
                [seq_preds[seq_mask].tolist() for seq_preds, seq_mask in zip(preds, labels_mask)]
            )
            
        train_metrics = calc_metrics(
            all_labels, all_preds, 
            total_loss, strlabels, 
            total_num_tokens
        )
        
        print('\n', f'Epoch({epoch + 1}/{epochs})'.center(70, '-'))
        
        print(
f'Train results -> \
loss: {train_metrics["loss"]}  |  \
accuracy: {train_metrics["accuracy"]}%  |  \
entity-f1score: {train_metrics["entity_f1score"]}\n'
)
        
        val_metrics = evaluate_model(model, dataloaders['val_loader'], device, 'bert')

        val_metrics_data.append((
            val_metrics['loss'],
            val_metrics['accuracy'],
            val_metrics['entity_f1score']
        ))

        # time.sleep(1)
        scheduler.step()
    
    cp_path = save_dir / cp_name
    torch.save(model.state_dict(), cp_path)
    print(f'Model saved successfully at: {cp_path}')

    plot_training_metrics(
        tuple(zip(*val_metrics_data)), 
        ('Validation Loss', 'Validation Accuracy', 'Validation f1-score'),
        save_path=save_dir / 'bert_training_metrics.png',
        title='BERT Training Metrics'
    )

if __name__ == '__main__':
    train_df = read_pickle_df('train.pkl')
    val_df = read_pickle_df('val.pkl')

    set_training_seed()

    config = get_config('bert')
    objs = get_train_objs(train_df, val_df, config)

    train_bert(
        **objs,
        save_dir=config.results_dir,
        cp_name=config.checkpoint_name,
        device=DEFAULT_DEVICE, 
        epochs=config.epochs
    )