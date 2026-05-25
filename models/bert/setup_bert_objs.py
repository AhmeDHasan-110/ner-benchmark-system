import os
from pandas import DataFrame
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification, 
    AutoConfig
)

from resources.data_cls import CoNLLDatasetForNerByBert
from resources.config import LABEL2ID, BENCHMARK_BATCH_SIZE

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

class NerWithBertCollator:
    def __init__(self, tokenizer):
        self.hf_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def __call__(self, features):
        label_names = [feature.pop('label_names') for feature in features]
        
        batch = self.hf_collator(features)
        batch['label_names'] = label_names
        
        return batch

def _prepare_model(p_dropout: float):
    """Prepares and initializes the BERT model for token classification.

    Args:
        p_dropout (float): Dropout probability for the hidden layers.

    Returns:
        AutoModelForTokenClassification: The initialized BERT model.
    """
    config = AutoConfig.from_pretrained("bert-base-cased")
    config.num_labels = len(LABEL2ID)
    config.id2label = {i: label for label, i in LABEL2ID.items()}
    config.label2id = LABEL2ID
    config.hidden_dropout_prob = p_dropout

    model = AutoModelForTokenClassification.from_pretrained(
        "bert-base-cased",
        config=config
    )

    return model

def get_train_objs(train_df, val_df, config):
    """Sets up datasets, dataloaders, model, optimizer, and scheduler for training.

    Args:
        train_df (pd.DataFrame): The training dataframe.
        val_df (pd.DataFrame): The validation dataframe.
        config (BertModelConfig): The configuration object for the BERT model.

    Returns:
        dict: A dictionary containing the model, dataloaders, optimizer, and scheduler.
    """
    train_dataset = CoNLLDatasetForNerByBert(train_df, tokenizer, LABEL2ID)
    val_dataset = CoNLLDatasetForNerByBert(val_df, tokenizer, LABEL2ID)
    
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=NerWithBertCollator(tokenizer)
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=NerWithBertCollator(tokenizer)
    )

    dataloaders = {
        'train_loader' : train_loader,
        'val_loader' : val_loader
    }

    model = _prepare_model(config.hidden_dropout_prob)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.lr, 
        weight_decay=config.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.scheduler_eta_min
    )

    return {
        'model' : model,
        'dataloaders' : dataloaders,
        'optimizer' : optimizer,
        'scheduler' : scheduler
    }

def load_bert_checkpoint(config):
    """Loads a saved BERT model checkpoint.

    Args:
        config (BertModelConfig): The configuration object specifying the checkpoint path.

    Returns:
        AutoModelForTokenClassification: The loaded BERT model.
    """
    model = _prepare_model(config.hidden_dropout_prob)

    model.load_state_dict(
    torch.load(
        config.results_dir / config.checkpoint_name, 
        map_location='cpu'
        )
    )
    return model

def get_bert_test_loader(df: DataFrame, is_bench: bool, batch_size: int | None = None):
    """Creates a dataloader for testing or benchmarking.

    Args:
        df (DataFrame): The dataset dataframe.
        is_bench (bool): If True, uses the predefined benchmark batch size.
        batch_size (int | None, optional): Batch size to use if not benchmarking. Defaults to None.

    Returns:
        DataLoader: The configured dataloader.
    """
    test_dataset = CoNLLDatasetForNerByBert(df, tokenizer, LABEL2ID)

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BENCHMARK_BATCH_SIZE if is_bench else batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=NerWithBertCollator(tokenizer)
    )

    return test_loader
