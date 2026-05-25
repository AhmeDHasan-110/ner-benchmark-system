import os
from pandas import DataFrame
import numpy as np
import pickle
from pathlib import Path
import string
import torch
from torch.utils.data import Dataset, DataLoader

from resources.config import (
    WORD_VECTORS_FILE, 
    DATA_DIR,
    CHAR_PAD_ID, 
    CHARS, 
    LABEL2ID, 
    WORD_PAD_ID,
    BENCHMARK_BATCH_SIZE
    )

from resources.process_data import read_pickle_df
from resources.data_cls import CoNLLDatasForNerByLstm
from models.bilstm_crf.model import LstmCrfTokenClassifier


class NerWithLstmCollator:
    def __init__(self, mode: str):
        self.mode = mode
        
    def __call__(self, batch):
        """Collates a list of batch samples.

        Args:
            batch (list): A list of tuples containing word_tokens, char_tokens,
                labels, and label_names.

        Returns:
            dict: The collated batch data.
        """
        word_tokens, char_tokens, labels, label_names = zip(*batch)
        char_tokens = [torch.tensor(word) for seq in char_tokens for word in seq] # flattening here to pad them later correctly

        data = {
            'word_ids' : word_tokens,
            'char_ids' : char_tokens,
            'labels' : labels
        }

        if self.mode != 'training':
            data['label_names'] = label_names

        return data

def _load_pickle_data(for_model: bool):
    """Loads preprocessed data from a pickle file.

    Args:
        for_model (bool): If True, returns the embeddings matrix. If False,
            returns the word2id mapping.

    Returns:
        np.ndarray | dict: The requested embeddings matrix or dictionary.
    """
    path = DATA_DIR / 'processed' / 'bilstm_crf_data.pkl'
    with open(path, 'rb') as file:
        data = pickle.load(file)
    
    return data['embeddings_matrix'] if for_model else data['word2id']

def _char2id():
    """Generates a character to ID mapping dictionary.

    Returns:
        dict: The mapping of characters to their IDs.
    """
    char2id = {ch : i for i, ch in enumerate(CHARS, 2)}
    char2id.update({'<PAD>' : CHAR_PAD_ID, '<UNK>' : 1})

    return char2id

def get_train_objs(train_df, val_df, config):
    """Sets up datasets, dataloaders, model, and optimizer for training.

    Args:
        train_df (pd.DataFrame): The training dataframe.
        val_df (pd.DataFrame): The validation dataframe.
        config (LstmModelConfig): The configuration object for the BiLSTM-CRF.

    Returns:
        dict: A dictionary containing the model, dataloaders, and optimizer.
    """
    embeddings_matrix = _load_pickle_data(for_model=True)
    word2id = _load_pickle_data(for_model=False)
    
    char2id = _char2id()

    train_dataset = CoNLLDatasForNerByLstm(
        train_df, word2id, char2id, LABEL2ID
    )

    val_dataset = CoNLLDatasForNerByLstm(
        val_df, word2id, char2id, LABEL2ID
    )

    train_loader = DataLoader(
        dataset = train_dataset,
        batch_size = config.train_batch_size,
        shuffle = True,
        collate_fn = NerWithLstmCollator(mode='training'),
        pin_memory = True,
        num_workers = 2
    )

    val_loader = DataLoader(
        dataset = val_dataset,
        batch_size = config.val_batch_size,
        shuffle = False,
        collate_fn = NerWithLstmCollator(mode='eval'),
        pin_memory = True,
        num_workers = 2
    )

    dataloaders = {
        'train_loader' : train_loader,
        'val_loader' : val_loader
    }

    model = LstmCrfTokenClassifier(embeddings_matrix, config)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, 
        weight_decay=config.weight_decay
    )

    return {
        'model' : model,
        'dataloaders' : dataloaders,
        'optimizer' : optimizer,
    }

def load_bilstmcrf_checkpoint(config):
    """Loads a saved BiLSTM-CRF model checkpoint.

    Args:
        config (LstmModelConfig): The configuration object specifying the checkpoint path.

    Returns:
        LstmCrfTokenClassifier: The loaded model.
    """
    embeddings_matrix = _load_pickle_data(for_model=True)
    model = LstmCrfTokenClassifier(embeddings_matrix, config)

    model.load_state_dict(
    torch.load(
        config.results_dir / config.checkpoint_name, 
        map_location='cpu'
        )
    )

    return model

def get_bilstmcrf_test_loader(df: DataFrame, is_bench: bool, batch_size: int | None = None):
    """Creates a dataloader for testing or benchmarking.

    Args:
        df (DataFrame): The dataset dataframe.
        is_bench (bool): If True, uses the predefined benchmark batch size.
        batch_size (int | None, optional): Batch size to use if not benchmarking. Defaults to None.

    Returns:
        DataLoader: The configured dataloader.
    """
    word2id = _load_pickle_data(for_model=False)
    char2id = _char2id()

    test_dataset = CoNLLDatasForNerByLstm(
        df, word2id, char2id, LABEL2ID
    )

    test_loader = DataLoader(
        dataset = test_dataset,
        batch_size = BENCHMARK_BATCH_SIZE if is_bench else batch_size,
        shuffle = False,
        collate_fn = NerWithLstmCollator(mode='eval'),
        pin_memory = True,
        num_workers = 2
    )

    return test_loader