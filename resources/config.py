from pathlib import Path
from dataclasses import dataclass
import os
import yaml
import random
import string
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

TRAIN_FILE = DATA_DIR / "raw"/ "train.txt"
VALID_FILE = DATA_DIR / "raw" / "valid.txt"
TEST_FILE = DATA_DIR / "raw" / "test.txt"

WORD_VECTORS_FILE = DATA_DIR / "raw" / "wiki-news-300d-1M.vec"

DEFAULT_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

RANDOM_SEED = 12
BENCHMARK_BATCH_SIZE = 32

LABEL2ID = {'O': 0, 'B-PER': 1, 'I-PER': 2, 'B-ORG': 3, 'I-ORG': 4, 
            'B-LOC': 5, 'I-LOC': 6, 'B-MISC': 7, 'I-MISC': 8}

WORD_PAD_ID = 0
CHAR_PAD_ID = 0

# used in the bilstm model
CHARS = (
    list(string.ascii_lowercase) +
    list(string.ascii_uppercase) +
    list(string.digits) +
    list(string.punctuation)
)


def set_training_seed():
    """Sets the random seed for reproducibility across random, numpy, and torch."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@dataclass
class BertModelConfig:
    """Configuration class for the BERT model."""
    hidden_dropout_prob: float
    scheduler_eta_min: float
    train_batch_size: int
    checkpoint_name: str
    val_batch_size: int
    weight_decay: float
    results_dir: Path
    epochs: int
    lr: float

def _parse_bert_config(config_path: str | Path):
    """Parses the YAML configuration file for the BERT model.

    Args:
        config_path (str | Path): Path to the BERT config YAML file.

    Returns:
        BertModelConfig: An instance containing the parsed configuration.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    results_dir = MODELS_DIR / 'bert' / 'results'
    params = {
        'hidden_dropout_prob': cfg.get('hidden_dropout_prob'),
        'scheduler_eta_min': cfg.get('scheduler_eta_min'),
        'train_batch_size': cfg.get('train_batch_size'),
        'checkpoint_name': cfg.get('checkpoint_name'),
        'val_batch_size': cfg.get('val_batch_size'),
        'weight_decay': cfg.get('weight_decay'),
        'results_dir': results_dir,
        'epochs': cfg.get('epochs'),
        'lr': cfg.get('lr'),
    }

    return BertModelConfig(**params)

@dataclass
class LstmModelConfig:
    """Configuration class for the BiLSTM-CRF model."""
    char_hidden_size: int
    word_hidden_size: int 
    linear_layer_size: int
    char_embd_length: int 
    checkpoint_name: str
    train_batch_size: int
    val_batch_size: int
    weight_decay: float
    results_dir: Path
    n_classes: int
    epochs: int
    lr: float
    char_pad_id: int
    word_pad_id: int
    num_chars: int

def _parse_bilstm_config(config_path: str | Path):
    """Parses the YAML configuration file for the BiLSTM-CRF model.

    Args:
        config_path (str | Path): Path to the BiLSTM-CRF config YAML file.

    Returns:
        LstmModelConfig: An instance containing the parsed configuration.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    results_dir = MODELS_DIR / 'bilstm_crf' / 'results'

    train_cfg = cfg['training']
    model_cfg = cfg['model']

    params = {
        'char_embd_length' : model_cfg.get('char_embd_length'), 
        'char_hidden_size' : model_cfg.get('char_hidden_size'),
        'word_hidden_size' : model_cfg.get('word_hidden_size'), 
        'linear_layer_size' : model_cfg.get('linear_layer_size'),
        'n_classes' : model_cfg.get('n_classes'),

        'train_batch_size' : train_cfg.get('train_batch_size'),
        'val_batch_size' : train_cfg.get('val_batch_size'),
        'weight_decay' : train_cfg.get('weight_decay'),
        'epochs' : train_cfg.get('epochs'),
        'lr' : train_cfg.get('lr'),
        'checkpoint_name': cfg.get('checkpoint_name'),
        'results_dir': results_dir,
        'word_pad_id' : WORD_PAD_ID,
        'char_pad_id' : CHAR_PAD_ID,
        'num_chars' : len(CHARS) + 2 # +2 for the <pad> and <unk> tokens 
    }
    
    return LstmModelConfig(**params)

def get_config(name: str):
    """Retrieves the configuration for a specified model.

    Args:
        name (str): The name of the model ('bert' or 'bilstm_crf').

    Returns:
        BertModelConfig | LstmModelConfig: The parsed configuration object.
        
    Raises:
        ValueError: If the model name is not recognized.
    """
    if name == 'bert':
        return _parse_bert_config(MODELS_DIR / 'bert' / 'bert_config.yml')
    elif name == 'bilstm_crf':
        return _parse_bilstm_config(MODELS_DIR / 'bilstm_crf' / 'bilstm_config.yml')
    else:
        raise ValueError(f'No model called {name}, try "bert" or "bilstm_crf".')