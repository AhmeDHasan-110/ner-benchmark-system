import pandas as pd
import numpy as np
import pickle
from pathlib import Path

from resources.config import (
    WORD_VECTORS_FILE,
    WORD_PAD_ID,
    CHAR_PAD_ID,
    DATA_DIR,
    TRAIN_FILE,
    VALID_FILE,
    TEST_FILE,
    LABEL2ID,
)

def parse_conll_to_df(file_path: str | Path, label2id: dict[str, int]) -> pd.DataFrame:
    """Parses a CoNLL-formatted text file into a pandas DataFrame.

    Args:
        file_path (str | Path): Path to the CoNLL dataset file.
        label2id (dict[str, int]): Mapping from string labels to integer IDs.

    Returns:
        pd.DataFrame: A dataframe with 'sentences', 'labels', and 'names' columns.
    """
    data = []
    current_words = []
    current_labels = []
    current_names = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            if not line:
                if current_words:
                    data.append({'sentences': current_words, 'labels': current_labels, 'names': current_names})
                    current_words = []
                    current_labels = []
                    current_names = []
                continue
            
            if line.startswith("-DOCSTART-"):
                continue
                
            parts = line.split()
            if len(parts) >= 4:
                word = parts[0]
                label_name = parts[-1]
                current_words.append(word)
                current_labels.append(label2id[label_name])
                current_names.append(label_name)
                
        # catch the last sentence if the file doesn't end with empty line
        if current_words:
            data.append({'sentences': current_words, 'labels': current_labels, 'names': current_names})

    return pd.DataFrame(data)

def get_unique_vocab(dataframes: list[pd.DataFrame]) -> set[str]:
    """Extracts a unique vocabulary of all words from a list of dataframes.

    Args:
        dataframes (list[pd.DataFrame]): A list of dataframes containing a 'sentences' column.

    Returns:
        set[str]: A set of unique words.
    """
    vocab = set()
    for df in dataframes:
        vocab.update(
            {w for sentence in df['sentences'] for w in sentence}
        )
    
    return vocab

# filter the FastText vectors for the unique vocab only 
def load_filtered_vectors(file_path: str | Path, vocab: set, embed_dim: int = 300) -> tuple[dict[str, int], np.ndarray]:
    """Loads pre-trained word vectors filtered by a specific vocabulary.

    Args:
        file_path (str | Path): Path to the pre-trained word vectors file.
        vocab (set): A set of words to filter the vectors against.
        embed_dim (int, optional): The embedding dimensionality. Defaults to 300.

    Returns:
        tuple: A tuple containing:
            - word2id (dict[str, int]): A mapping from words to their index in the matrix.
            - vectors (np.ndarray): The embeddings matrix.
    """
    word2id = {"<PAD>": WORD_PAD_ID, "<UNK>": 1}
    vectors = [np.zeros(embed_dim), np.random.normal(scale=0.6, size=(embed_dim,))]
    
    with open(file_path, 'r', encoding='utf-8') as f:
        next(f) 
        for line in f:
            parts = line.rstrip().split(' ')
            word = parts[0]
            if word in vocab:
                vector = np.asarray(parts[1:], dtype='float32')
                word2id[word] = len(vectors)
                vectors.append(vector)
                
    return word2id, np.array(vectors)

def read_pickle_df(set_name: str) -> pd.DataFrame:
    """Reads a preprocessed pandas DataFrame from a pickle file.

    Args:
        set_name (str): The name of the pickle file (e.g., 'train.pkl').

    Returns:
        pd.DataFrame: The loaded dataframe.
    """
    path = DATA_DIR / "processed" / set_name
    return pd.read_pickle(path)

if __name__ == '__main__':

    train_df = parse_conll_to_df(TRAIN_FILE, LABEL2ID)
    val_df = parse_conll_to_df(VALID_FILE, LABEL2ID)
    test_df = parse_conll_to_df(TEST_FILE, LABEL2ID)

    vocab = get_unique_vocab([train_df, val_df, test_df])

    word2id, embeddings_matrix = load_filtered_vectors(
        WORD_VECTORS_FILE,
        vocab,
    )

    # save the processed data 
    path = DATA_DIR / "processed"

    train_df.to_pickle(path / "train.pkl")
    val_df.to_pickle(path / "val.pkl")
    test_df.to_pickle(path / "test.pkl")

    bilstm_crf_data = {
        'word2id' : word2id,
        'embeddings_matrix' : embeddings_matrix
    }
    with open(path / 'bilstm_crf_data.pkl', 'wb') as file:
        pickle.dump(bilstm_crf_data, file)
    
    # print(train_df.head())