import pandas as pd
import torch
from torch.utils.data import Dataset


class CoNLLDatasetForNerByBert(Dataset):
    """PyTorch Dataset for NER using BERT.

    This dataset aligns tokenized inputs with their corresponding labels, handling
    word-piece tokenization by masking subwords.
    """
    def __init__(self, dataframe, tokenizer, label2id):
        """Initializes the dataset.

        Args:
            dataframe (pd.DataFrame): Dataframe containing sentences and labels.
            tokenizer (PreTrainedTokenizer): HuggingFace tokenizer.
            label2id (dict): Mapping from string labels to integer IDs.
        """
        text = dataframe.iloc[:, 0]
        labels = dataframe.iloc[:, 1]
        
        encodings = tokenizer(
            text.tolist(),
            is_split_into_words=True,
            padding=False,
            truncation=True
        )
        
        aligned_labels, total_num_tokens = self.align_labels(labels, encodings)
        
        encodings['labels'] = aligned_labels
        self.encodings = encodings

        self.total_num_tokens = total_num_tokens
        
        self.label_names = dataframe.iloc[:, 2]
        self.strlabels = sorted(label2id, key= lambda x: label2id[x])

    def align_labels(self, labels, encodings):
        """Aligns the original labels with the subword tokens.

        Args:
            labels (list of lists): Original label IDs for each sentence.
            encodings (BatchEncoding): Tokenized encodings from the tokenizer.

        Returns:
            tuple: A tuple containing:
                - aligned_labels (list of lists): Labels matched to subwords.
                - total_num_tokens (int): The total number of valid tokens.
        """
        aligned_labels = []
        total_num_tokens = 0
    
        for i in range(len(labels)):
            word_ids = encodings.word_ids(batch_index=i)
    
            previous_word_idx = None
            label_ids = []
    
            for word_idx in word_ids:
    
                if word_idx is None:
                    label_ids.append(-100)
    
                elif word_idx != previous_word_idx:
                    label_ids.append(labels[i][word_idx])
    
                else:
                    label_ids.append(-100)
    
                previous_word_idx = word_idx
    
            aligned_labels.append(label_ids)
            total_num_tokens += len(labels[i])
        
        return aligned_labels, total_num_tokens
        
    def __len__(self):
        return len(self.label_names)
        
    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': self.encodings['labels'][idx],
            'label_names': self.label_names[idx] 
        }
    
class CoNLLDatasForNerByLstm(Dataset):
    """PyTorch Dataset for NER using a BiLSTM-CRF model.

    This dataset converts sequences of words into sequences of word IDs and 
    character IDs.
    """
    def __init__(self, dataframe: pd.DataFrame, word2id: dict, char2id: dict, label2id: dict):
        """Initializes the dataset.

        Args:
            dataframe (pd.DataFrame): Dataframe containing sentences and labels.
            word2id (dict): Mapping from words to word IDs.
            char2id (dict): Mapping from characters to character IDs.
            label2id (dict): Mapping from string labels to integer IDs.
        """
        text = dataframe.iloc[:, 0]
        
        data = self.process_text(text, word2id, char2id)
        data['labels'] = dataframe.iloc[:, 1]
        data['label_names'] = dataframe.iloc[:, 2]

        self.data = data
        self.strlabels = sorted(label2id, key= lambda x: label2id[x])

    def process_text(self, text, word2id, char2id):
        """Processes the text sentences into word IDs and character IDs.

        Args:
            text (pd.Series): A series containing lists of words.
            word2id (dict): Mapping from words to word IDs.
            char2id (dict): Mapping from characters to character IDs.

        Returns:
            pd.DataFrame: A dataframe with 'word_ids' and 'char_ids' columns.
        """
        unk_word_id = word2id["<UNK>"]
        unk_char_id = char2id["<UNK>"]
        data = []
        
        for sentence in text:
            word_ids, char_ids = [], []
            
            for word in sentence:
                word_ids.append(word2id.get(word, unk_word_id))
                char_ids.append([char2id.get(char, unk_char_id) for char in word])
                
            data.append({'word_ids': word_ids, 'char_ids': char_ids})
            
        return pd.DataFrame(data)
                
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return(
            torch.tensor(self.data.loc[idx].word_ids),
            self.data.loc[idx].char_ids,
            torch.tensor(self.data.loc[idx].labels),
            self.data.loc[idx].label_names,
        )