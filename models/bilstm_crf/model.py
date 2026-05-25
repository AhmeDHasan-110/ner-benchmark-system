import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF

class LstmCrfTokenClassifier(nn.Module):
    """BiLSTM-CRF model for Named Entity Recognition.

    This model combines character-level and word-level embeddings, processes them
    through a BiLSTM, and uses a Conditional Random Field (CRF) layer for sequence labeling.
    """
    def __init__(self, embds_matrix, config):
        """Initializes the model architecture.

        Args:
            embds_matrix (np.ndarray): Pre-trained word embeddings matrix.
            config (LstmModelConfig): Configuration object containing model hyperparameters.
        """
        super().__init__()
        self.char_pad_id = config.char_pad_id
        self.word_pad_id = config.word_pad_id
        
        self.char_embds = nn.Embedding(
            config.num_chars, 
            config.char_embd_length, 
            padding_idx=config.char_pad_id
        )
        
        self.word_embds = nn.Embedding.from_pretrained(
            torch.FloatTensor(embds_matrix), 
            freeze=False, padding_idx=config.word_pad_id
        )
        
        self.char_lstm = nn.LSTM(
            input_size=config.char_embd_length,
            hidden_size=config.char_hidden_size,
            batch_first=True
        )

        word_lstm_input_size = config.char_hidden_size + embds_matrix.shape[1]
        self.word_lstm = nn.LSTM(
            input_size=word_lstm_input_size,
            hidden_size=config.word_hidden_size,
            bidirectional=True,
            batch_first=True
        )

        linear_head_input_size = 2 * config.word_hidden_size
        self.linear_head = nn.Sequential(
            nn.Linear(linear_head_input_size, config.linear_layer_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(config.linear_layer_size, config.n_classes)
        )
        
        self.crf = CRF(num_tags=config.n_classes, batch_first=True)

    def forward(self, word_ids, char_ids, labels=None):
        word_seq_length = [len(seq) for seq in word_ids]
        char_hstates = self.process_char_tokens(char_ids, word_seq_length)

        padded_words = self._pad_tokens(word_ids, self.word_pad_id).to(self.device)
        
        word_embds = torch.cat(
            (self.word_embds(padded_words), char_hstates), dim=-1
        )

        packed_words = self._pack_tokens(word_embds, word_seq_length)
        output, _ = self.word_lstm(packed_words)

        output, _ = pad_packed_sequence(output, batch_first=True)
        emissions = self.linear_head(output)

        mask = (padded_words != self.word_pad_id).bool().to(self.device)

        labels = self._pad_tokens(labels, 0).to(self.device)

        loss = -self.crf(
            emissions,
            labels,
            mask=mask,
            reduction='mean'
        )
        
        if self.training:
            return loss
            
        else:
            predictions = self.crf.decode(
                emissions,
                mask=mask
            )
            
            return loss, predictions
        
    def process_char_tokens(self, char_ids, word_seq_length):
        """Processes character tokens through a character-level LSTM.

        Args:
            char_ids (list of tensors): Flattened list of character ID tensors.
            word_seq_length (list of int): Sequence lengths of words to reconstruct the batch.

        Returns:
            torch.Tensor: The character-level hidden states padded to match the word sequences.
        """
        char_seq_lens = [len(word) for word in char_ids]
        
        padded_chars = self._pad_tokens(char_ids, self.char_pad_id).to(self.device)
        
        packed_char_embds = self._pack_tokens(
            self.char_embds(padded_chars), 
            char_seq_lens
        ).to(self.device)

        _, (h, _) = self.char_lstm(packed_char_embds)
        
        char_hstates = h[-1]
        char_hstates = torch.split(char_hstates, word_seq_length) 
        char_hstates = pad_sequence(char_hstates, batch_first=True) # padding on the words dimension to concat with word embds
        
        return char_hstates
        
    def _pad_tokens(self, tokens, pad_id):
        return pad_sequence(
            tokens, 
            batch_first=True, 
            padding_value=pad_id
        )
        
    def _pack_tokens(self, tokens, lengths):
        return pack_padded_sequence(
            tokens,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False
        )

    @property
    def device(self):
        return next(self.parameters()).device