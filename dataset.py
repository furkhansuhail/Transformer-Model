"""
Dataset Module for Transformer Training
=======================================
Custom PyTorch Dataset class for sequence-to-sequence training
with support for dynamic tokenization and data loading.

Author: Furkhan
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Iterator, Any
import pandas as pd

from tokenizers import Tokenizer
from tokenizers.models import WordLevel, BPE
from tokenizers.trainers import WordLevelTrainer, BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing


class BilingualDataset(Dataset):
    """
    PyTorch Dataset for bilingual/parallel text data.

    Handles tokenization, padding, and mask generation for
    encoder-decoder transformer models.
    """

    def __init__(self,
                 data: pd.DataFrame,
                 tokenizer_src: Tokenizer,
                 tokenizer_tgt: Tokenizer,
                 seq_len: int,
                 src_col: str = 'source',
                 tgt_col: str = 'target'):
        """
        Initialize the dataset.

        Args:
            data: DataFrame with source and target columns
            tokenizer_src: Tokenizer for source language
            tokenizer_tgt: Tokenizer for target language
            seq_len: Maximum sequence length
            src_col: Name of source column
            tgt_col: Name of target column
        """
        super().__init__()

        self.data = data.reset_index(drop=True)
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.seq_len = seq_len
        self.src_col = src_col
        self.tgt_col = tgt_col

        # Get special token IDs
        self.sos_token = torch.tensor(
            [tokenizer_tgt.token_to_id("[SOS]")],
            dtype=torch.int64
        )
        self.eos_token = torch.tensor(
            [tokenizer_tgt.token_to_id("[EOS]")],
            dtype=torch.int64
        )
        self.pad_token = torch.tensor(
            [tokenizer_tgt.token_to_id("[PAD]")],
            dtype=torch.int64
        )
        self.pad_token_id = tokenizer_tgt.token_to_id("[PAD]")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.

        Args:
            idx: Index of the example

        Returns:
            Dictionary containing:
                - encoder_input: Tokenized source sequence
                - decoder_input: Tokenized target sequence (with SOS)
                - encoder_mask: Attention mask for encoder
                - decoder_mask: Causal attention mask for decoder
                - label: Target sequence (with EOS) for loss calculation
                - src_text: Original source text
                - tgt_text: Original target text
        """
        src_text = str(self.data.iloc[idx][self.src_col])
        tgt_text = str(self.data.iloc[idx][self.tgt_col])

        # Tokenize source and target
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # Calculate padding needed
        # Encoder: [SOS] + tokens + [EOS] + padding
        enc_num_padding = self.seq_len - len(enc_input_tokens) - 2
        # Decoder input: [SOS] + tokens + padding
        dec_num_padding = self.seq_len - len(dec_input_tokens) - 1

        # Handle sequences that are too long
        if enc_num_padding < 0:
            enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
            enc_num_padding = 0

        if dec_num_padding < 0:
            dec_input_tokens = dec_input_tokens[:self.seq_len - 1]
            dec_num_padding = 0

        # Build encoder input: [SOS] + tokens + [EOS] + [PAD]...
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token_id] * enc_num_padding, dtype=torch.int64)
        ], dim=0)

        # Build decoder input: [SOS] + tokens + [PAD]...
        decoder_input = torch.cat([
            self.sos_token,
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
        ], dim=0)

        # Build label: tokens + [EOS] + [PAD]...
        label = torch.cat([
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
        ], dim=0)

        # Ensure correct sizes
        assert encoder_input.size(
            0) == self.seq_len, f"Encoder size mismatch: {encoder_input.size(0)} vs {self.seq_len}"
        assert decoder_input.size(
            0) == self.seq_len, f"Decoder size mismatch: {decoder_input.size(0)} vs {self.seq_len}"
        assert label.size(0) == self.seq_len, f"Label size mismatch: {label.size(0)} vs {self.seq_len}"

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": (encoder_input != self.pad_token_id).unsqueeze(0).unsqueeze(0).int(),
            "decoder_mask": (decoder_input != self.pad_token_id).unsqueeze(0).int() & causal_mask(
                decoder_input.size(0)),
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


def causal_mask(size: int) -> torch.Tensor:
    """
    Create a causal (triangular) mask for decoder self-attention.

    Args:
        size: Sequence length

    Returns:
        Boolean mask tensor of shape (1, size, size)
    """
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0


class TokenizerBuilder:
    """
    Build and manage tokenizers for source and target languages.
    """

    def __init__(self,
                 tokenizer_type: str = 'wordlevel',
                 min_frequency: int = 1,
                 vocab_size: int = 30000):
        """
        Initialize tokenizer builder.

        Args:
            tokenizer_type: Type of tokenizer ('wordlevel' or 'bpe')
            min_frequency: Minimum token frequency for vocabulary
            vocab_size: Maximum vocabulary size (for BPE)
        """
        self.tokenizer_type = tokenizer_type
        self.min_frequency = min_frequency
        self.vocab_size = vocab_size
        self.special_tokens = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]

    def build_tokenizer(self,
                        texts: Iterator[str],
                        save_path: Optional[str] = None) -> Tokenizer:
        """
        Build a tokenizer from text data.

        Args:
            texts: Iterator of text strings
            save_path: Optional path to save tokenizer

        Returns:
            Trained Tokenizer object
        """
        if self.tokenizer_type == 'wordlevel':
            tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            trainer = WordLevelTrainer(
                special_tokens=self.special_tokens,
                min_frequency=self.min_frequency
            )
        elif self.tokenizer_type == 'bpe':
            tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(
                special_tokens=self.special_tokens,
                vocab_size=self.vocab_size,
                min_frequency=self.min_frequency
            )
        else:
            raise ValueError(f"Unknown tokenizer type: {self.tokenizer_type}")

        # Convert to list if needed (can only iterate once)
        texts_list = list(texts) if not isinstance(texts, list) else texts

        # Train tokenizer
        tokenizer.train_from_iterator(texts_list, trainer=trainer)

        # Save if path provided
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            tokenizer.save(save_path)

        return tokenizer

    @staticmethod
    def load_tokenizer(path: str) -> Tokenizer:
        """
        Load a tokenizer from file.

        Args:
            path: Path to tokenizer file

        Returns:
            Loaded Tokenizer object
        """
        return Tokenizer.from_file(path)


def get_or_build_tokenizer(data: pd.DataFrame,
                           column: str,
                           tokenizer_path: Optional[str] = None,
                           tokenizer_type: str = 'wordlevel',
                           min_frequency: int = 1) -> Tokenizer:
    """
    Get existing tokenizer or build a new one.

    Args:
        data: DataFrame containing text data
        column: Column name to tokenize
        tokenizer_path: Path to save/load tokenizer
        tokenizer_type: Type of tokenizer to build
        min_frequency: Minimum token frequency

    Returns:
        Tokenizer object
    """
    # Try to load existing tokenizer
    if tokenizer_path and Path(tokenizer_path).exists():
        return TokenizerBuilder.load_tokenizer(tokenizer_path)

    # Build new tokenizer
    builder = TokenizerBuilder(
        tokenizer_type=tokenizer_type,
        min_frequency=min_frequency
    )

    texts = data[column].astype(str).tolist()
    tokenizer = builder.build_tokenizer(texts, save_path=tokenizer_path)

    return tokenizer


def create_dataloaders(data: pd.DataFrame,
                       config: Dict,
                       tokenizer_src: Optional[Tokenizer] = None,
                       tokenizer_tgt: Optional[Tokenizer] = None,
                       train_split: float = 0.9
                       ) -> Tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:
    """
    Create train and validation dataloaders from data.

    Args:
        data: DataFrame with 'source' and 'target' columns
        config: Configuration dictionary
        tokenizer_src: Optional pre-built source tokenizer
        tokenizer_tgt: Optional pre-built target tokenizer
        train_split: Fraction of data for training

    Returns:
        Tuple of (train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt)
    """
    # Build tokenizers if not provided
    if tokenizer_src is None:
        tokenizer_src = get_or_build_tokenizer(
            data,
            'source',
            tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('source'),
            tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
            min_frequency=config.get('min_frequency', 1)
        )

    if tokenizer_tgt is None:
        tokenizer_tgt = get_or_build_tokenizer(
            data,
            'target',
            tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('target'),
            tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
            min_frequency=config.get('min_frequency', 1)
        )

    # Split data
    train_size = int(train_split * len(data))
    val_size = len(data) - train_size

    # Shuffle and split
    data_shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)
    train_data = data_shuffled.iloc[:train_size]
    val_data = data_shuffled.iloc[train_size:]

    # Create datasets
    seq_len = config.get('seq_len', 128)

    train_dataset = BilingualDataset(
        train_data, tokenizer_src, tokenizer_tgt, seq_len
    )
    val_dataset = BilingualDataset(
        val_data, tokenizer_src, tokenizer_tgt, seq_len
    )

    # Find max lengths for info
    max_len_src = 0
    max_len_tgt = 0
    for _, row in data.iterrows():
        src_ids = tokenizer_src.encode(str(row['source'])).ids
        tgt_ids = tokenizer_tgt.encode(str(row['target'])).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f"Max source length: {max_len_src}")
    print(f"Max target length: {max_len_tgt}")
    print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
    print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")

    # Create dataloaders
    batch_size = config.get('batch_size', 8)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for Streamlit compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=1,  # Batch size 1 for validation
        shuffle=False,
        num_workers=0
    )

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt


def get_dataset_info(dataloader: DataLoader) -> Dict[str, Any]:
    """
    Get information about a dataset.

    Args:
        dataloader: PyTorch DataLoader

    Returns:
        Dictionary with dataset statistics
    """
    dataset = dataloader.dataset

    return {
        'num_samples': len(dataset),
        'batch_size': dataloader.batch_size,
        'num_batches': len(dataloader),
        'seq_len': dataset.seq_len,
    }


if __name__ == "__main__":
    # Test the dataset module
    import pandas as pd

    # Create sample data
    sample_data = pd.DataFrame({
        'source': [
            "Hello, how are you?",
            "I am learning machine learning.",
            "The weather is nice today.",
            "Python is a great programming language.",
            "Deep learning is fascinating."
        ],
        'target': [
            "Ciao, come stai?",
            "Sto imparando il machine learning.",
            "Il tempo Ã¨ bello oggi.",
            "Python Ã¨ un ottimo linguaggio di programmazione.",
            "Il deep learning Ã¨ affascinante."
        ]
    })

    # Test tokenizer building
    print("Building tokenizers...")
    builder = TokenizerBuilder()
    tokenizer_src = builder.build_tokenizer(sample_data['source'].tolist())
    tokenizer_tgt = builder.build_tokenizer(sample_data['target'].tolist())

    print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
    print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")

    # Test dataset
    print("\nCreating dataset...")
    dataset = BilingualDataset(
        sample_data,
        tokenizer_src,
        tokenizer_tgt,
        seq_len=64
    )

    print(f"Dataset size: {len(dataset)}")

    # Get a sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Encoder input shape: {sample['encoder_input'].shape}")
    print(f"Decoder input shape: {sample['decoder_input'].shape}")
    print(f"Label shape: {sample['label'].shape}")
    print(f"Source text: {sample['src_text']}")
    print(f"Target text: {sample['tgt_text']}")


# """
# Dataset Module for Transformer Training
# =======================================
# Custom PyTorch Dataset class for sequence-to-sequence training
# with support for dynamic tokenization and data loading.
#
# Author: Furkhan
# """
#
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader, random_split
# from pathlib import Path
# from typing import List, Dict, Tuple, Optional, Iterator, Any
# import pandas as pd
#
# from tokenizers import Tokenizer
# from tokenizers.models import WordLevel, BPE
# from tokenizers.trainers import WordLevelTrainer, BpeTrainer
# from tokenizers.pre_tokenizers import Whitespace
# from tokenizers.processors import TemplateProcessing
#
#
# class BilingualDataset(Dataset):
#     """
#     PyTorch Dataset for bilingual/parallel text data.
#
#     Handles tokenization, padding, and mask generation for
#     encoder-decoder transformer models.
#     """
#
#     def __init__(self,
#                  data: pd.DataFrame,
#                  tokenizer_src: Tokenizer,
#                  tokenizer_tgt: Tokenizer,
#                  seq_len: int,
#                  src_col: str = 'source',
#                  tgt_col: str = 'target'):
#         """
#         Initialize the dataset.
#
#         Args:
#             data: DataFrame with source and target columns
#             tokenizer_src: Tokenizer for source language
#             tokenizer_tgt: Tokenizer for target language
#             seq_len: Maximum sequence length
#             src_col: Name of source column
#             tgt_col: Name of target column
#         """
#         super().__init__()
#
#         self.data = data.reset_index(drop=True)
#         self.tokenizer_src = tokenizer_src
#         self.tokenizer_tgt = tokenizer_tgt
#         self.seq_len = seq_len
#         self.src_col = src_col
#         self.tgt_col = tgt_col
#
#         # Get special token IDs
#         self.sos_token = torch.tensor(
#             [tokenizer_tgt.token_to_id("[SOS]")],
#             dtype=torch.int64
#         )
#         self.eos_token = torch.tensor(
#             [tokenizer_tgt.token_to_id("[EOS]")],
#             dtype=torch.int64
#         )
#         self.pad_token = torch.tensor(
#             [tokenizer_tgt.token_to_id("[PAD]")],
#             dtype=torch.int64
#         )
#         self.pad_token_id = tokenizer_tgt.token_to_id("[PAD]")
#
#     def __len__(self) -> int:
#         return len(self.data)
#
#     def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
#         """
#         Get a single training example.
#
#         Args:
#             idx: Index of the example
#
#         Returns:
#             Dictionary containing:
#                 - encoder_input: Tokenized source sequence
#                 - decoder_input: Tokenized target sequence (with SOS)
#                 - encoder_mask: Attention mask for encoder
#                 - decoder_mask: Causal attention mask for decoder
#                 - label: Target sequence (with EOS) for loss calculation
#                 - src_text: Original source text
#                 - tgt_text: Original target text
#         """
#         src_text = str(self.data.iloc[idx][self.src_col])
#         tgt_text = str(self.data.iloc[idx][self.tgt_col])
#
#         # Tokenize source and target
#         enc_input_tokens = self.tokenizer_src.encode(src_text).ids
#         dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids
#
#         # Calculate padding needed
#         # Encoder: [SOS] + tokens + [EOS] + padding
#         enc_num_padding = self.seq_len - len(enc_input_tokens) - 2
#         # Decoder input: [SOS] + tokens + padding
#         dec_num_padding = self.seq_len - len(dec_input_tokens) - 1
#
#         # Handle sequences that are too long
#         if enc_num_padding < 0:
#             enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
#             enc_num_padding = 0
#
#         if dec_num_padding < 0:
#             dec_input_tokens = dec_input_tokens[:self.seq_len - 1]
#             dec_num_padding = 0
#
#         # Build encoder input: [SOS] + tokens + [EOS] + [PAD]...
#         encoder_input = torch.cat([
#             self.sos_token,
#             torch.tensor(enc_input_tokens, dtype=torch.int64),
#             self.eos_token,
#             torch.tensor([self.pad_token_id] * enc_num_padding, dtype=torch.int64)
#         ], dim=0)
#
#         # Build decoder input: [SOS] + tokens + [PAD]...
#         decoder_input = torch.cat([
#             self.sos_token,
#             torch.tensor(dec_input_tokens, dtype=torch.int64),
#             torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
#         ], dim=0)
#
#         # Build label: tokens + [EOS] + [PAD]...
#         label = torch.cat([
#             torch.tensor(dec_input_tokens, dtype=torch.int64),
#             self.eos_token,
#             torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
#         ], dim=0)
#
#         # Ensure correct sizes
#         assert encoder_input.size(
#             0) == self.seq_len, f"Encoder size mismatch: {encoder_input.size(0)} vs {self.seq_len}"
#         assert decoder_input.size(
#             0) == self.seq_len, f"Decoder size mismatch: {decoder_input.size(0)} vs {self.seq_len}"
#         assert label.size(0) == self.seq_len, f"Label size mismatch: {label.size(0)} vs {self.seq_len}"
#
#         return {
#             "encoder_input": encoder_input,
#             "decoder_input": decoder_input,
#             "encoder_mask": (encoder_input != self.pad_token_id).unsqueeze(0).unsqueeze(0).int(),
#             "decoder_mask": (decoder_input != self.pad_token_id).unsqueeze(0).int() & causal_mask(
#                 decoder_input.size(0)),
#             "label": label,
#             "src_text": src_text,
#             "tgt_text": tgt_text,
#         }
#
#
# def causal_mask(size: int) -> torch.Tensor:
#     """
#     Create a causal (triangular) mask for decoder self-attention.
#
#     Args:
#         size: Sequence length
#
#     Returns:
#         Boolean mask tensor of shape (1, size, size)
#     """
#     mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
#     return mask == 0
#
#
# class TokenizerBuilder:
#     """
#     Build and manage tokenizers for source and target languages.
#     """
#
#     def __init__(self,
#                  tokenizer_type: str = 'wordlevel',
#                  min_frequency: int = 2,
#                  vocab_size: int = 30000):
#         """
#         Initialize tokenizer builder.
#
#         Args:
#             tokenizer_type: Type of tokenizer ('wordlevel' or 'bpe')
#             min_frequency: Minimum token frequency for vocabulary
#             vocab_size: Maximum vocabulary size (for BPE)
#         """
#         self.tokenizer_type = tokenizer_type
#         self.min_frequency = min_frequency
#         self.vocab_size = vocab_size
#         self.special_tokens = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
#
#     def build_tokenizer(self,
#                         texts: Iterator[str],
#                         save_path: Optional[str] = None) -> Tokenizer:
#         """
#         Build a tokenizer from text data.
#
#         Args:
#             texts: Iterator of text strings
#             save_path: Optional path to save tokenizer
#
#         Returns:
#             Trained Tokenizer object
#         """
#         if self.tokenizer_type == 'wordlevel':
#             tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
#             tokenizer.pre_tokenizer = Whitespace()
#             trainer = WordLevelTrainer(
#                 special_tokens=self.special_tokens,
#                 min_frequency=self.min_frequency
#             )
#         elif self.tokenizer_type == 'bpe':
#             tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
#             tokenizer.pre_tokenizer = Whitespace()
#             trainer = BpeTrainer(
#                 special_tokens=self.special_tokens,
#                 vocab_size=self.vocab_size,
#                 min_frequency=self.min_frequency
#             )
#         else:
#             raise ValueError(f"Unknown tokenizer type: {self.tokenizer_type}")
#
#         # Convert to list if needed (can only iterate once)
#         texts_list = list(texts) if not isinstance(texts, list) else texts
#
#         # Train tokenizer
#         tokenizer.train_from_iterator(texts_list, trainer=trainer)
#
#         # Save if path provided
#         if save_path:
#             Path(save_path).parent.mkdir(parents=True, exist_ok=True)
#             tokenizer.save(save_path)
#
#         return tokenizer
#
#     @staticmethod
#     def load_tokenizer(path: str) -> Tokenizer:
#         """
#         Load a tokenizer from file.
#
#         Args:
#             path: Path to tokenizer file
#
#         Returns:
#             Loaded Tokenizer object
#         """
#         return Tokenizer.from_file(path)
#
#
# def get_or_build_tokenizer(data: pd.DataFrame,
#                            column: str,
#                            tokenizer_path: Optional[str] = None,
#                            tokenizer_type: str = 'wordlevel',
#                            min_frequency: int = 2) -> Tokenizer:
#     """
#     Get existing tokenizer or build a new one.
#
#     Args:
#         data: DataFrame containing text data
#         column: Column name to tokenize
#         tokenizer_path: Path to save/load tokenizer
#         tokenizer_type: Type of tokenizer to build
#         min_frequency: Minimum token frequency
#
#     Returns:
#         Tokenizer object
#     """
#     # Try to load existing tokenizer
#     if tokenizer_path and Path(tokenizer_path).exists():
#         return TokenizerBuilder.load_tokenizer(tokenizer_path)
#
#     # Build new tokenizer
#     builder = TokenizerBuilder(
#         tokenizer_type=tokenizer_type,
#         min_frequency=min_frequency
#     )
#
#     texts = data[column].astype(str).tolist()
#     tokenizer = builder.build_tokenizer(texts, save_path=tokenizer_path)
#
#     return tokenizer
#
#
# def create_dataloaders(data: pd.DataFrame,
#                        config: Dict,
#                        tokenizer_src: Optional[Tokenizer] = None,
#                        tokenizer_tgt: Optional[Tokenizer] = None,
#                        train_split: float = 0.9
#                        ) -> Tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:
#     """
#     Create train and validation dataloaders from data.
#
#     Args:
#         data: DataFrame with 'source' and 'target' columns
#         config: Configuration dictionary
#         tokenizer_src: Optional pre-built source tokenizer
#         tokenizer_tgt: Optional pre-built target tokenizer
#         train_split: Fraction of data for training
#
#     Returns:
#         Tuple of (train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt)
#     """
#     # Build tokenizers if not provided
#     if tokenizer_src is None:
#         tokenizer_src = get_or_build_tokenizer(
#             data,
#             'source',
#             tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('source'),
#             tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
#             min_frequency=config.get('min_frequency', 1)
#         )
#
#     if tokenizer_tgt is None:
#         tokenizer_tgt = get_or_build_tokenizer(
#             data,
#             'target',
#             tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('target'),
#             tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
#             min_frequency=config.get('min_frequency', 1)
#         )
#
#     # Split data
#     train_size = int(train_split * len(data))
#     val_size = len(data) - train_size
#
#     # Shuffle and split
#     data_shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)
#     train_data = data_shuffled.iloc[:train_size]
#     val_data = data_shuffled.iloc[train_size:]
#
#     # Create datasets
#     seq_len = config.get('seq_len', 128)
#
#     train_dataset = BilingualDataset(
#         train_data, tokenizer_src, tokenizer_tgt, seq_len
#     )
#     val_dataset = BilingualDataset(
#         val_data, tokenizer_src, tokenizer_tgt, seq_len
#     )
#
#     # Find max lengths for info
#     max_len_src = 0
#     max_len_tgt = 0
#     for _, row in data.iterrows():
#         src_ids = tokenizer_src.encode(str(row['source'])).ids
#         tgt_ids = tokenizer_tgt.encode(str(row['target'])).ids
#         max_len_src = max(max_len_src, len(src_ids))
#         max_len_tgt = max(max_len_tgt, len(tgt_ids))
#
#     print(f"Max source length: {max_len_src}")
#     print(f"Max target length: {max_len_tgt}")
#     print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
#     print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")
#
#     # Create dataloaders
#     batch_size = config.get('batch_size', 8)
#
#     train_dataloader = DataLoader(
#         train_dataset,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=0,  # Set to 0 for Streamlit compatibility
#         pin_memory=True if torch.cuda.is_available() else False
#     )
#
#     val_dataloader = DataLoader(
#         val_dataset,
#         batch_size=1,  # Batch size 1 for validation
#         shuffle=False,
#         num_workers=0
#     )
#
#     return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt
#
#
# def get_dataset_info(dataloader: DataLoader) -> Dict[str, Any]:
#     """
#     Get information about a dataset.
#
#     Args:
#         dataloader: PyTorch DataLoader
#
#     Returns:
#         Dictionary with dataset statistics
#     """
#     dataset = dataloader.dataset
#
#     return {
#         'num_samples': len(dataset),
#         'batch_size': dataloader.batch_size,
#         'num_batches': len(dataloader),
#         'seq_len': dataset.seq_len,
#     }
#
#
# if __name__ == "__main__":
#     # Test the dataset module
#     import pandas as pd
#
#     # Create sample data
#     sample_data = pd.DataFrame({
#         'source': [
#             "Hello, how are you?",
#             "I am learning machine learning.",
#             "The weather is nice today.",
#             "Python is a great programming language.",
#             "Deep learning is fascinating."
#         ],
#         'target': [
#             "Ciao, come stai?",
#             "Sto imparando il machine learning.",
#             "Il tempo Ã¨ bello oggi.",
#             "Python Ã¨ un ottimo linguaggio di programmazione.",
#             "Il deep learning Ã¨ affascinante."
#         ]
#     })
#
#     # Test tokenizer building
#     print("Building tokenizers...")
#     builder = TokenizerBuilder()
#     tokenizer_src = builder.build_tokenizer(sample_data['source'].tolist())
#     tokenizer_tgt = builder.build_tokenizer(sample_data['target'].tolist())
#
#     print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
#     print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")
#
#     # Test dataset
#     print("\nCreating dataset...")
#     dataset = BilingualDataset(
#         sample_data,
#         tokenizer_src,
#         tokenizer_tgt,
#         seq_len=64
#     )
#
#     print(f"Dataset size: {len(dataset)}")
#
#     # Get a sample
#     sample = dataset[0]
#     print(f"\nSample keys: {sample.keys()}")
#     print(f"Encoder input shape: {sample['encoder_input'].shape}")
#     print(f"Decoder input shape: {sample['decoder_input'].shape}")
#     print(f"Label shape: {sample['label'].shape}")
#     print(f"Source text: {sample['src_text']}")
#     print(f"Target text: {sample['tgt_text']}")
#
#
# # """
# # Dataset Module for Transformer Training
# # =======================================
# # Custom PyTorch Dataset class for sequence-to-sequence training
# # with support for dynamic tokenization and data loading.
# #
# # Author: Furkhan
# # """
# #
# # import torch
# # import torch.nn as nn
# # from torch.utils.data import Dataset, DataLoader, random_split
# # from pathlib import Path
# # from typing import List, Dict, Tuple, Optional, Iterator, Any
# # import pandas as pd
# #
# # from tokenizers import Tokenizer
# # from tokenizers.models import WordLevel, BPE
# # from tokenizers.trainers import WordLevelTrainer, BpeTrainer
# # from tokenizers.pre_tokenizers import Whitespace
# # from tokenizers.processors import TemplateProcessing
# #
# #
# # class BilingualDataset(Dataset):
# #     """
# #     PyTorch Dataset for bilingual/parallel text data.
# #
# #     Handles tokenization, padding, and mask generation for
# #     encoder-decoder transformer models.
# #     """
# #
# #     def __init__(self,
# #                  data: pd.DataFrame,
# #                  tokenizer_src: Tokenizer,
# #                  tokenizer_tgt: Tokenizer,
# #                  seq_len: int,
# #                  src_col: str = 'source',
# #                  tgt_col: str = 'target'):
# #         """
# #         Initialize the dataset.
# #
# #         Args:
# #             data: DataFrame with source and target columns
# #             tokenizer_src: Tokenizer for source language
# #             tokenizer_tgt: Tokenizer for target language
# #             seq_len: Maximum sequence length
# #             src_col: Name of source column
# #             tgt_col: Name of target column
# #         """
# #         super().__init__()
# #
# #         self.data = data.reset_index(drop=True)
# #         self.tokenizer_src = tokenizer_src
# #         self.tokenizer_tgt = tokenizer_tgt
# #         self.seq_len = seq_len
# #         self.src_col = src_col
# #         self.tgt_col = tgt_col
# #
# #         # Get special token IDs
# #         self.sos_token = torch.tensor(
# #             [tokenizer_tgt.token_to_id("[SOS]")],
# #             dtype=torch.int64
# #         )
# #         self.eos_token = torch.tensor(
# #             [tokenizer_tgt.token_to_id("[EOS]")],
# #             dtype=torch.int64
# #         )
# #         self.pad_token = torch.tensor(
# #             [tokenizer_tgt.token_to_id("[PAD]")],
# #             dtype=torch.int64
# #         )
# #         self.pad_token_id = tokenizer_tgt.token_to_id("[PAD]")
# #
# #     def __len__(self) -> int:
# #         return len(self.data)
# #
# #     def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
# #         """
# #         Get a single training example.
# #
# #         Args:
# #             idx: Index of the example
# #
# #         Returns:
# #             Dictionary containing:
# #                 - encoder_input: Tokenized source sequence
# #                 - decoder_input: Tokenized target sequence (with SOS)
# #                 - encoder_mask: Attention mask for encoder
# #                 - decoder_mask: Causal attention mask for decoder
# #                 - label: Target sequence (with EOS) for loss calculation
# #                 - src_text: Original source text
# #                 - tgt_text: Original target text
# #         """
# #         src_text = str(self.data.iloc[idx][self.src_col])
# #         tgt_text = str(self.data.iloc[idx][self.tgt_col])
# #
# #         # Tokenize source and target
# #         enc_input_tokens = self.tokenizer_src.encode(src_text).ids
# #         dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids
# #
# #         # Calculate padding needed
# #         # Encoder: [SOS] + tokens + [EOS] + padding
# #         enc_num_padding = self.seq_len - len(enc_input_tokens) - 2
# #         # Decoder input: [SOS] + tokens + padding
# #         dec_num_padding = self.seq_len - len(dec_input_tokens) - 1
# #
# #         # Handle sequences that are too long
# #         if enc_num_padding < 0:
# #             enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
# #             enc_num_padding = 0
# #
# #         if dec_num_padding < 0:
# #             dec_input_tokens = dec_input_tokens[:self.seq_len - 1]
# #             dec_num_padding = 0
# #
# #         # Build encoder input: [SOS] + tokens + [EOS] + [PAD]...
# #         encoder_input = torch.cat([
# #             self.sos_token,
# #             torch.tensor(enc_input_tokens, dtype=torch.int64),
# #             self.eos_token,
# #             torch.tensor([self.pad_token_id] * enc_num_padding, dtype=torch.int64)
# #         ], dim=0)
# #
# #         # Build decoder input: [SOS] + tokens + [PAD]...
# #         decoder_input = torch.cat([
# #             self.sos_token,
# #             torch.tensor(dec_input_tokens, dtype=torch.int64),
# #             torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
# #         ], dim=0)
# #
# #         # Build label: tokens + [EOS] + [PAD]...
# #         label = torch.cat([
# #             torch.tensor(dec_input_tokens, dtype=torch.int64),
# #             self.eos_token,
# #             torch.tensor([self.pad_token_id] * dec_num_padding, dtype=torch.int64)
# #         ], dim=0)
# #
# #         # Ensure correct sizes
# #         assert encoder_input.size(0) == self.seq_len, f"Encoder size mismatch: {encoder_input.size(0)} vs {self.seq_len}"
# #         assert decoder_input.size(0) == self.seq_len, f"Decoder size mismatch: {decoder_input.size(0)} vs {self.seq_len}"
# #         assert label.size(0) == self.seq_len, f"Label size mismatch: {label.size(0)} vs {self.seq_len}"
# #
# #         return {
# #             "encoder_input": encoder_input,
# #             "decoder_input": decoder_input,
# #             "encoder_mask": (encoder_input != self.pad_token_id).unsqueeze(0).unsqueeze(0).int(),
# #             "decoder_mask": (decoder_input != self.pad_token_id).unsqueeze(0).int() & causal_mask(decoder_input.size(0)),
# #             "label": label,
# #             "src_text": src_text,
# #             "tgt_text": tgt_text,
# #         }
# #
# #
# # def causal_mask(size: int) -> torch.Tensor:
# #     """
# #     Create a causal (triangular) mask for decoder self-attention.
# #
# #     Args:
# #         size: Sequence length
# #
# #     Returns:
# #         Boolean mask tensor of shape (1, size, size)
# #     """
# #     mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
# #     return mask == 0
# #
# #
# # class TokenizerBuilder:
# #     """
# #     Build and manage tokenizers for source and target languages.
# #     """
# #
# #     def __init__(self,
# #                  tokenizer_type: str = 'wordlevel',
# #                  min_frequency: int = 2,
# #                  vocab_size: int = 30000):
# #         """
# #         Initialize tokenizer builder.
# #
# #         Args:
# #             tokenizer_type: Type of tokenizer ('wordlevel' or 'bpe')
# #             min_frequency: Minimum token frequency for vocabulary
# #             vocab_size: Maximum vocabulary size (for BPE)
# #         """
# #         self.tokenizer_type = tokenizer_type
# #         self.min_frequency = min_frequency
# #         self.vocab_size = vocab_size
# #         self.special_tokens = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
# #
# #     def build_tokenizer(self,
# #                         texts: Iterator[str],
# #                         save_path: Optional[str] = None) -> Tokenizer:
# #         """
# #         Build a tokenizer from text data.
# #
# #         Args:
# #             texts: Iterator of text strings
# #             save_path: Optional path to save tokenizer
# #
# #         Returns:
# #             Trained Tokenizer object
# #         """
# #         if self.tokenizer_type == 'wordlevel':
# #             tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
# #             tokenizer.pre_tokenizer = Whitespace()
# #             trainer = WordLevelTrainer(
# #                 special_tokens=self.special_tokens,
# #                 min_frequency=self.min_frequency
# #             )
# #         elif self.tokenizer_type == 'bpe':
# #             tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
# #             tokenizer.pre_tokenizer = Whitespace()
# #             trainer = BpeTrainer(
# #                 special_tokens=self.special_tokens,
# #                 vocab_size=self.vocab_size,
# #                 min_frequency=self.min_frequency
# #             )
# #         else:
# #             raise ValueError(f"Unknown tokenizer type: {self.tokenizer_type}")
# #
# #         # Convert to list if needed (can only iterate once)
# #         texts_list = list(texts) if not isinstance(texts, list) else texts
# #
# #         # Train tokenizer
# #         tokenizer.train_from_iterator(texts_list, trainer=trainer)
# #
# #         # Save if path provided
# #         if save_path:
# #             Path(save_path).parent.mkdir(parents=True, exist_ok=True)
# #             tokenizer.save(save_path)
# #
# #         return tokenizer
# #
# #     @staticmethod
# #     def load_tokenizer(path: str) -> Tokenizer:
# #         """
# #         Load a tokenizer from file.
# #
# #         Args:
# #             path: Path to tokenizer file
# #
# #         Returns:
# #             Loaded Tokenizer object
# #         """
# #         return Tokenizer.from_file(path)
# #
# #
# # def get_or_build_tokenizer(data: pd.DataFrame,
# #                            column: str,
# #                            tokenizer_path: Optional[str] = None,
# #                            tokenizer_type: str = 'wordlevel',
# #                            min_frequency: int = 2) -> Tokenizer:
# #     """
# #     Get existing tokenizer or build a new one.
# #
# #     Args:
# #         data: DataFrame containing text data
# #         column: Column name to tokenize
# #         tokenizer_path: Path to save/load tokenizer
# #         tokenizer_type: Type of tokenizer to build
# #         min_frequency: Minimum token frequency
# #
# #     Returns:
# #         Tokenizer object
# #     """
# #     # Try to load existing tokenizer
# #     if tokenizer_path and Path(tokenizer_path).exists():
# #         return TokenizerBuilder.load_tokenizer(tokenizer_path)
# #
# #     # Build new tokenizer
# #     builder = TokenizerBuilder(
# #         tokenizer_type=tokenizer_type,
# #         min_frequency=min_frequency
# #     )
# #
# #     texts = data[column].astype(str).tolist()
# #     tokenizer = builder.build_tokenizer(texts, save_path=tokenizer_path)
# #
# #     return tokenizer
# #
# #
# # def create_dataloaders(data: pd.DataFrame,
# #                        config: Dict,
# #                        tokenizer_src: Optional[Tokenizer] = None,
# #                        tokenizer_tgt: Optional[Tokenizer] = None,
# #                        train_split: float = 0.9
# #                        ) -> Tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:
# #     """
# #     Create train and validation dataloaders from data.
# #
# #     Args:
# #         data: DataFrame with 'source' and 'target' columns
# #         config: Configuration dictionary
# #         tokenizer_src: Optional pre-built source tokenizer
# #         tokenizer_tgt: Optional pre-built target tokenizer
# #         train_split: Fraction of data for training
# #
# #     Returns:
# #         Tuple of (train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt)
# #     """
# #     # Build tokenizers if not provided
# #     if tokenizer_src is None:
# #         tokenizer_src = get_or_build_tokenizer(
# #             data,
# #             'source',
# #             tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('source'),
# #             tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
# #             # min_frequency=config.get('min_frequency', 2)
# #             min_frequency=config.get('min_frequency', 1)  # FIX: Use 1
# #         )
# #
# #     if tokenizer_tgt is None:
# #         tokenizer_tgt = get_or_build_tokenizer(
# #             data,
# #             'target',
# #             tokenizer_path=config.get('tokenizer_file', 'tokenizer_{0}.json').format('target'),
# #             tokenizer_type=config.get('tokenizer_type', 'wordlevel'),
# #             # min_frequency=config.get('min_frequency', 2)
# #             min_frequency=config.get('min_frequency', 1)
# #         )
# #
# #     # Split data
# #     train_size = int(train_split * len(data))
# #     val_size = len(data) - train_size
# #
# #     # Shuffle and split
# #     data_shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)
# #     train_data = data_shuffled.iloc[:train_size]
# #     val_data = data_shuffled.iloc[train_size:]
# #
# #     # Create datasets
# #     seq_len = config.get('seq_len', 128)
# #
# #     train_dataset = BilingualDataset(
# #         train_data, tokenizer_src, tokenizer_tgt, seq_len
# #     )
# #     val_dataset = BilingualDataset(
# #         val_data, tokenizer_src, tokenizer_tgt, seq_len
# #     )
# #
# #     # Find max lengths for info
# #     max_len_src = 0
# #     max_len_tgt = 0
# #     for _, row in data.iterrows():
# #         src_ids = tokenizer_src.encode(str(row['source'])).ids
# #         tgt_ids = tokenizer_tgt.encode(str(row['target'])).ids
# #         max_len_src = max(max_len_src, len(src_ids))
# #         max_len_tgt = max(max_len_tgt, len(tgt_ids))
# #
# #     print(f"Max source length: {max_len_src}")
# #     print(f"Max target length: {max_len_tgt}")
# #     print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
# #     print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")
# #
# #     # Create dataloaders
# #     batch_size = config.get('batch_size', 8)
# #
# #     train_dataloader = DataLoader(
# #         train_dataset,
# #         batch_size=batch_size,
# #         shuffle=True,
# #         num_workers=0,  # Set to 0 for Streamlit compatibility
# #         pin_memory=True if torch.cuda.is_available() else False
# #     )
# #
# #     val_dataloader = DataLoader(
# #         val_dataset,
# #         batch_size=1,  # Batch size 1 for validation
# #         shuffle=False,
# #         num_workers=0
# #     )
# #
# #     return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt
# #
# #
# # def get_dataset_info(dataloader: DataLoader) -> Dict[str, Any]:
# #     """
# #     Get information about a dataset.
# #
# #     Args:
# #         dataloader: PyTorch DataLoader
# #
# #     Returns:
# #         Dictionary with dataset statistics
# #     """
# #     dataset = dataloader.dataset
# #
# #     return {
# #         'num_samples': len(dataset),
# #         'batch_size': dataloader.batch_size,
# #         'num_batches': len(dataloader),
# #         'seq_len': dataset.seq_len,
# #     }
# #
# #
# # if __name__ == "__main__":
# #     # Test the dataset module
# #     import pandas as pd
# #
# #     # Create sample data
# #     sample_data = pd.DataFrame({
# #         'source': [
# #             "Hello, how are you?",
# #             "I am learning machine learning.",
# #             "The weather is nice today.",
# #             "Python is a great programming language.",
# #             "Deep learning is fascinating."
# #         ],
# #         'target': [
# #             "Ciao, come stai?",
# #             "Sto imparando il machine learning.",
# #             "Il tempo è bello oggi.",
# #             "Python è un ottimo linguaggio di programmazione.",
# #             "Il deep learning è affascinante."
# #         ]
# #     })
# #
# #     # Test tokenizer building
# #     print("Building tokenizers...")
# #     builder = TokenizerBuilder()
# #     tokenizer_src = builder.build_tokenizer(sample_data['source'].tolist())
# #     tokenizer_tgt = builder.build_tokenizer(sample_data['target'].tolist())
# #
# #     print(f"Source vocab size: {tokenizer_src.get_vocab_size()}")
# #     print(f"Target vocab size: {tokenizer_tgt.get_vocab_size()}")
# #
# #     # Test dataset
# #     print("\nCreating dataset...")
# #     dataset = BilingualDataset(
# #         sample_data,
# #         tokenizer_src,
# #         tokenizer_tgt,
# #         seq_len=64
# #     )
# #
# #     print(f"Dataset size: {len(dataset)}")
# #
# #     # Get a sample
# #     sample = dataset[0]
# #     print(f"\nSample keys: {sample.keys()}")
# #     print(f"Encoder input shape: {sample['encoder_input'].shape}")
# #     print(f"Decoder input shape: {sample['decoder_input'].shape}")
# #     print(f"Label shape: {sample['label'].shape}")
# #     print(f"Source text: {sample['src_text']}")
# #     print(f"Target text: {sample['tgt_text']}")
