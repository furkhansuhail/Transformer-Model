"""
Trainer Module for Transformer Model
=====================================
Training loop with Streamlit-compatible progress callbacks,
real-time metrics tracking, and model checkpointing.

Author: Furkhan
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
import time
import json

# Try to import torchmetrics for evaluation
try:
    import torchmetrics

    TORCHMETRICS_AVAILABLE = True
except ImportError:
    TORCHMETRICS_AVAILABLE = False

from model import build_transformer
from dataset import BilingualDataset, causal_mask, create_dataloaders
from config import get_config, get_weights_file_path, ensure_directories


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    epoch: int = 0
    step: int = 0
    loss: float = 0.0
    learning_rate: float = 0.0
    cer: float = 0.0
    wer: float = 0.0
    bleu: float = 0.0
    samples_per_second: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'epoch': self.epoch,
            'step': self.step,
            'loss': self.loss,
            'learning_rate': self.learning_rate,
            'cer': self.cer,
            'wer': self.wer,
            'bleu': self.bleu,
            'samples_per_second': self.samples_per_second
        }


@dataclass
class TrainingHistory:
    """Container for complete training history."""
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    cer_scores: List[float] = field(default_factory=list)
    wer_scores: List[float] = field(default_factory=list)
    bleu_scores: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'cer_scores': self.cer_scores,
            'wer_scores': self.wer_scores,
            'bleu_scores': self.bleu_scores,
            'learning_rates': self.learning_rates
        }

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'TrainingHistory':
        with open(path, 'r') as f:
            data = json.load(f)
        history = cls()
        for key, value in data.items():
            setattr(history, key, value)
        return history


class StreamlitTrainer:
    """
    Trainer class with Streamlit-compatible progress callbacks.

    Handles:
    - Model initialization
    - Training loop with real-time updates
    - Validation with metrics
    - Checkpointing
    - Early stopping
    """

    def __init__(self,
                 config: Dict,
                 data,  # DataFrame with source/target
                 progress_callback: Optional[Callable] = None,
                 log_callback: Optional[Callable] = None,
                 stop_flag: Optional[Callable] = None):
        """
        Initialize the trainer.

        Args:
            config: Configuration dictionary
            data: DataFrame with 'source' and 'target' columns
            progress_callback: Function(progress, status, metrics) for UI updates
            log_callback: Function(message) for logging
            stop_flag: Function() -> bool to check if training should stop
        """
        self.config = config
        self.data = data
        self.progress_callback = progress_callback or (lambda p, s, m: None)
        self.log_callback = log_callback or print
        self.stop_flag = stop_flag or (lambda: False)

        # Set device
        self.device = self._get_device()
        self.log_callback(f"Using device: {self.device}")

        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.train_dataloader = None
        self.val_dataloader = None
        self.tokenizer_src = None
        self.tokenizer_tgt = None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.history = TrainingHistory()

    def _get_device(self) -> torch.device:
        """Get the best available device."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.log_callback(f"GPU: {torch.cuda.get_device_name(0)}")
            self.log_callback(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            self.log_callback("Using Apple MPS")
        else:
            device = torch.device("cpu")
            self.log_callback("Using CPU")
        return device

    def setup(self):
        """Setup model, dataloaders, optimizer, etc."""
        self.log_callback("Setting up training...")

        # Create dataloaders and tokenizers
        self.log_callback("Building tokenizers and dataloaders...")
        (self.train_dataloader,
         self.val_dataloader,
         self.tokenizer_src,
         self.tokenizer_tgt) = create_dataloaders(self.data, self.config)

        # Get vocab sizes
        src_vocab_size = self.tokenizer_src.get_vocab_size()
        tgt_vocab_size = self.tokenizer_tgt.get_vocab_size()
        self.log_callback(f"Source vocab: {src_vocab_size}, Target vocab: {tgt_vocab_size}")

        # Build model
        self.log_callback("Building model...")
        self.model = build_transformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            src_seq_len=self.config.get('seq_len', 128),
            tgt_seq_len=self.config.get('seq_len', 128),
            d_model=self.config.get('d_model', 256),
            N=self.config.get('n_layers', 4),
            h=self.config.get('n_heads', 8),
            dropout=self.config.get('dropout', 0.1),
            d_ff=self.config.get('d_ff', 1024)
        ).to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.log_callback(f"Total parameters: {total_params:,}")
        self.log_callback(f"Trainable parameters: {trainable_params:,}")

        # Setup optimizer - use AdamW with weight decay for better regularization
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.get('lr', 3e-4),
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=0.01
        )

        # Learning rate scheduler strategy
        # For small datasets (< 10000 samples), use constant LR
        # warmup_steps=4000 is too high for small datasets and breaks training
        lr_strategy = self.config.get('lr_strategy', 'constant')
        num_samples = len(self.data)

        if lr_strategy == 'warmup' and num_samples > 10000:
            # Only use warmup for large datasets
            d_model = self.config.get('d_model', 256)
            total_steps = self.config.get('num_epochs', 10) * (num_samples // self.config.get('batch_size', 8))
            warmup_steps = max(100, total_steps // 10)  # 10% warmup, minimum 100 steps

            def lr_lambda(step):
                if step == 0:
                    step = 1
                return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)

            self.scheduler = LambdaLR(self.optimizer, lr_lambda)
            self.log_callback(f"Using warmup scheduler with {warmup_steps} warmup steps")
        else:
            # Constant learning rate for small datasets (recommended)
            self.scheduler = None
            self.log_callback(f"Using constant learning rate: {self.config.get('lr', 3e-4)}")

        # Setup loss function
        pad_token_id = self.tokenizer_tgt.token_to_id('[PAD]')
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=pad_token_id,
            label_smoothing=0.1
        ).to(self.device)

        # Ensure directories exist
        ensure_directories(self.config)

        self.log_callback("Setup complete!")

    def train(self) -> Tuple[nn.Module, Any, Any, List[Dict]]:
        """
        Main training loop.

        Returns:
            Tuple of (model, tokenizer_src, tokenizer_tgt, history)
        """
        # Setup if not already done
        if self.model is None:
            self.setup()

        num_epochs = self.config.get('num_epochs', 10)
        total_steps = num_epochs * len(self.train_dataloader)

        self.log_callback(f"Starting training for {num_epochs} epochs...")
        self.log_callback(f"Total steps: {total_steps}")

        try:
            for epoch in range(num_epochs):
                if self.stop_flag():
                    self.log_callback("Training stopped by user")
                    break

                self.current_epoch = epoch
                epoch_loss = self._train_epoch(epoch, num_epochs, total_steps)

                # Validation
                val_metrics = self._validate(epoch)

                # Update history
                self.history.train_losses.append(epoch_loss)
                self.history.cer_scores.append(val_metrics.get('cer', 0))
                self.history.wer_scores.append(val_metrics.get('wer', 0))
                self.history.bleu_scores.append(val_metrics.get('bleu', 0))
                self.history.learning_rates.append(self.optimizer.param_groups[0]['lr'])

                # Save checkpoint
                self._save_checkpoint(epoch, epoch_loss)

                # Check for best model
                if epoch_loss < self.best_val_loss:
                    self.best_val_loss = epoch_loss
                    self._save_checkpoint(epoch, epoch_loss, is_best=True)

        except Exception as e:
            self.log_callback(f"Training error: {str(e)}")
            raise

        self.log_callback("Training complete!")

        # Return results
        return (
            self.model,
            self.tokenizer_src,
            self.tokenizer_tgt,
            self.history.to_dict()
        )

    def _train_epoch(self, epoch: int, num_epochs: int, total_steps: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number
            num_epochs: Total number of epochs
            total_steps: Total steps across all epochs

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_dataloader)
        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_dataloader):
            if self.stop_flag():
                break

            # Move to device
            encoder_input = batch['encoder_input'].to(self.device)
            decoder_input = batch['decoder_input'].to(self.device)
            encoder_mask = batch['encoder_mask'].to(self.device)
            decoder_mask = batch['decoder_mask'].to(self.device)
            label = batch['label'].to(self.device)

            # Forward pass
            encoder_output = self.model.encode(encoder_input, encoder_mask)
            decoder_output = self.model.decode(
                encoder_output, encoder_mask, decoder_input, decoder_mask
            )
            proj_output = self.model.project(decoder_output)

            # Compute loss
            loss = self.loss_fn(
                proj_output.view(-1, self.tokenizer_tgt.get_vocab_size()),
                label.view(-1)
            )

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Optimizer step
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

            # Update metrics
            total_loss += loss.item()
            self.global_step += 1

            # Calculate progress
            epoch_progress = (batch_idx + 1) / num_batches
            overall_progress = (epoch * num_batches + batch_idx + 1) / total_steps

            # Calculate speed
            elapsed = time.time() - start_time
            samples_per_sec = ((batch_idx + 1) * self.config.get('batch_size', 8)) / elapsed

            # Update UI
            metrics = {
                'loss': loss.item(),
                'epoch': f"{epoch + 1}/{num_epochs}",
                'step': self.global_step,
                'lr': self.optimizer.param_groups[0]['lr'],
                'samples_per_second': samples_per_sec
            }

            status = f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{num_batches} | Loss: {loss.item():.4f}"

            # Update UI less frequently to prevent WebSocket overload
            if batch_idx % 5 == 0 or batch_idx == num_batches - 1:
                self.progress_callback(overall_progress, status, metrics)

            # Log periodically
            if batch_idx % 50 == 0:
                self.log_callback(status)

        avg_loss = total_loss / num_batches
        self.log_callback(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")

        return avg_loss

    def _validate(self, epoch: int, num_examples: int = 5) -> Dict:
        """
        Run validation and compute metrics.

        Args:
            epoch: Current epoch
            num_examples: Number of examples to show

        Returns:
            Dictionary of metrics
        """
        self.model.eval()

        predictions = []
        references = []

        self.log_callback(f"\n--- Validation (Epoch {epoch + 1}) ---")

        with torch.no_grad():
            for idx, batch in enumerate(self.val_dataloader):
                if idx >= num_examples:
                    break

                encoder_input = batch['encoder_input'].to(self.device)
                encoder_mask = batch['encoder_mask'].to(self.device)

                # Greedy decode
                model_out = self._greedy_decode(
                    encoder_input,
                    encoder_mask,
                    max_len=self.config.get('seq_len', 128)
                )

                # Decode tokens to text
                source_text = batch['src_text'][0]
                target_text = batch['tgt_text'][0]
                predicted_text = self.tokenizer_tgt.decode(model_out.cpu().numpy())

                predictions.append(predicted_text)
                references.append(target_text)

                # Log example
                self.log_callback(f"Source: {source_text[:100]}...")
                self.log_callback(f"Target: {target_text[:100]}...")
                self.log_callback(f"Predicted: {predicted_text[:100]}...")
                self.log_callback("-" * 50)

        # Compute metrics
        metrics = {}

        if TORCHMETRICS_AVAILABLE and predictions and references:
            try:
                # Character Error Rate
                cer_metric = torchmetrics.text.CharErrorRate()
                metrics['cer'] = float(cer_metric(predictions, references))

                # Word Error Rate
                wer_metric = torchmetrics.text.WordErrorRate()
                metrics['wer'] = float(wer_metric(predictions, references))

                # BLEU Score
                bleu_metric = torchmetrics.text.BLEUScore()
                metrics['bleu'] = float(bleu_metric(predictions, references))

                self.log_callback(
                    f"CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | BLEU: {metrics['bleu']:.4f}")

            except Exception as e:
                self.log_callback(f"Error computing metrics: {e}")

        # Update progress with validation metrics
        self.progress_callback(
            (self.current_epoch + 1) / self.config.get('num_epochs', 10),
            f"Validation complete - Epoch {epoch + 1}",
            metrics
        )

        return metrics

    def _greedy_decode(self,
                       source: torch.Tensor,
                       source_mask: torch.Tensor,
                       max_len: int) -> torch.Tensor:
        """
        Greedy decoding for inference.

        Args:
            source: Source sequence tensor
            source_mask: Source attention mask
            max_len: Maximum output length

        Returns:
            Decoded token IDs
        """
        sos_idx = self.tokenizer_tgt.token_to_id('[SOS]')
        eos_idx = self.tokenizer_tgt.token_to_id('[EOS]')

        # Encode source
        encoder_output = self.model.encode(source, source_mask)

        # Initialize decoder input with SOS
        decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(self.device)

        while decoder_input.size(1) < max_len:
            # Build decoder mask
            decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(self.device)

            # Decode
            out = self.model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

            # Project to vocabulary
            prob = self.model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)

            # Append prediction
            decoder_input = torch.cat([
                decoder_input,
                torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(self.device)
            ], dim=1)

            # Stop if EOS
            if next_word.item() == eos_idx:
                break

        return decoder_input.squeeze(0)

    def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch
            loss: Current loss
            is_best: Whether this is the best model so far
        """
        model_folder = self.config.get('model_folder', 'weights')
        Path(model_folder).mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'loss': loss,
            'global_step': self.global_step,
            'config': self.config
        }

        # Save regular checkpoint
        checkpoint_path = get_weights_file_path(self.config, f"{epoch:02d}")
        torch.save(checkpoint, checkpoint_path)
        self.log_callback(f"Saved checkpoint: {checkpoint_path}")

        # Save best model
        if is_best:
            best_path = Path(model_folder) / "best_model.pt"
            torch.save(checkpoint, best_path)
            self.log_callback(f"Saved best model: {best_path}")

        # Save history
        history_path = Path(model_folder) / "training_history.json"
        self.history.save(str(history_path))

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load a checkpoint to resume training.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        if not Path(checkpoint_path).exists():
            self.log_callback(f"Checkpoint not found: {checkpoint_path}")
            return

        self.log_callback(f"Loading checkpoint: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if self.model is None:
            self.setup()

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint.get('epoch', 0) + 1
        self.global_step = checkpoint.get('global_step', 0)

        self.log_callback(f"Resumed from epoch {self.current_epoch}")


def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    """
    Standalone greedy decode function for inference.

    Args:
        model: Transformer model
        source: Source sequence tensor
        source_mask: Source attention mask
        tokenizer_src: Source tokenizer
        tokenizer_tgt: Target tokenizer
        max_len: Maximum output length
        device: torch device

    Returns:
        Decoded token IDs
    """
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    # Encode source
    encoder_output = model.encode(source, source_mask)

    # Initialize decoder input
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)

    while decoder_input.size(1) < max_len:
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        prob = model.project(out[:, -1])
        _, next_word = torch.max(prob, dim=1)

        decoder_input = torch.cat([
            decoder_input,
            torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)
        ], dim=1)

        if next_word.item() == eos_idx:
            break

    return decoder_input.squeeze(0)


def get_model(config: Dict, vocab_src_len: int, vocab_tgt_len: int) -> nn.Module:
    """
    Build and return a transformer model.

    Args:
        config: Configuration dictionary
        vocab_src_len: Source vocabulary size
        vocab_tgt_len: Target vocabulary size

    Returns:
        Transformer model
    """
    model = build_transformer(
        src_vocab_size=vocab_src_len,
        tgt_vocab_size=vocab_tgt_len,
        src_seq_len=config.get('seq_len', 128),
        tgt_seq_len=config.get('seq_len', 128),
        d_model=config.get('d_model', 256),
        N=config.get('n_layers', 4),
        h=config.get('n_heads', 8),
        dropout=config.get('dropout', 0.1),
        d_ff=config.get('d_ff', 1024)
    )
    return model


if __name__ == "__main__":
    # Test the trainer with sample data
    import pandas as pd

    # Create sample data
    sample_data = pd.DataFrame({
        'source': [
                      "Hello, how are you?",
                      "I am learning machine learning.",
                      "The weather is nice today.",
                      "Python is a great programming language.",
                      "Deep learning is fascinating.",
                      "This is a test sentence.",
                      "Machine translation is useful.",
                      "Neural networks are powerful.",
                      "Training takes time.",
                      "Practice makes perfect."
                  ] * 10,  # Repeat for more data
        'target': [
                      "Ciao, come stai?",
                      "Sto imparando il machine learning.",
                      "Il tempo Ã¨ bello oggi.",
                      "Python Ã¨ un ottimo linguaggio.",
                      "Il deep learning Ã¨ affascinante.",
                      "Questa Ã¨ una frase di prova.",
                      "La traduzione automatica Ã¨ utile.",
                      "Le reti neurali sono potenti.",
                      "L'allenamento richiede tempo.",
                      "La pratica rende perfetti."
                  ] * 10
    })

    # Test configuration
    config = {
        'batch_size': 4,
        'num_epochs': 2,
        'lr': 1e-4,
        'seq_len': 64,
        'd_model': 128,
        'n_heads': 4,
        'n_layers': 2,
        'd_ff': 256,
        'dropout': 0.1,
        'model_folder': 'test_weights'
    }


    # Create trainer
    def progress_callback(progress, status, metrics):
        print(f"[{progress * 100:.1f}%] {status}")


    trainer = StreamlitTrainer(
        config=config,
        data=sample_data,
        progress_callback=progress_callback
    )

    # Train
    print("Starting training test...")
    model, tok_src, tok_tgt, history = trainer.train()

    print("\nTraining complete!")
    print(f"Final loss: {history['train_losses'][-1]:.4f}")


# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================



# """
# FIXED Trainer Module for Transformer Model
# ===========================================
# This version fixes critical issues in the original trainer:
#
# 1. Learning Rate Scheduler: warmup_steps adjusted for small datasets
# 2. Tokenizer: Uses min_frequency=1 to preserve all words
# 3. Added option to use simple constant LR instead of warmup scheduler
# 4. Better logging and diagnostics
#
# Author: Furkhan (Fixed version)
# """
#
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torch.optim import Adam, AdamW
# from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, CosineAnnealingLR
# from pathlib import Path
# from typing import Dict, List, Tuple, Optional, Callable, Any
# from dataclasses import dataclass, field
# import time
# import json
# import math
#
# # Try to import torchmetrics for evaluation
# try:
#     import torchmetrics
#
#     TORCHMETRICS_AVAILABLE = True
# except ImportError:
#     TORCHMETRICS_AVAILABLE = False
#
# from model import build_transformer
# from config import get_config, get_weights_file_path, ensure_directories
#
#
# # ============================================================================
# # FIXED Dataset Functions
# # ============================================================================
#
# def create_dataloaders_fixed(data, config, train_split=0.9):
#     """
#     Fixed version of create_dataloaders with better tokenizer settings.
#
#     Key fixes:
#     - min_frequency=1 to preserve all words (critical for small datasets)
#     - Option to use BPE tokenization for better subword handling
#     """
#     import pandas as pd
#     from tokenizers import Tokenizer
#     from tokenizers.models import WordLevel, BPE
#     from tokenizers.trainers import WordLevelTrainer, BpeTrainer
#     from tokenizers.pre_tokenizers import Whitespace
#     from dataset import BilingualDataset
#
#     # FIX: Use min_frequency=1 for small datasets
#     min_frequency = config.get('min_frequency', 1)  # Changed default to 1!
#     tokenizer_type = config.get('tokenizer_type', 'wordlevel')
#
#     print(f"[FIX] Building tokenizers with min_frequency={min_frequency}")
#
#     special_tokens = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
#
#     # Build source tokenizer
#     if tokenizer_type == 'wordlevel':
#         tokenizer_src = Tokenizer(WordLevel(unk_token="[UNK]"))
#         tokenizer_src.pre_tokenizer = Whitespace()
#         trainer_src = WordLevelTrainer(
#             special_tokens=special_tokens,
#             min_frequency=min_frequency
#         )
#     else:  # BPE
#         tokenizer_src = Tokenizer(BPE(unk_token="[UNK]"))
#         tokenizer_src.pre_tokenizer = Whitespace()
#         trainer_src = BpeTrainer(
#             special_tokens=special_tokens,
#             vocab_size=config.get('vocab_size', 5000),
#             min_frequency=min_frequency
#         )
#
#     # Build target tokenizer
#     if tokenizer_type == 'wordlevel':
#         tokenizer_tgt = Tokenizer(WordLevel(unk_token="[UNK]"))
#         tokenizer_tgt.pre_tokenizer = Whitespace()
#         trainer_tgt = WordLevelTrainer(
#             special_tokens=special_tokens,
#             min_frequency=min_frequency
#         )
#     else:  # BPE
#         tokenizer_tgt = Tokenizer(BPE(unk_token="[UNK]"))
#         tokenizer_tgt.pre_tokenizer = Whitespace()
#         trainer_tgt = BpeTrainer(
#             special_tokens=special_tokens,
#             vocab_size=config.get('vocab_size', 5000),
#             min_frequency=min_frequency
#         )
#
#     # Train tokenizers
#     source_texts = data['source'].astype(str).tolist()
#     target_texts = data['target'].astype(str).tolist()
#
#     tokenizer_src.train_from_iterator(source_texts, trainer=trainer_src)
#     tokenizer_tgt.train_from_iterator(target_texts, trainer=trainer_tgt)
#
#     print(f"[FIX] Source vocab size: {tokenizer_src.get_vocab_size()}")
#     print(f"[FIX] Target vocab size: {tokenizer_tgt.get_vocab_size()}")
#
#     # Split data
#     train_size = int(train_split * len(data))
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
#     # Create dataloaders
#     batch_size = config.get('batch_size', 8)
#
#     train_dataloader = DataLoader(
#         train_dataset,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=0,
#         pin_memory=True if torch.cuda.is_available() else False
#     )
#
#     val_dataloader = DataLoader(
#         val_dataset,
#         batch_size=1,
#         shuffle=False,
#         num_workers=0
#     )
#
#     return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt
#
#
# @dataclass
# class TrainingMetrics:
#     """Container for training metrics."""
#     epoch: int = 0
#     step: int = 0
#     loss: float = 0.0
#     learning_rate: float = 0.0
#     cer: float = 0.0
#     wer: float = 0.0
#     bleu: float = 0.0
#     samples_per_second: float = 0.0
#
#     def to_dict(self) -> Dict:
#         return {
#             'epoch': self.epoch,
#             'step': self.step,
#             'loss': self.loss,
#             'learning_rate': self.learning_rate,
#             'cer': self.cer,
#             'wer': self.wer,
#             'bleu': self.bleu,
#             'samples_per_second': self.samples_per_second
#         }
#
#
# @dataclass
# class TrainingHistory:
#     """Container for complete training history."""
#     train_losses: List[float] = field(default_factory=list)
#     val_losses: List[float] = field(default_factory=list)
#     cer_scores: List[float] = field(default_factory=list)
#     wer_scores: List[float] = field(default_factory=list)
#     bleu_scores: List[float] = field(default_factory=list)
#     learning_rates: List[float] = field(default_factory=list)
#
#     def to_dict(self) -> Dict:
#         return {
#             'train_losses': self.train_losses,
#             'val_losses': self.val_losses,
#             'cer_scores': self.cer_scores,
#             'wer_scores': self.wer_scores,
#             'bleu_scores': self.bleu_scores,
#             'learning_rates': self.learning_rates
#         }
#
#     def save(self, path: str):
#         with open(path, 'w') as f:
#             json.dump(self.to_dict(), f, indent=2)
#
#     @classmethod
#     def load(cls, path: str) -> 'TrainingHistory':
#         with open(path, 'r') as f:
#             data = json.load(f)
#         history = cls()
#         for key, value in data.items():
#             setattr(history, key, value)
#         return history
#
#
# class StreamlitTrainer:
#     """
#     FIXED Trainer class with proper learning rate scheduling for small datasets.
#
#     Key fixes:
#     1. Warmup steps automatically scaled to dataset size
#     2. Option for constant learning rate (better for small datasets)
#     3. Proper tokenizer settings
#     4. Better gradient clipping
#     """
#
#     def __init__(self,
#                  config: Dict,
#                  data,  # DataFrame with source/target
#                  progress_callback: Optional[Callable] = None,
#                  log_callback: Optional[Callable] = None,
#                  stop_flag: Optional[Callable] = None):
#         """
#         Initialize the trainer.
#         """
#         self.config = config
#         self.data = data
#         self.progress_callback = progress_callback or (lambda p, s, m: None)
#         self.log_callback = log_callback or print
#         self.stop_flag = stop_flag or (lambda: False)
#
#         # Set device
#         self.device = self._get_device()
#         self.log_callback(f"Using device: {self.device}")
#
#         # Initialize components
#         self.model = None
#         self.optimizer = None
#         self.scheduler = None
#         self.loss_fn = None
#         self.train_dataloader = None
#         self.val_dataloader = None
#         self.tokenizer_src = None
#         self.tokenizer_tgt = None
#
#         # Training state
#         self.current_epoch = 0
#         self.global_step = 0
#         self.best_val_loss = float('inf')
#         self.history = TrainingHistory()
#
#     def _get_device(self) -> torch.device:
#         """Get the best available device."""
#         if torch.cuda.is_available():
#             device = torch.device("cuda")
#             self.log_callback(f"GPU: {torch.cuda.get_device_name(0)}")
#             self.log_callback(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
#         elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
#             device = torch.device("mps")
#             self.log_callback("Using Apple MPS")
#         else:
#             device = torch.device("cpu")
#             self.log_callback("Using CPU")
#         return device
#
#     def setup(self):
#         """Setup model, dataloaders, optimizer, etc. WITH FIXES."""
#         self.log_callback("=" * 60)
#         self.log_callback("FIXED TRAINER - Setting up training...")
#         self.log_callback("=" * 60)
#
#         # FIX: Use the fixed dataloader creation
#         self.log_callback("[FIX] Building tokenizers with min_frequency=1")
#         (self.train_dataloader,
#          self.val_dataloader,
#          self.tokenizer_src,
#          self.tokenizer_tgt) = create_dataloaders_fixed(self.data, self.config)
#
#         # Get vocab sizes
#         src_vocab_size = self.tokenizer_src.get_vocab_size()
#         tgt_vocab_size = self.tokenizer_tgt.get_vocab_size()
#         self.log_callback(f"Source vocab: {src_vocab_size}, Target vocab: {tgt_vocab_size}")
#
#         # Build model
#         self.log_callback("Building model...")
#         self.model = build_transformer(
#             src_vocab_size=src_vocab_size,
#             tgt_vocab_size=tgt_vocab_size,
#             src_seq_len=self.config.get('seq_len', 128),
#             tgt_seq_len=self.config.get('seq_len', 128),
#             d_model=self.config.get('d_model', 256),
#             N=self.config.get('n_layers', 4),
#             h=self.config.get('n_heads', 8),
#             dropout=self.config.get('dropout', 0.1),
#             d_ff=self.config.get('d_ff', 1024)
#         ).to(self.device)
#
#         # Count parameters
#         total_params = sum(p.numel() for p in self.model.parameters())
#         trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
#         self.log_callback(f"Total parameters: {total_params:,}")
#         self.log_callback(f"Trainable parameters: {trainable_params:,}")
#
#         # Calculate total steps for scheduler
#         num_epochs = self.config.get('num_epochs', 10)
#         steps_per_epoch = len(self.train_dataloader)
#         total_steps = num_epochs * steps_per_epoch
#         self.log_callback(f"Total training steps: {total_steps}")
#
#         # FIX: Choose appropriate learning rate strategy
#         lr_strategy = self.config.get('lr_strategy', 'constant')  # constant, warmup, onecycle
#         base_lr = self.config.get('lr', 1e-4)
#
#         # Setup optimizer - AdamW often works better
#         self.optimizer = AdamW(
#             self.model.parameters(),
#             lr=base_lr,
#             betas=(0.9, 0.98),
#             eps=1e-9,
#             weight_decay=0.01
#         )
#
#         if lr_strategy == 'constant':
#             # FIX: Use constant learning rate for small datasets
#             self.log_callback(f"[FIX] Using CONSTANT learning rate: {base_lr}")
#             self.scheduler = None  # No scheduler
#
#         elif lr_strategy == 'warmup':
#             # FIX: Scale warmup steps appropriately
#             # Original had 4000, but with 620 total steps that's way too much
#             # Rule of thumb: warmup should be ~5-10% of total steps
#             warmup_steps = self.config.get('warmup_steps', max(10, total_steps // 10))
#             d_model = self.config.get('d_model', 256)
#
#             self.log_callback(f"[FIX] Using warmup scheduler with {warmup_steps} warmup steps (was 4000!)")
#
#             def lr_lambda(step):
#                 if step == 0:
#                     step = 1
#                 return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)
#
#             self.scheduler = LambdaLR(self.optimizer, lr_lambda)
#
#         elif lr_strategy == 'onecycle':
#             # OneCycleLR often works well for small datasets
#             self.log_callback(f"[FIX] Using OneCycleLR with max_lr={base_lr * 10}")
#             self.scheduler = OneCycleLR(
#                 self.optimizer,
#                 max_lr=base_lr * 10,
#                 total_steps=total_steps,
#                 pct_start=0.1,
#                 anneal_strategy='cos'
#             )
#
#         # Setup loss function
#         pad_token_id = self.tokenizer_tgt.token_to_id('[PAD]')
#         self.loss_fn = nn.CrossEntropyLoss(
#             ignore_index=pad_token_id,
#             label_smoothing=0.1
#         ).to(self.device)
#
#         # Ensure directories exist
#         ensure_directories(self.config)
#
#         self.log_callback("=" * 60)
#         self.log_callback("Setup complete!")
#         self.log_callback("=" * 60)
#
#     def train(self) -> Tuple[nn.Module, Any, Any, Dict]:
#         """
#         Main training loop with fixes.
#         """
#         # Setup if not already done
#         if self.model is None:
#             self.setup()
#
#         num_epochs = self.config.get('num_epochs', 10)
#         total_steps = num_epochs * len(self.train_dataloader)
#
#         self.log_callback(f"Starting training for {num_epochs} epochs...")
#         self.log_callback(f"Total steps: {total_steps}")
#
#         try:
#             for epoch in range(num_epochs):
#                 if self.stop_flag():
#                     self.log_callback("Training stopped by user")
#                     break
#
#                 self.current_epoch = epoch
#                 epoch_loss = self._train_epoch(epoch, num_epochs, total_steps)
#
#                 # Validation
#                 val_metrics = self._validate(epoch)
#
#                 # Update history
#                 self.history.train_losses.append(epoch_loss)
#                 self.history.cer_scores.append(val_metrics.get('cer', 0))
#                 self.history.wer_scores.append(val_metrics.get('wer', 0))
#                 self.history.bleu_scores.append(val_metrics.get('bleu', 0))
#                 self.history.learning_rates.append(self.optimizer.param_groups[0]['lr'])
#
#                 # Save checkpoint
#                 self._save_checkpoint(epoch, epoch_loss)
#
#                 # Check for best model
#                 if epoch_loss < self.best_val_loss:
#                     self.best_val_loss = epoch_loss
#                     self._save_checkpoint(epoch, epoch_loss, is_best=True)
#
#         except Exception as e:
#             self.log_callback(f"Training error: {str(e)}")
#             raise
#
#         self.log_callback("Training complete!")
#
#         # Return results
#         return (
#             self.model,
#             self.tokenizer_src,
#             self.tokenizer_tgt,
#             self.history.to_dict()
#         )
#
#     def _train_epoch(self, epoch: int, num_epochs: int, total_steps: int) -> float:
#         """
#         Train for one epoch with proper LR logging.
#         """
#         self.model.train()
#         total_loss = 0.0
#         num_batches = len(self.train_dataloader)
#         start_time = time.time()
#
#         for batch_idx, batch in enumerate(self.train_dataloader):
#             if self.stop_flag():
#                 break
#
#             # Move to device
#             encoder_input = batch['encoder_input'].to(self.device)
#             decoder_input = batch['decoder_input'].to(self.device)
#             encoder_mask = batch['encoder_mask'].to(self.device)
#             decoder_mask = batch['decoder_mask'].to(self.device)
#             label = batch['label'].to(self.device)
#
#             # Forward pass
#             encoder_output = self.model.encode(encoder_input, encoder_mask)
#             decoder_output = self.model.decode(
#                 encoder_output, encoder_mask, decoder_input, decoder_mask
#             )
#             proj_output = self.model.project(decoder_output)
#
#             # Compute loss
#             loss = self.loss_fn(
#                 proj_output.view(-1, self.tokenizer_tgt.get_vocab_size()),
#                 label.view(-1)
#             )
#
#             # Backward pass
#             self.optimizer.zero_grad(set_to_none=True)
#             loss.backward()
#
#             # Gradient clipping (important for stability)
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#
#             # Optimizer step
#             self.optimizer.step()
#
#             # Scheduler step (if using one)
#             if self.scheduler is not None:
#                 self.scheduler.step()
#
#             # Update metrics
#             total_loss += loss.item()
#             self.global_step += 1
#
#             # Get current learning rate
#             current_lr = self.optimizer.param_groups[0]['lr']
#
#             # Calculate progress
#             epoch_progress = (batch_idx + 1) / num_batches
#             overall_progress = (epoch * num_batches + batch_idx + 1) / total_steps
#
#             # Calculate speed
#             elapsed = time.time() - start_time
#             samples_per_sec = ((batch_idx + 1) * self.config.get('batch_size', 8)) / elapsed
#
#             # Update UI
#             metrics = {
#                 'loss': loss.item(),
#                 'epoch': f"{epoch + 1}/{num_epochs}",
#                 'step': self.global_step,
#                 'lr': current_lr,
#                 'samples_per_second': samples_per_sec
#             }
#
#             status = f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{num_batches} | Loss: {loss.item():.4f} | LR: {current_lr:.2e}"
#             self.progress_callback(overall_progress, status, metrics)
#
#             # Log periodically
#             if batch_idx % 10 == 0:
#                 self.log_callback(status)
#
#         avg_loss = total_loss / num_batches
#         self.log_callback(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
#
#         return avg_loss
#
#     def _validate(self, epoch: int, num_examples: int = 5) -> Dict:
#         """
#         Run validation and compute metrics.
#         """
#         from dataset import causal_mask
#
#         self.model.eval()
#
#         predictions = []
#         references = []
#
#         self.log_callback(f"\n--- Validation (Epoch {epoch + 1}) ---")
#
#         with torch.no_grad():
#             for idx, batch in enumerate(self.val_dataloader):
#                 if idx >= num_examples:
#                     break
#
#                 encoder_input = batch['encoder_input'].to(self.device)
#                 encoder_mask = batch['encoder_mask'].to(self.device)
#
#                 # Greedy decode
#                 model_out = self._greedy_decode(
#                     encoder_input,
#                     encoder_mask,
#                     max_len=self.config.get('seq_len', 128)
#                 )
#
#                 # Decode tokens to text
#                 source_text = batch['src_text'][0]
#                 target_text = batch['tgt_text'][0]
#                 predicted_text = self.tokenizer_tgt.decode(model_out.cpu().numpy())
#
#                 predictions.append(predicted_text)
#                 references.append(target_text)
#
#                 # Log example
#                 self.log_callback(f"Source: {source_text[:80]}...")
#                 self.log_callback(f"Target: {target_text[:80]}...")
#                 self.log_callback(f"Predicted: {predicted_text[:80]}...")
#                 self.log_callback("-" * 50)
#
#         # Compute metrics
#         metrics = {}
#
#         if TORCHMETRICS_AVAILABLE and predictions and references:
#             try:
#                 # Character Error Rate
#                 cer_metric = torchmetrics.text.CharErrorRate()
#                 metrics['cer'] = float(cer_metric(predictions, references))
#
#                 # Word Error Rate
#                 wer_metric = torchmetrics.text.WordErrorRate()
#                 metrics['wer'] = float(wer_metric(predictions, references))
#
#                 # BLEU Score
#                 bleu_metric = torchmetrics.text.BLEUScore()
#                 metrics['bleu'] = float(bleu_metric(predictions, references))
#
#                 self.log_callback(
#                     f"CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | BLEU: {metrics['bleu']:.4f}")
#
#             except Exception as e:
#                 self.log_callback(f"Error computing metrics: {e}")
#
#         # Update progress with validation metrics
#         self.progress_callback(
#             (self.current_epoch + 1) / self.config.get('num_epochs', 10),
#             f"Validation complete - Epoch {epoch + 1}",
#             metrics
#         )
#
#         return metrics
#
#     def _greedy_decode(self,
#                        source: torch.Tensor,
#                        source_mask: torch.Tensor,
#                        max_len: int) -> torch.Tensor:
#         """
#         Greedy decoding for inference.
#         """
#         from dataset import causal_mask
#
#         sos_idx = self.tokenizer_tgt.token_to_id('[SOS]')
#         eos_idx = self.tokenizer_tgt.token_to_id('[EOS]')
#
#         # Encode source
#         encoder_output = self.model.encode(source, source_mask)
#
#         # Initialize decoder input with SOS
#         decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(self.device)
#
#         while decoder_input.size(1) < max_len:
#             # Build decoder mask
#             decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(self.device)
#
#             # Decode
#             out = self.model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
#
#             # Project to vocabulary
#             prob = self.model.project(out[:, -1])
#             _, next_word = torch.max(prob, dim=1)
#
#             # Append prediction
#             decoder_input = torch.cat([
#                 decoder_input,
#                 torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(self.device)
#             ], dim=1)
#
#             # Stop if EOS
#             if next_word.item() == eos_idx:
#                 break
#
#         return decoder_input.squeeze(0)
#
#     def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
#         """
#         Save model checkpoint.
#         """
#         model_folder = self.config.get('model_folder', 'weights')
#         Path(model_folder).mkdir(parents=True, exist_ok=True)
#
#         checkpoint = {
#             'epoch': epoch,
#             'model_state_dict': self.model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'loss': loss,
#             'global_step': self.global_step,
#             'config': self.config
#         }
#
#         if self.scheduler is not None:
#             checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
#
#         # Save regular checkpoint
#         checkpoint_path = get_weights_file_path(self.config, f"{epoch:02d}")
#         torch.save(checkpoint, checkpoint_path)
#         self.log_callback(f"Saved checkpoint: {checkpoint_path}")
#
#         # Save best model
#         if is_best:
#             best_path = Path(model_folder) / "best_model.pt"
#             torch.save(checkpoint, best_path)
#             self.log_callback(f"Saved best model: {best_path}")
#
#         # Save history
#         history_path = Path(model_folder) / "training_history.json"
#         self.history.save(str(history_path))
#
#
# # ============================================================================
# # Recommended Configuration for Small Datasets
# # ============================================================================
#
# SMALL_DATASET_CONFIG = {
#     # Model (smaller for small data to prevent overfitting)
#     'd_model': 128,  # Reduced from 256
#     'n_heads': 4,  # Reduced from 8
#     'n_layers': 2,  # Reduced from 4-6
#     'd_ff': 512,  # Reduced from 1024
#     'dropout': 0.3,  # Increased from 0.1 (more regularization)
#
#     # Training
#     'batch_size': 8,
#     'num_epochs': 50,  # More epochs for small data
#     'lr': 3e-4,  # Higher learning rate
#     'lr_strategy': 'constant',  # Use constant LR for small datasets
#
#     # Tokenizer
#     'min_frequency': 1,  # Keep ALL words (critical!)
#     'tokenizer_type': 'wordlevel',
#
#     # Sequence
#     'seq_len': 64,  # Reduced for short sentences
# }
#
# if __name__ == "__main__":
#     # Test the fixed trainer
#     import pandas as pd
#
#     print("=" * 70)
#     print("TESTING FIXED TRAINER")
#     print("=" * 70)
#
#     # Load your actual data
#     try:
#         data = pd.read_csv('/mnt/project/english_hindi_5000.csv')
#         print(f"Loaded {len(data)} samples from english_hindi_5000.csv")
#     except:
#         # Create sample data if file not found
#         data = pd.DataFrame({
#             'source': ["Hello", "How are you?", "Thank you"] * 30,
#             'target': ["नमस्ते", "आप कैसे हैं?", "धन्यवाद"] * 30
#         })
#         print(f"Using sample data: {len(data)} samples")
#
#     # Use the recommended config for small datasets
#     config = SMALL_DATASET_CONFIG.copy()
#     config['num_epochs'] = 5  # Just for testing
#     config['model_folder'] = 'test_weights_fixed'
#
#     print("\nConfiguration:")
#     for k, v in config.items():
#         print(f"  {k}: {v}")
#
#
#     # Create trainer
#     def progress_callback(progress, status, metrics):
#         pass  # Suppress progress for test
#
#
#     trainer = StreamlitTrainer(
#         config=config,
#         data=data,
#         progress_callback=progress_callback
#     )
#
#     # Train
#     print("\nStarting training test...")
#     model, tok_src, tok_tgt, history = trainer.train()
#
#     print("\n" + "=" * 70)
#     print("TRAINING COMPLETE!")
#     print("=" * 70)
#     print(f"Epochs trained: {len(history['train_losses'])}")
#     print(f"Loss progression: {' -> '.join([f'{l:.4f}' for l in history['train_losses']])}")
#
#     if history['train_losses'][0] > history['train_losses'][-1]:
#         print("✓ Loss is DECREASING - Model is learning!")
#     else:
#         print("✗ Loss is NOT decreasing - Check configuration")


# """
# FIXED Trainer Module for Transformer Model
# ===========================================
# This version fixes critical issues in the original trainer:
#
# 1. Learning Rate Scheduler: warmup_steps adjusted for small datasets
# 2. Tokenizer: Uses min_frequency=1 to preserve all words
# 3. Added option to use simple constant LR instead of warmup scheduler
# 4. Better logging and diagnostics
#
# Author: Furkhan (Fixed version)
# """
#
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torch.optim import Adam, AdamW
# from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, CosineAnnealingLR
# from pathlib import Path
# from typing import Dict, List, Tuple, Optional, Callable, Any
# from dataclasses import dataclass, field
# import time
# import json
# import math
#
# # Try to import torchmetrics for evaluation
# try:
#     import torchmetrics
#
#     TORCHMETRICS_AVAILABLE = True
# except ImportError:
#     TORCHMETRICS_AVAILABLE = False
#
# from model import build_transformer
# from config import get_config, get_weights_file_path, ensure_directories
#
#
# # ============================================================================
# # FIXED Dataset Functions
# # ============================================================================
#
# def create_dataloaders_fixed(data, config, train_split=0.9):
#     """
#     Fixed version of create_dataloaders with better tokenizer settings.
#
#     Key fixes:
#     - min_frequency=1 to preserve all words (critical for small datasets)
#     - Option to use BPE tokenization for better subword handling
#     """
#     import pandas as pd
#     from tokenizers import Tokenizer
#     from tokenizers.models import WordLevel, BPE
#     from tokenizers.trainers import WordLevelTrainer, BpeTrainer
#     from tokenizers.pre_tokenizers import Whitespace
#     from dataset import BilingualDataset
#
#     # FIX: Use min_frequency=1 for small datasets
#     min_frequency = config.get('min_frequency', 1)  # Changed default to 1!
#     tokenizer_type = config.get('tokenizer_type', 'wordlevel')
#
#     print(f"[FIX] Building tokenizers with min_frequency={min_frequency}")
#
#     special_tokens = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
#
#     # Build source tokenizer
#     if tokenizer_type == 'wordlevel':
#         tokenizer_src = Tokenizer(WordLevel(unk_token="[UNK]"))
#         tokenizer_src.pre_tokenizer = Whitespace()
#         trainer_src = WordLevelTrainer(
#             special_tokens=special_tokens,
#             min_frequency=min_frequency
#         )
#     else:  # BPE
#         tokenizer_src = Tokenizer(BPE(unk_token="[UNK]"))
#         tokenizer_src.pre_tokenizer = Whitespace()
#         trainer_src = BpeTrainer(
#             special_tokens=special_tokens,
#             vocab_size=config.get('vocab_size', 5000),
#             min_frequency=min_frequency
#         )
#
#     # Build target tokenizer
#     if tokenizer_type == 'wordlevel':
#         tokenizer_tgt = Tokenizer(WordLevel(unk_token="[UNK]"))
#         tokenizer_tgt.pre_tokenizer = Whitespace()
#         trainer_tgt = WordLevelTrainer(
#             special_tokens=special_tokens,
#             min_frequency=min_frequency
#         )
#     else:  # BPE
#         tokenizer_tgt = Tokenizer(BPE(unk_token="[UNK]"))
#         tokenizer_tgt.pre_tokenizer = Whitespace()
#         trainer_tgt = BpeTrainer(
#             special_tokens=special_tokens,
#             vocab_size=config.get('vocab_size', 5000),
#             min_frequency=min_frequency
#         )
#
#     # Train tokenizers
#     source_texts = data['source'].astype(str).tolist()
#     target_texts = data['target'].astype(str).tolist()
#
#     tokenizer_src.train_from_iterator(source_texts, trainer=trainer_src)
#     tokenizer_tgt.train_from_iterator(target_texts, trainer=trainer_tgt)
#
#     print(f"[FIX] Source vocab size: {tokenizer_src.get_vocab_size()}")
#     print(f"[FIX] Target vocab size: {tokenizer_tgt.get_vocab_size()}")
#
#     # Split data
#     train_size = int(train_split * len(data))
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
#     # Create dataloaders
#     batch_size = config.get('batch_size', 8)
#
#     train_dataloader = DataLoader(
#         train_dataset,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=0,
#         pin_memory=True if torch.cuda.is_available() else False
#     )
#
#     val_dataloader = DataLoader(
#         val_dataset,
#         batch_size=1,
#         shuffle=False,
#         num_workers=0
#     )
#
#     return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt
#
#
# @dataclass
# class TrainingMetrics:
#     """Container for training metrics."""
#     epoch: int = 0
#     step: int = 0
#     loss: float = 0.0
#     learning_rate: float = 0.0
#     cer: float = 0.0
#     wer: float = 0.0
#     bleu: float = 0.0
#     samples_per_second: float = 0.0
#
#     def to_dict(self) -> Dict:
#         return {
#             'epoch': self.epoch,
#             'step': self.step,
#             'loss': self.loss,
#             'learning_rate': self.learning_rate,
#             'cer': self.cer,
#             'wer': self.wer,
#             'bleu': self.bleu,
#             'samples_per_second': self.samples_per_second
#         }
#
#
# @dataclass
# class TrainingHistory:
#     """Container for complete training history."""
#     train_losses: List[float] = field(default_factory=list)
#     val_losses: List[float] = field(default_factory=list)
#     cer_scores: List[float] = field(default_factory=list)
#     wer_scores: List[float] = field(default_factory=list)
#     bleu_scores: List[float] = field(default_factory=list)
#     learning_rates: List[float] = field(default_factory=list)
#
#     def to_dict(self) -> Dict:
#         return {
#             'train_losses': self.train_losses,
#             'val_losses': self.val_losses,
#             'cer_scores': self.cer_scores,
#             'wer_scores': self.wer_scores,
#             'bleu_scores': self.bleu_scores,
#             'learning_rates': self.learning_rates
#         }
#
#     def save(self, path: str):
#         with open(path, 'w') as f:
#             json.dump(self.to_dict(), f, indent=2)
#
#     @classmethod
#     def load(cls, path: str) -> 'TrainingHistory':
#         with open(path, 'r') as f:
#             data = json.load(f)
#         history = cls()
#         for key, value in data.items():
#             setattr(history, key, value)
#         return history
#
#
# class StreamlitTrainerFixed:
#     """
#     FIXED Trainer class with proper learning rate scheduling for small datasets.
#
#     Key fixes:
#     1. Warmup steps automatically scaled to dataset size
#     2. Option for constant learning rate (better for small datasets)
#     3. Proper tokenizer settings
#     4. Better gradient clipping
#     """
#
#     def __init__(self,
#                  config: Dict,
#                  data,  # DataFrame with source/target
#                  progress_callback: Optional[Callable] = None,
#                  log_callback: Optional[Callable] = None,
#                  stop_flag: Optional[Callable] = None):
#         """
#         Initialize the trainer.
#         """
#         self.config = config
#         self.data = data
#         self.progress_callback = progress_callback or (lambda p, s, m: None)
#         self.log_callback = log_callback or print
#         self.stop_flag = stop_flag or (lambda: False)
#
#         # Set device
#         self.device = self._get_device()
#         self.log_callback(f"Using device: {self.device}")
#
#         # Initialize components
#         self.model = None
#         self.optimizer = None
#         self.scheduler = None
#         self.loss_fn = None
#         self.train_dataloader = None
#         self.val_dataloader = None
#         self.tokenizer_src = None
#         self.tokenizer_tgt = None
#
#         # Training state
#         self.current_epoch = 0
#         self.global_step = 0
#         self.best_val_loss = float('inf')
#         self.history = TrainingHistory()
#
#     def _get_device(self) -> torch.device:
#         """Get the best available device."""
#         if torch.cuda.is_available():
#             device = torch.device("cuda")
#             self.log_callback(f"GPU: {torch.cuda.get_device_name(0)}")
#             self.log_callback(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
#         elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
#             device = torch.device("mps")
#             self.log_callback("Using Apple MPS")
#         else:
#             device = torch.device("cpu")
#             self.log_callback("Using CPU")
#         return device
#
#     def setup(self):
#         """Setup model, dataloaders, optimizer, etc. WITH FIXES."""
#         self.log_callback("=" * 60)
#         self.log_callback("FIXED TRAINER - Setting up training...")
#         self.log_callback("=" * 60)
#
#         # FIX: Use the fixed dataloader creation
#         self.log_callback("[FIX] Building tokenizers with min_frequency=1")
#         (self.train_dataloader,
#          self.val_dataloader,
#          self.tokenizer_src,
#          self.tokenizer_tgt) = create_dataloaders_fixed(self.data, self.config)
#
#         # Get vocab sizes
#         src_vocab_size = self.tokenizer_src.get_vocab_size()
#         tgt_vocab_size = self.tokenizer_tgt.get_vocab_size()
#         self.log_callback(f"Source vocab: {src_vocab_size}, Target vocab: {tgt_vocab_size}")
#
#         # Build model
#         self.log_callback("Building model...")
#         self.model = build_transformer(
#             src_vocab_size=src_vocab_size,
#             tgt_vocab_size=tgt_vocab_size,
#             src_seq_len=self.config.get('seq_len', 128),
#             tgt_seq_len=self.config.get('seq_len', 128),
#             d_model=self.config.get('d_model', 256),
#             N=self.config.get('n_layers', 4),
#             h=self.config.get('n_heads', 8),
#             dropout=self.config.get('dropout', 0.1),
#             d_ff=self.config.get('d_ff', 1024)
#         ).to(self.device)
#
#         # Count parameters
#         total_params = sum(p.numel() for p in self.model.parameters())
#         trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
#         self.log_callback(f"Total parameters: {total_params:,}")
#         self.log_callback(f"Trainable parameters: {trainable_params:,}")
#
#         # Calculate total steps for scheduler
#         num_epochs = self.config.get('num_epochs', 10)
#         steps_per_epoch = len(self.train_dataloader)
#         total_steps = num_epochs * steps_per_epoch
#         self.log_callback(f"Total training steps: {total_steps}")
#
#         # FIX: Choose appropriate learning rate strategy
#         lr_strategy = self.config.get('lr_strategy', 'constant')  # constant, warmup, onecycle
#         base_lr = self.config.get('lr', 1e-4)
#
#         # Setup optimizer - AdamW often works better
#         self.optimizer = AdamW(
#             self.model.parameters(),
#             lr=base_lr,
#             betas=(0.9, 0.98),
#             eps=1e-9,
#             weight_decay=0.01
#         )
#
#         if lr_strategy == 'constant':
#             # FIX: Use constant learning rate for small datasets
#             self.log_callback(f"[FIX] Using CONSTANT learning rate: {base_lr}")
#             self.scheduler = None  # No scheduler
#
#         elif lr_strategy == 'warmup':
#             # FIX: Scale warmup steps appropriately
#             # Original had 4000, but with 620 total steps that's way too much
#             # Rule of thumb: warmup should be ~5-10% of total steps
#             warmup_steps = self.config.get('warmup_steps', max(10, total_steps // 10))
#             d_model = self.config.get('d_model', 256)
#
#             self.log_callback(f"[FIX] Using warmup scheduler with {warmup_steps} warmup steps (was 4000!)")
#
#             def lr_lambda(step):
#                 if step == 0:
#                     step = 1
#                 return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)
#
#             self.scheduler = LambdaLR(self.optimizer, lr_lambda)
#
#         elif lr_strategy == 'onecycle':
#             # OneCycleLR often works well for small datasets
#             self.log_callback(f"[FIX] Using OneCycleLR with max_lr={base_lr * 10}")
#             self.scheduler = OneCycleLR(
#                 self.optimizer,
#                 max_lr=base_lr * 10,
#                 total_steps=total_steps,
#                 pct_start=0.1,
#                 anneal_strategy='cos'
#             )
#
#         # Setup loss function
#         pad_token_id = self.tokenizer_tgt.token_to_id('[PAD]')
#         self.loss_fn = nn.CrossEntropyLoss(
#             ignore_index=pad_token_id,
#             label_smoothing=0.1
#         ).to(self.device)
#
#         # Ensure directories exist
#         ensure_directories(self.config)
#
#         self.log_callback("=" * 60)
#         self.log_callback("Setup complete!")
#         self.log_callback("=" * 60)
#
#     def train(self) -> Tuple[nn.Module, Any, Any, Dict]:
#         """
#         Main training loop with fixes.
#         """
#         # Setup if not already done
#         if self.model is None:
#             self.setup()
#
#         num_epochs = self.config.get('num_epochs', 10)
#         total_steps = num_epochs * len(self.train_dataloader)
#
#         self.log_callback(f"Starting training for {num_epochs} epochs...")
#         self.log_callback(f"Total steps: {total_steps}")
#
#         try:
#             for epoch in range(num_epochs):
#                 if self.stop_flag():
#                     self.log_callback("Training stopped by user")
#                     break
#
#                 self.current_epoch = epoch
#                 epoch_loss = self._train_epoch(epoch, num_epochs, total_steps)
#
#                 # Validation
#                 val_metrics = self._validate(epoch)
#
#                 # Update history
#                 self.history.train_losses.append(epoch_loss)
#                 self.history.cer_scores.append(val_metrics.get('cer', 0))
#                 self.history.wer_scores.append(val_metrics.get('wer', 0))
#                 self.history.bleu_scores.append(val_metrics.get('bleu', 0))
#                 self.history.learning_rates.append(self.optimizer.param_groups[0]['lr'])
#
#                 # Save checkpoint
#                 self._save_checkpoint(epoch, epoch_loss)
#
#                 # Check for best model
#                 if epoch_loss < self.best_val_loss:
#                     self.best_val_loss = epoch_loss
#                     self._save_checkpoint(epoch, epoch_loss, is_best=True)
#
#         except Exception as e:
#             self.log_callback(f"Training error: {str(e)}")
#             raise
#
#         self.log_callback("Training complete!")
#
#         # Return results
#         return (
#             self.model,
#             self.tokenizer_src,
#             self.tokenizer_tgt,
#             self.history.to_dict()
#         )
#
#     def _train_epoch(self, epoch: int, num_epochs: int, total_steps: int) -> float:
#         """
#         Train for one epoch with proper LR logging.
#         """
#         self.model.train()
#         total_loss = 0.0
#         num_batches = len(self.train_dataloader)
#         start_time = time.time()
#
#         for batch_idx, batch in enumerate(self.train_dataloader):
#             if self.stop_flag():
#                 break
#
#             # Move to device
#             encoder_input = batch['encoder_input'].to(self.device)
#             decoder_input = batch['decoder_input'].to(self.device)
#             encoder_mask = batch['encoder_mask'].to(self.device)
#             decoder_mask = batch['decoder_mask'].to(self.device)
#             label = batch['label'].to(self.device)
#
#             # Forward pass
#             encoder_output = self.model.encode(encoder_input, encoder_mask)
#             decoder_output = self.model.decode(
#                 encoder_output, encoder_mask, decoder_input, decoder_mask
#             )
#             proj_output = self.model.project(decoder_output)
#
#             # Compute loss
#             loss = self.loss_fn(
#                 proj_output.view(-1, self.tokenizer_tgt.get_vocab_size()),
#                 label.view(-1)
#             )
#
#             # Backward pass
#             self.optimizer.zero_grad(set_to_none=True)
#             loss.backward()
#
#             # Gradient clipping (important for stability)
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#
#             # Optimizer step
#             self.optimizer.step()
#
#             # Scheduler step (if using one)
#             if self.scheduler is not None:
#                 self.scheduler.step()
#
#             # Update metrics
#             total_loss += loss.item()
#             self.global_step += 1
#
#             # Get current learning rate
#             current_lr = self.optimizer.param_groups[0]['lr']
#
#             # Calculate progress
#             epoch_progress = (batch_idx + 1) / num_batches
#             overall_progress = (epoch * num_batches + batch_idx + 1) / total_steps
#
#             # Calculate speed
#             elapsed = time.time() - start_time
#             samples_per_sec = ((batch_idx + 1) * self.config.get('batch_size', 8)) / elapsed
#
#             # Update UI
#             metrics = {
#                 'loss': loss.item(),
#                 'epoch': f"{epoch + 1}/{num_epochs}",
#                 'step': self.global_step,
#                 'lr': current_lr,
#                 'samples_per_second': samples_per_sec
#             }
#
#             status = f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{num_batches} | Loss: {loss.item():.4f} | LR: {current_lr:.2e}"
#             self.progress_callback(overall_progress, status, metrics)
#
#             # Log periodically
#             if batch_idx % 10 == 0:
#                 self.log_callback(status)
#
#         avg_loss = total_loss / num_batches
#         self.log_callback(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
#
#         return avg_loss
#
#     def _validate(self, epoch: int, num_examples: int = 5) -> Dict:
#         """
#         Run validation and compute metrics.
#         """
#         from dataset import causal_mask
#
#         self.model.eval()
#
#         predictions = []
#         references = []
#
#         self.log_callback(f"\n--- Validation (Epoch {epoch + 1}) ---")
#
#         with torch.no_grad():
#             for idx, batch in enumerate(self.val_dataloader):
#                 if idx >= num_examples:
#                     break
#
#                 encoder_input = batch['encoder_input'].to(self.device)
#                 encoder_mask = batch['encoder_mask'].to(self.device)
#
#                 # Greedy decode
#                 model_out = self._greedy_decode(
#                     encoder_input,
#                     encoder_mask,
#                     max_len=self.config.get('seq_len', 128)
#                 )
#
#                 # Decode tokens to text
#                 source_text = batch['src_text'][0]
#                 target_text = batch['tgt_text'][0]
#                 predicted_text = self.tokenizer_tgt.decode(model_out.cpu().numpy())
#
#                 predictions.append(predicted_text)
#                 references.append(target_text)
#
#                 # Log example
#                 self.log_callback(f"Source: {source_text[:80]}...")
#                 self.log_callback(f"Target: {target_text[:80]}...")
#                 self.log_callback(f"Predicted: {predicted_text[:80]}...")
#                 self.log_callback("-" * 50)
#
#         # Compute metrics
#         metrics = {}
#
#         if TORCHMETRICS_AVAILABLE and predictions and references:
#             try:
#                 # Character Error Rate
#                 cer_metric = torchmetrics.text.CharErrorRate()
#                 metrics['cer'] = float(cer_metric(predictions, references))
#
#                 # Word Error Rate
#                 wer_metric = torchmetrics.text.WordErrorRate()
#                 metrics['wer'] = float(wer_metric(predictions, references))
#
#                 # BLEU Score
#                 bleu_metric = torchmetrics.text.BLEUScore()
#                 metrics['bleu'] = float(bleu_metric(predictions, references))
#
#                 self.log_callback(
#                     f"CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | BLEU: {metrics['bleu']:.4f}")
#
#             except Exception as e:
#                 self.log_callback(f"Error computing metrics: {e}")
#
#         # Update progress with validation metrics
#         self.progress_callback(
#             (self.current_epoch + 1) / self.config.get('num_epochs', 10),
#             f"Validation complete - Epoch {epoch + 1}",
#             metrics
#         )
#
#         return metrics
#
#     def _greedy_decode(self,
#                        source: torch.Tensor,
#                        source_mask: torch.Tensor,
#                        max_len: int) -> torch.Tensor:
#         """
#         Greedy decoding for inference.
#         """
#         from dataset import causal_mask
#
#         sos_idx = self.tokenizer_tgt.token_to_id('[SOS]')
#         eos_idx = self.tokenizer_tgt.token_to_id('[EOS]')
#
#         # Encode source
#         encoder_output = self.model.encode(source, source_mask)
#
#         # Initialize decoder input with SOS
#         decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(self.device)
#
#         while decoder_input.size(1) < max_len:
#             # Build decoder mask
#             decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(self.device)
#
#             # Decode
#             out = self.model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
#
#             # Project to vocabulary
#             prob = self.model.project(out[:, -1])
#             _, next_word = torch.max(prob, dim=1)
#
#             # Append prediction
#             decoder_input = torch.cat([
#                 decoder_input,
#                 torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(self.device)
#             ], dim=1)
#
#             # Stop if EOS
#             if next_word.item() == eos_idx:
#                 break
#
#         return decoder_input.squeeze(0)
#
#     def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
#         """
#         Save model checkpoint.
#         """
#         model_folder = self.config.get('model_folder', 'weights')
#         Path(model_folder).mkdir(parents=True, exist_ok=True)
#
#         checkpoint = {
#             'epoch': epoch,
#             'model_state_dict': self.model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'loss': loss,
#             'global_step': self.global_step,
#             'config': self.config
#         }
#
#         if self.scheduler is not None:
#             checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
#
#         # Save regular checkpoint
#         checkpoint_path = get_weights_file_path(self.config, f"{epoch:02d}")
#         torch.save(checkpoint, checkpoint_path)
#         self.log_callback(f"Saved checkpoint: {checkpoint_path}")
#
#         # Save best model
#         if is_best:
#             best_path = Path(model_folder) / "best_model.pt"
#             torch.save(checkpoint, best_path)
#             self.log_callback(f"Saved best model: {best_path}")
#
#         # Save history
#         history_path = Path(model_folder) / "training_history.json"
#         self.history.save(str(history_path))
#
# # ============================================================================
# # Recommended Configuration for Small Datasets
# # ============================================================================
#
# SMALL_DATASET_CONFIG = {
#     # Model (smaller for small data to prevent overfitting)
#     'd_model': 128,  # Reduced from 256
#     'n_heads': 4,  # Reduced from 8
#     'n_layers': 2,  # Reduced from 4-6
#     'd_ff': 512,  # Reduced from 1024
#     'dropout': 0.3,  # Increased from 0.1 (more regularization)
#
#     # Training
#     'batch_size': 8,
#     'num_epochs': 50,  # More epochs for small data
#     'lr': 3e-4,  # Higher learning rate
#     'lr_strategy': 'constant',  # Use constant LR for small datasets
#
#     # Tokenizer
#     'min_frequency': 1,  # Keep ALL words (critical!)
#     'tokenizer_type': 'wordlevel',
#
#     # Sequence
#     'seq_len': 64,  # Reduced for short sentences
# }
#
# if __name__ == "__main__":
#     # Test the fixed trainer
#     import pandas as pd
#
#     print("=" * 70)
#     print("TESTING FIXED TRAINER")
#     print("=" * 70)
#
#     # Load your actual data
#     try:
#         data = pd.read_csv('/mnt/project/english_hindi_5000.csv')
#         print(f"Loaded {len(data)} samples from english_hindi_5000.csv")
#     except:
#         # Create sample data if file not found
#         data = pd.DataFrame({
#             'source': ["Hello", "How are you?", "Thank you"] * 30,
#             'target': ["नमस्ते", "आप कैसे हैं?", "धन्यवाद"] * 30
#         })
#         print(f"Using sample data: {len(data)} samples")
#
#     # Use the recommended config for small datasets
#     config = SMALL_DATASET_CONFIG.copy()
#     config['num_epochs'] = 5  # Just for testing
#     config['model_folder'] = 'test_weights_fixed'
#
#     print("\nConfiguration:")
#     for k, v in config.items():
#         print(f"  {k}: {v}")
#
#
#     # Create trainer
#     def progress_callback(progress, status, metrics):
#         pass  # Suppress progress for test
#
#
#     trainer = StreamlitTrainerFixed(
#         config=config,
#         data=data,
#         progress_callback=progress_callback
#     )
#
#     # Train
#     print("\nStarting training test...")
#     model, tok_src, tok_tgt, history = trainer.train()
#
#     print("\n" + "=" * 70)
#     print("TRAINING COMPLETE!")
#     print("=" * 70)
#     print(f"Epochs trained: {len(history['train_losses'])}")
#     print(f"Loss progression: {' -> '.join([f'{l:.4f}' for l in history['train_losses']])}")
#
#     if history['train_losses'][0] > history['train_losses'][-1]:
#         print("✓ Loss is DECREASING - Model is learning!")
#     else:
#         print("✗ Loss is NOT decreasing - Check configuration")


# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================
# =====================================================================================================================

# """
# Trainer Module for Transformer Model
# =====================================
# Training loop with Streamlit-compatible progress callbacks,
# real-time metrics tracking, and model checkpointing.
#
# Author: Furkhan
# """
#
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torch.optim import Adam
# from torch.optim.lr_scheduler import LambdaLR
# from pathlib import Path
# from typing import Dict, List, Tuple, Optional, Callable, Any
# from dataclasses import dataclass, field
# import time
# import json
#
# # Try to import torchmetrics for evaluation
# try:
#     import torchmetrics
#     TORCHMETRICS_AVAILABLE = True
# except ImportError:
#     TORCHMETRICS_AVAILABLE = False
#
# from model import build_transformer
# from dataset import BilingualDataset, causal_mask, create_dataloaders
# from config import get_config, get_weights_file_path, ensure_directories
#
#
# @dataclass
# class TrainingMetrics:
#     """Container for training metrics."""
#     epoch: int = 0
#     step: int = 0
#     loss: float = 0.0
#     learning_rate: float = 0.0
#     cer: float = 0.0
#     wer: float = 0.0
#     bleu: float = 0.0
#     samples_per_second: float = 0.0
#
#     def to_dict(self) -> Dict:
#         return {
#             'epoch': self.epoch,
#             'step': self.step,
#             'loss': self.loss,
#             'learning_rate': self.learning_rate,
#             'cer': self.cer,
#             'wer': self.wer,
#             'bleu': self.bleu,
#             'samples_per_second': self.samples_per_second
#         }
#
#
# @dataclass
# class TrainingHistory:
#     """Container for complete training history."""
#     train_losses: List[float] = field(default_factory=list)
#     val_losses: List[float] = field(default_factory=list)
#     cer_scores: List[float] = field(default_factory=list)
#     wer_scores: List[float] = field(default_factory=list)
#     bleu_scores: List[float] = field(default_factory=list)
#     learning_rates: List[float] = field(default_factory=list)
#
#     def to_dict(self) -> Dict:
#         return {
#             'train_losses': self.train_losses,
#             'val_losses': self.val_losses,
#             'cer_scores': self.cer_scores,
#             'wer_scores': self.wer_scores,
#             'bleu_scores': self.bleu_scores,
#             'learning_rates': self.learning_rates
#         }
#
#     def save(self, path: str):
#         with open(path, 'w') as f:
#             json.dump(self.to_dict(), f, indent=2)
#
#     @classmethod
#     def load(cls, path: str) -> 'TrainingHistory':
#         with open(path, 'r') as f:
#             data = json.load(f)
#         history = cls()
#         for key, value in data.items():
#             setattr(history, key, value)
#         return history
#
#
# class StreamlitTrainer:
#     """
#     Trainer class with Streamlit-compatible progress callbacks.
#
#     Handles:
#     - Model initialization
#     - Training loop with real-time updates
#     - Validation with metrics
#     - Checkpointing
#     - Early stopping
#     """
#
#     def __init__(self,
#                  config: Dict,
#                  data,  # DataFrame with source/target
#                  progress_callback: Optional[Callable] = None,
#                  log_callback: Optional[Callable] = None,
#                  stop_flag: Optional[Callable] = None):
#         """
#         Initialize the trainer.
#
#         Args:
#             config: Configuration dictionary
#             data: DataFrame with 'source' and 'target' columns
#             progress_callback: Function(progress, status, metrics) for UI updates
#             log_callback: Function(message) for logging
#             stop_flag: Function() -> bool to check if training should stop
#         """
#         self.config = config
#         self.data = data
#         self.progress_callback = progress_callback or (lambda p, s, m: None)
#         self.log_callback = log_callback or print
#         self.stop_flag = stop_flag or (lambda: False)
#
#         # Set device
#         self.device = self._get_device()
#         self.log_callback(f"Using device: {self.device}")
#
#         # Initialize components
#         self.model = None
#         self.optimizer = None
#         self.scheduler = None
#         self.loss_fn = None
#         self.train_dataloader = None
#         self.val_dataloader = None
#         self.tokenizer_src = None
#         self.tokenizer_tgt = None
#
#         # Training state
#         self.current_epoch = 0
#         self.global_step = 0
#         self.best_val_loss = float('inf')
#         self.history = TrainingHistory()
#
#     def _get_device(self) -> torch.device:
#         """Get the best available device."""
#         if torch.cuda.is_available():
#             device = torch.device("cuda")
#             self.log_callback(f"GPU: {torch.cuda.get_device_name(0)}")
#             self.log_callback(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
#         elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
#             device = torch.device("mps")
#             self.log_callback("Using Apple MPS")
#         else:
#             device = torch.device("cpu")
#             self.log_callback("Using CPU")
#         return device
#
#     def setup(self):
#         """Setup model, dataloaders, optimizer, etc."""
#         self.log_callback("Setting up training...")
#
#         # Create dataloaders and tokenizers
#         self.log_callback("Building tokenizers and dataloaders...")
#         (self.train_dataloader,
#          self.val_dataloader,
#          self.tokenizer_src,
#          self.tokenizer_tgt) = create_dataloaders(self.data, self.config)
#
#         # Get vocab sizes
#         src_vocab_size = self.tokenizer_src.get_vocab_size()
#         tgt_vocab_size = self.tokenizer_tgt.get_vocab_size()
#         self.log_callback(f"Source vocab: {src_vocab_size}, Target vocab: {tgt_vocab_size}")
#
#         # Build model
#         self.log_callback("Building model...")
#         self.model = build_transformer(
#             src_vocab_size=src_vocab_size,
#             tgt_vocab_size=tgt_vocab_size,
#             src_seq_len=self.config.get('seq_len', 128),
#             tgt_seq_len=self.config.get('seq_len', 128),
#             d_model=self.config.get('d_model', 256),
#             N=self.config.get('n_layers', 4),
#             h=self.config.get('n_heads', 8),
#             dropout=self.config.get('dropout', 0.1),
#             d_ff=self.config.get('d_ff', 1024)
#         ).to(self.device)
#
#         # Count parameters
#         total_params = sum(p.numel() for p in self.model.parameters())
#         trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
#         self.log_callback(f"Total parameters: {total_params:,}")
#         self.log_callback(f"Trainable parameters: {trainable_params:,}")
#
#         # Setup optimizer
#         self.optimizer = Adam(
#             self.model.parameters(),
#             lr=self.config.get('lr', 1e-4),
#             betas=(0.9, 0.98),
#             eps=1e-9
#         )
#
#         # Setup learning rate scheduler (warmup + decay)
#         warmup_steps = self.config.get('warmup_steps', 4000)
#         d_model = self.config.get('d_model', 256)
#
#         def lr_lambda(step):
#             if step == 0:
#                 step = 1
#             return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)
#
#         self.scheduler = LambdaLR(self.optimizer, lr_lambda)
#
#         # Setup loss function
#         pad_token_id = self.tokenizer_tgt.token_to_id('[PAD]')
#         self.loss_fn = nn.CrossEntropyLoss(
#             ignore_index=pad_token_id,
#             label_smoothing=0.1
#         ).to(self.device)
#
#         # Ensure directories exist
#         ensure_directories(self.config)
#
#         self.log_callback("Setup complete!")
#
#     def train(self) -> Tuple[nn.Module, Any, Any, List[Dict]]:
#         """
#         Main training loop.
#
#         Returns:
#             Tuple of (model, tokenizer_src, tokenizer_tgt, history)
#         """
#         # Setup if not already done
#         if self.model is None:
#             self.setup()
#
#         num_epochs = self.config.get('num_epochs', 10)
#         total_steps = num_epochs * len(self.train_dataloader)
#
#         self.log_callback(f"Starting training for {num_epochs} epochs...")
#         self.log_callback(f"Total steps: {total_steps}")
#
#         try:
#             for epoch in range(num_epochs):
#                 if self.stop_flag():
#                     self.log_callback("Training stopped by user")
#                     break
#
#                 self.current_epoch = epoch
#                 epoch_loss = self._train_epoch(epoch, num_epochs, total_steps)
#
#                 # Validation
#                 val_metrics = self._validate(epoch)
#
#                 # Update history
#                 self.history.train_losses.append(epoch_loss)
#                 self.history.cer_scores.append(val_metrics.get('cer', 0))
#                 self.history.wer_scores.append(val_metrics.get('wer', 0))
#                 self.history.bleu_scores.append(val_metrics.get('bleu', 0))
#                 self.history.learning_rates.append(self.optimizer.param_groups[0]['lr'])
#
#                 # Save checkpoint
#                 self._save_checkpoint(epoch, epoch_loss)
#
#                 # Check for best model
#                 if epoch_loss < self.best_val_loss:
#                     self.best_val_loss = epoch_loss
#                     self._save_checkpoint(epoch, epoch_loss, is_best=True)
#
#         except Exception as e:
#             self.log_callback(f"Training error: {str(e)}")
#             raise
#
#         self.log_callback("Training complete!")
#
#         # Return results
#         return (
#             self.model,
#             self.tokenizer_src,
#             self.tokenizer_tgt,
#             self.history.to_dict()
#         )
#
#     def _train_epoch(self, epoch: int, num_epochs: int, total_steps: int) -> float:
#         """
#         Train for one epoch.
#
#         Args:
#             epoch: Current epoch number
#             num_epochs: Total number of epochs
#             total_steps: Total steps across all epochs
#
#         Returns:
#             Average loss for the epoch
#         """
#         self.model.train()
#         total_loss = 0.0
#         num_batches = len(self.train_dataloader)
#         start_time = time.time()
#
#         for batch_idx, batch in enumerate(self.train_dataloader):
#             if self.stop_flag():
#                 break
#
#             # Move to device
#             encoder_input = batch['encoder_input'].to(self.device)
#             decoder_input = batch['decoder_input'].to(self.device)
#             encoder_mask = batch['encoder_mask'].to(self.device)
#             decoder_mask = batch['decoder_mask'].to(self.device)
#             label = batch['label'].to(self.device)
#
#             # Forward pass
#             encoder_output = self.model.encode(encoder_input, encoder_mask)
#             decoder_output = self.model.decode(
#                 encoder_output, encoder_mask, decoder_input, decoder_mask
#             )
#             proj_output = self.model.project(decoder_output)
#
#             # Compute loss
#             loss = self.loss_fn(
#                 proj_output.view(-1, self.tokenizer_tgt.get_vocab_size()),
#                 label.view(-1)
#             )
#
#             # Backward pass
#             loss.backward()
#
#             # Gradient clipping
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#
#             # Optimizer step
#             self.optimizer.step()
#             self.scheduler.step()
#             self.optimizer.zero_grad(set_to_none=True)
#
#             # Update metrics
#             total_loss += loss.item()
#             self.global_step += 1
#
#             # Calculate progress
#             epoch_progress = (batch_idx + 1) / num_batches
#             overall_progress = (epoch * num_batches + batch_idx + 1) / total_steps
#
#             # Calculate speed
#             elapsed = time.time() - start_time
#             samples_per_sec = ((batch_idx + 1) * self.config.get('batch_size', 8)) / elapsed
#
#             # Update UI
#             metrics = {
#                 'loss': loss.item(),
#                 'epoch': f"{epoch + 1}/{num_epochs}",
#                 'step': self.global_step,
#                 'lr': self.optimizer.param_groups[0]['lr'],
#                 'samples_per_second': samples_per_sec
#             }
#
#             status = f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{num_batches} | Loss: {loss.item():.4f}"
#             self.progress_callback(overall_progress, status, metrics)
#
#             # Log periodically
#             if batch_idx % 50 == 0:
#                 self.log_callback(status)
#
#         avg_loss = total_loss / num_batches
#         self.log_callback(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
#
#         return avg_loss
#
#     def _validate(self, epoch: int, num_examples: int = 5) -> Dict:
#         """
#         Run validation and compute metrics.
#
#         Args:
#             epoch: Current epoch
#             num_examples: Number of examples to show
#
#         Returns:
#             Dictionary of metrics
#         """
#         self.model.eval()
#
#         predictions = []
#         references = []
#
#         self.log_callback(f"\n--- Validation (Epoch {epoch + 1}) ---")
#
#         with torch.no_grad():
#             for idx, batch in enumerate(self.val_dataloader):
#                 if idx >= num_examples:
#                     break
#
#                 encoder_input = batch['encoder_input'].to(self.device)
#                 encoder_mask = batch['encoder_mask'].to(self.device)
#
#                 # Greedy decode
#                 model_out = self._greedy_decode(
#                     encoder_input,
#                     encoder_mask,
#                     max_len=self.config.get('seq_len', 128)
#                 )
#
#                 # Decode tokens to text
#                 source_text = batch['src_text'][0]
#                 target_text = batch['tgt_text'][0]
#                 predicted_text = self.tokenizer_tgt.decode(model_out.cpu().numpy())
#
#                 predictions.append(predicted_text)
#                 references.append(target_text)
#
#                 # Log example
#                 self.log_callback(f"Source: {source_text[:100]}...")
#                 self.log_callback(f"Target: {target_text[:100]}...")
#                 self.log_callback(f"Predicted: {predicted_text[:100]}...")
#                 self.log_callback("-" * 50)
#
#         # Compute metrics
#         metrics = {}
#
#         if TORCHMETRICS_AVAILABLE and predictions and references:
#             try:
#                 # Character Error Rate
#                 cer_metric = torchmetrics.text.CharErrorRate()
#                 metrics['cer'] = float(cer_metric(predictions, references))
#
#                 # Word Error Rate
#                 wer_metric = torchmetrics.text.WordErrorRate()
#                 metrics['wer'] = float(wer_metric(predictions, references))
#
#                 # BLEU Score
#                 bleu_metric = torchmetrics.text.BLEUScore()
#                 metrics['bleu'] = float(bleu_metric(predictions, references))
#
#                 self.log_callback(f"CER: {metrics['cer']:.4f} | WER: {metrics['wer']:.4f} | BLEU: {metrics['bleu']:.4f}")
#
#             except Exception as e:
#                 self.log_callback(f"Error computing metrics: {e}")
#
#         # Update progress with validation metrics
#         self.progress_callback(
#             (self.current_epoch + 1) / self.config.get('num_epochs', 10),
#             f"Validation complete - Epoch {epoch + 1}",
#             metrics
#         )
#
#         return metrics
#
#     def _greedy_decode(self,
#                        source: torch.Tensor,
#                        source_mask: torch.Tensor,
#                        max_len: int) -> torch.Tensor:
#         """
#         Greedy decoding for inference.
#
#         Args:
#             source: Source sequence tensor
#             source_mask: Source attention mask
#             max_len: Maximum output length
#
#         Returns:
#             Decoded token IDs
#         """
#         sos_idx = self.tokenizer_tgt.token_to_id('[SOS]')
#         eos_idx = self.tokenizer_tgt.token_to_id('[EOS]')
#
#         # Encode source
#         encoder_output = self.model.encode(source, source_mask)
#
#         # Initialize decoder input with SOS
#         decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(self.device)
#
#         while decoder_input.size(1) < max_len:
#             # Build decoder mask
#             decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(self.device)
#
#             # Decode
#             out = self.model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
#
#             # Project to vocabulary
#             prob = self.model.project(out[:, -1])
#             _, next_word = torch.max(prob, dim=1)
#
#             # Append prediction
#             decoder_input = torch.cat([
#                 decoder_input,
#                 torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(self.device)
#             ], dim=1)
#
#             # Stop if EOS
#             if next_word.item() == eos_idx:
#                 break
#
#         return decoder_input.squeeze(0)
#
#     def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
#         """
#         Save model checkpoint.
#
#         Args:
#             epoch: Current epoch
#             loss: Current loss
#             is_best: Whether this is the best model so far
#         """
#         model_folder = self.config.get('model_folder', 'weights')
#         Path(model_folder).mkdir(parents=True, exist_ok=True)
#
#         checkpoint = {
#             'epoch': epoch,
#             'model_state_dict': self.model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'scheduler_state_dict': self.scheduler.state_dict(),
#             'loss': loss,
#             'global_step': self.global_step,
#             'config': self.config
#         }
#
#         # Save regular checkpoint
#         checkpoint_path = get_weights_file_path(self.config, f"{epoch:02d}")
#         torch.save(checkpoint, checkpoint_path)
#         self.log_callback(f"Saved checkpoint: {checkpoint_path}")
#
#         # Save best model
#         if is_best:
#             best_path = Path(model_folder) / "best_model.pt"
#             torch.save(checkpoint, best_path)
#             self.log_callback(f"Saved best model: {best_path}")
#
#         # Save history
#         history_path = Path(model_folder) / "training_history.json"
#         self.history.save(str(history_path))
#
#     def load_checkpoint(self, checkpoint_path: str):
#         """
#         Load a checkpoint to resume training.
#
#         Args:
#             checkpoint_path: Path to checkpoint file
#         """
#         if not Path(checkpoint_path).exists():
#             self.log_callback(f"Checkpoint not found: {checkpoint_path}")
#             return
#
#         self.log_callback(f"Loading checkpoint: {checkpoint_path}")
#
#         checkpoint = torch.load(checkpoint_path, map_location=self.device)
#
#         if self.model is None:
#             self.setup()
#
#         self.model.load_state_dict(checkpoint['model_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#
#         if 'scheduler_state_dict' in checkpoint:
#             self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
#
#         self.current_epoch = checkpoint.get('epoch', 0) + 1
#         self.global_step = checkpoint.get('global_step', 0)
#
#         self.log_callback(f"Resumed from epoch {self.current_epoch}")
#
#
# def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
#     """
#     Standalone greedy decode function for inference.
#
#     Args:
#         model: Transformer model
#         source: Source sequence tensor
#         source_mask: Source attention mask
#         tokenizer_src: Source tokenizer
#         tokenizer_tgt: Target tokenizer
#         max_len: Maximum output length
#         device: torch device
#
#     Returns:
#         Decoded token IDs
#     """
#     sos_idx = tokenizer_tgt.token_to_id('[SOS]')
#     eos_idx = tokenizer_tgt.token_to_id('[EOS]')
#
#     # Encode source
#     encoder_output = model.encode(source, source_mask)
#
#     # Initialize decoder input
#     decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)
#
#     while decoder_input.size(1) < max_len:
#         decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
#         out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
#         prob = model.project(out[:, -1])
#         _, next_word = torch.max(prob, dim=1)
#
#         decoder_input = torch.cat([
#             decoder_input,
#             torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)
#         ], dim=1)
#
#         if next_word.item() == eos_idx:
#             break
#
#     return decoder_input.squeeze(0)
#
#
# def get_model(config: Dict, vocab_src_len: int, vocab_tgt_len: int) -> nn.Module:
#     """
#     Build and return a transformer model.
#
#     Args:
#         config: Configuration dictionary
#         vocab_src_len: Source vocabulary size
#         vocab_tgt_len: Target vocabulary size
#
#     Returns:
#         Transformer model
#     """
#     model = build_transformer(
#         src_vocab_size=vocab_src_len,
#         tgt_vocab_size=vocab_tgt_len,
#         src_seq_len=config.get('seq_len', 128),
#         tgt_seq_len=config.get('seq_len', 128),
#         d_model=config.get('d_model', 256),
#         N=config.get('n_layers', 4),
#         h=config.get('n_heads', 8),
#         dropout=config.get('dropout', 0.1),
#         d_ff=config.get('d_ff', 1024)
#     )
#     return model
#
#
# if __name__ == "__main__":
#     # Test the trainer with sample data
#     import pandas as pd
#
#     # Create sample data
#     sample_data = pd.DataFrame({
#         'source': [
#             "Hello, how are you?",
#             "I am learning machine learning.",
#             "The weather is nice today.",
#             "Python is a great programming language.",
#             "Deep learning is fascinating.",
#             "This is a test sentence.",
#             "Machine translation is useful.",
#             "Neural networks are powerful.",
#             "Training takes time.",
#             "Practice makes perfect."
#         ] * 10,  # Repeat for more data
#         'target': [
#             "Ciao, come stai?",
#             "Sto imparando il machine learning.",
#             "Il tempo è bello oggi.",
#             "Python è un ottimo linguaggio.",
#             "Il deep learning è affascinante.",
#             "Questa è una frase di prova.",
#             "La traduzione automatica è utile.",
#             "Le reti neurali sono potenti.",
#             "L'allenamento richiede tempo.",
#             "La pratica rende perfetti."
#         ] * 10
#     })
#
#     # Test configuration
#     config = {
#         'batch_size': 4,
#         'num_epochs': 2,
#         'lr': 1e-4,
#         'seq_len': 64,
#         'd_model': 128,
#         'n_heads': 4,
#         'n_layers': 2,
#         'd_ff': 256,
#         'dropout': 0.1,
#         'model_folder': 'test_weights'
#     }
#
#     # Create trainer
#     def progress_callback(progress, status, metrics):
#         print(f"[{progress*100:.1f}%] {status}")
#
#     trainer = StreamlitTrainer(
#         config=config,
#         data=sample_data,
#         progress_callback=progress_callback
#     )
#
#     # Train
#     print("Starting training test...")
#     model, tok_src, tok_tgt, history = trainer.train()
#
#     print("\nTraining complete!")
#     print(f"Final loss: {history['train_losses'][-1]:.4f}")
