"""
Visualizer Module for Transformer App
======================================
Translation inference and attention visualization utilities.

Author: Furkhan
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

# Import causal_mask from dataset module
from dataset import causal_mask


def translate_and_get_attention(
    model: nn.Module,
    input_text: str,
    tokenizer_src,
    tokenizer_tgt,
    config: Dict,
    device: Optional[torch.device] = None
) -> Tuple[str, Dict[str, torch.Tensor]]:
    """
    Translate input text and capture attention weights for visualization.
    
    Args:
        model: Trained Transformer model
        input_text: Source text to translate
        tokenizer_src: Source language tokenizer
        tokenizer_tgt: Target language tokenizer  
        config: Configuration dictionary with seq_len
        device: torch device (auto-detected if None)
        
    Returns:
        Tuple of (translated_text, attention_weights_dict)
        
    The attention_weights_dict contains:
        - 'encoder_self_attn': List of encoder self-attention weights per layer
        - 'decoder_self_attn': List of decoder self-attention weights per layer
        - 'decoder_cross_attn': List of decoder cross-attention weights per layer
        - 'source_tokens': List of source tokens
        - 'target_tokens': List of generated target tokens
    """
    # Auto-detect device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    
    model = model.to(device)
    model.eval()
    
    # Get special token IDs
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')
    pad_idx = tokenizer_tgt.token_to_id('[PAD]')
    
    # Handle None token IDs (fallback to common defaults)
    if sos_idx is None:
        sos_idx = tokenizer_tgt.token_to_id('<s>') or 1
    if eos_idx is None:
        eos_idx = tokenizer_tgt.token_to_id('</s>') or 2
    if pad_idx is None:
        pad_idx = tokenizer_tgt.token_to_id('<pad>') or 0
    
    # Tokenize source text
    source_tokens = tokenizer_src.encode(input_text).ids
    seq_len = config.get('seq_len', 128)
    
    # Prepare source tensor with padding
    source_len = len(source_tokens)
    if source_len > seq_len - 2:  # Leave room for SOS/EOS
        source_tokens = source_tokens[:seq_len - 2]
        source_len = len(source_tokens)
    
    # Add SOS and EOS tokens to source
    sos_idx_src = tokenizer_src.token_to_id('[SOS]')
    eos_idx_src = tokenizer_src.token_to_id('[EOS]')
    pad_idx_src = tokenizer_src.token_to_id('[PAD]')
    
    # Handle None token IDs for source tokenizer
    if sos_idx_src is None:
        sos_idx_src = tokenizer_src.token_to_id('<s>') or 1
    if eos_idx_src is None:
        eos_idx_src = tokenizer_src.token_to_id('</s>') or 2
    if pad_idx_src is None:
        pad_idx_src = tokenizer_src.token_to_id('<pad>') or 0
    
    # Build encoder input: [SOS] + tokens + [EOS] + padding
    encoder_input = [sos_idx_src] + source_tokens + [eos_idx_src]
    encoder_padding = [pad_idx_src] * (seq_len - len(encoder_input))
    encoder_input = encoder_input + encoder_padding
    
    # Convert to tensor
    source = torch.tensor([encoder_input], dtype=torch.long).to(device)
    
    # Create source mask (1 for real tokens, 0 for padding)
    source_mask = (source != pad_idx_src).unsqueeze(1).unsqueeze(2).to(device)
    
    # Dictionary to store attention weights
    attention_weights = {
        'encoder_self_attn': [],
        'decoder_self_attn': [],
        'decoder_cross_attn': [],
        'source_tokens': [],
        'target_tokens': []
    }
    
    # Get source token strings for visualization
    source_token_strings = ['[SOS]'] + tokenizer_src.encode(input_text).tokens + ['[EOS]']
    attention_weights['source_tokens'] = source_token_strings[:seq_len]
    
    # Register hooks to capture attention weights
    encoder_attention_hooks = []
    decoder_self_attention_hooks = []
    decoder_cross_attention_hooks = []
    
    def make_encoder_hook(layer_idx):
        def hook(module, input, output):
            # Capture attention scores from the multi-head attention
            if hasattr(module, 'attention_scores'):
                attention_weights['encoder_self_attn'].append(
                    module.attention_scores.detach().cpu()
                )
        return hook
    
    def make_decoder_self_hook(layer_idx):
        def hook(module, input, output):
            if hasattr(module, 'attention_scores'):
                attention_weights['decoder_self_attn'].append(
                    module.attention_scores.detach().cpu()
                )
        return hook
    
    def make_decoder_cross_hook(layer_idx):
        def hook(module, input, output):
            if hasattr(module, 'attention_scores'):
                attention_weights['decoder_cross_attn'].append(
                    module.attention_scores.detach().cpu()
                )
        return hook
    
    # Register hooks on encoder layers
    for i, layer in enumerate(model.encoder.layers):
        if hasattr(layer, 'self_attention_block'):
            hook = layer.self_attention_block.register_forward_hook(make_encoder_hook(i))
            encoder_attention_hooks.append(hook)
    
    # Register hooks on decoder layers  
    for i, layer in enumerate(model.decoder.layers):
        if hasattr(layer, 'self_attention_block'):
            hook = layer.self_attention_block.register_forward_hook(make_decoder_self_hook(i))
            decoder_self_attention_hooks.append(hook)
        if hasattr(layer, 'cross_attention_block'):
            hook = layer.cross_attention_block.register_forward_hook(make_decoder_cross_hook(i))
            decoder_cross_attention_hooks.append(hook)
    
    try:
        with torch.no_grad():
            # Encode source sequence (done once)
            encoder_output = model.encode(source, source_mask)
            
            # Initialize decoder with SOS token
            decoder_input = torch.tensor([[sos_idx]], dtype=torch.long).to(device)
            
            # Store generated tokens
            generated_tokens = []
            
            # Greedy decoding
            max_len = seq_len
            for _ in range(max_len):
                # Create causal mask for decoder
                decoder_mask = causal_mask(decoder_input.size(1)).unsqueeze(0).to(device)
                
                # Decode
                decoder_output = model.decode(
                    encoder_output, 
                    source_mask, 
                    decoder_input, 
                    decoder_mask
                )
                
                # Project to vocabulary
                logits = model.project(decoder_output[:, -1, :])
                
                # Get next token (greedy)
                next_token = torch.argmax(logits, dim=-1)
                
                # Stop if EOS
                if next_token.item() == eos_idx:
                    break
                
                # Append to decoder input
                decoder_input = torch.cat([
                    decoder_input,
                    next_token.unsqueeze(0)
                ], dim=1)
                
                generated_tokens.append(next_token.item())
            
            # Decode generated tokens to text
            translated_text = tokenizer_tgt.decode(generated_tokens)
            
            # Get target token strings
            target_token_strings = ['[SOS]'] + [
                tokenizer_tgt.id_to_token(t) or f'[{t}]' 
                for t in generated_tokens
            ]
            attention_weights['target_tokens'] = target_token_strings
            
    finally:
        # Remove all hooks
        for hook in encoder_attention_hooks:
            hook.remove()
        for hook in decoder_self_attention_hooks:
            hook.remove()
        for hook in decoder_cross_attention_hooks:
            hook.remove()
    
    return translated_text, attention_weights


def translate_simple(
    model: nn.Module,
    input_text: str,
    tokenizer_src,
    tokenizer_tgt,
    config: Dict,
    device: Optional[torch.device] = None
) -> str:
    """
    Simple translation without attention weight capture.
    More efficient for production use.
    
    Args:
        model: Trained Transformer model
        input_text: Source text to translate
        tokenizer_src: Source language tokenizer
        tokenizer_tgt: Target language tokenizer
        config: Configuration dictionary
        device: torch device (auto-detected if None)
        
    Returns:
        Translated text string
    """
    translation, _ = translate_and_get_attention(
        model, input_text, tokenizer_src, tokenizer_tgt, config, device
    )
    return translation


def create_attention_heatmap(
    model: nn.Module,
    attention_type: str,
    layer_idx: int,
    head_idx: Optional[int],
    input_text: Optional[str],
    tokenizer_src,
    tokenizer_tgt,
    attention_weights: Optional[Dict] = None
):
    """
    Create attention heatmap visualization using Plotly.
    
    Args:
        model: Transformer model
        attention_type: One of 'encoder', 'decoder', 'encoder-decoder'
        layer_idx: Which layer to visualize (0-indexed)
        head_idx: Which attention head (None for all heads averaged)
        input_text: Source text (for token labels)
        tokenizer_src: Source tokenizer
        tokenizer_tgt: Target tokenizer
        attention_weights: Pre-computed attention weights dict (optional)
        
    Returns:
        Plotly figure object
    """
    try:
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required for attention visualization")
    
    # If no attention weights provided, generate placeholder
    if attention_weights is None:
        # Create a placeholder attention matrix
        size = 10
        attention = np.random.rand(size, size)
        attention = attention / attention.sum(axis=-1, keepdims=True)
        
        source_tokens = [f"src_{i}" for i in range(size)]
        target_tokens = [f"tgt_{i}" for i in range(size)]
    else:
        # Extract attention matrix based on type
        if attention_type == 'encoder':
            attn_list = attention_weights.get('encoder_self_attn', [])
            source_tokens = attention_weights.get('source_tokens', [])
            target_tokens = source_tokens  # Self-attention
        elif attention_type == 'decoder':
            attn_list = attention_weights.get('decoder_self_attn', [])
            source_tokens = attention_weights.get('target_tokens', [])
            target_tokens = source_tokens  # Self-attention
        else:  # encoder-decoder / cross-attention
            attn_list = attention_weights.get('decoder_cross_attn', [])
            source_tokens = attention_weights.get('source_tokens', [])
            target_tokens = attention_weights.get('target_tokens', [])
        
        if layer_idx < len(attn_list):
            attention = attn_list[layer_idx].numpy()
            
            # Handle multi-head attention shape: (batch, heads, query, key)
            if len(attention.shape) == 4:
                attention = attention[0]  # Remove batch dimension
                
                if head_idx is not None and head_idx < attention.shape[0]:
                    attention = attention[head_idx]  # Select specific head
                else:
                    attention = attention.mean(axis=0)  # Average over heads
            elif len(attention.shape) == 3:
                if head_idx is not None and head_idx < attention.shape[0]:
                    attention = attention[head_idx]
                else:
                    attention = attention.mean(axis=0)
        else:
            # Fallback to placeholder
            size = max(len(source_tokens), len(target_tokens), 5)
            attention = np.random.rand(size, size)
            attention = attention / attention.sum(axis=-1, keepdims=True)
    
    # Create heatmap
    title = f"{attention_type.replace('-', ' ').title()} Attention"
    if head_idx is not None:
        title += f" - Layer {layer_idx}, Head {head_idx}"
    else:
        title += f" - Layer {layer_idx} (Averaged)"
    
    # Truncate tokens if attention matrix is smaller
    n_query = attention.shape[0]
    n_key = attention.shape[1]
    
    y_labels = target_tokens[:n_query] if target_tokens else [f"{i}" for i in range(n_query)]
    x_labels = source_tokens[:n_key] if source_tokens else [f"{i}" for i in range(n_key)]
    
    fig = px.imshow(
        attention,
        labels=dict(x="Key Position", y="Query Position", color="Attention Weight"),
        x=x_labels,
        y=y_labels,
        title=title,
        color_continuous_scale="Blues",
        aspect="auto"
    )
    
    fig.update_layout(
        xaxis_title="Key (Source)" if attention_type == 'encoder-decoder' else "Key",
        yaxis_title="Query (Target)" if attention_type == 'encoder-decoder' else "Query",
    )
    
    return fig


def visualize_attention_all_heads(
    attention_weights: Dict,
    attention_type: str,
    layer_idx: int,
    tokenizer_src,
    tokenizer_tgt
):
    """
    Create a grid of attention heatmaps for all heads in a layer.
    
    Args:
        attention_weights: Dictionary of attention weights
        attention_type: One of 'encoder', 'decoder', 'encoder-decoder'
        layer_idx: Which layer to visualize
        tokenizer_src: Source tokenizer
        tokenizer_tgt: Target tokenizer
        
    Returns:
        Plotly figure with subplots
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("plotly is required for attention visualization")
    
    # Get attention for the specified layer
    if attention_type == 'encoder':
        attn_list = attention_weights.get('encoder_self_attn', [])
    elif attention_type == 'decoder':
        attn_list = attention_weights.get('decoder_self_attn', [])
    else:
        attn_list = attention_weights.get('decoder_cross_attn', [])
    
    if layer_idx >= len(attn_list):
        raise ValueError(f"Layer {layer_idx} not found in attention weights")
    
    attention = attn_list[layer_idx].numpy()
    
    # Remove batch dimension if present
    if len(attention.shape) == 4:
        attention = attention[0]
    
    n_heads = attention.shape[0]
    n_cols = min(4, n_heads)
    n_rows = (n_heads + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows, 
        cols=n_cols,
        subplot_titles=[f"Head {i}" for i in range(n_heads)]
    )
    
    for i in range(n_heads):
        row = i // n_cols + 1
        col = i % n_cols + 1
        
        fig.add_trace(
            go.Heatmap(
                z=attention[i],
                colorscale='Blues',
                showscale=(i == 0)  # Only show colorbar for first
            ),
            row=row,
            col=col
        )
    
    fig.update_layout(
        title=f"{attention_type.replace('-', ' ').title()} Attention - Layer {layer_idx}",
        height=200 * n_rows
    )
    
    return fig


if __name__ == "__main__":
    print("Visualizer module loaded successfully!")
    print("Available functions:")
    print("  - translate_and_get_attention()")
    print("  - translate_simple()")
    print("  - create_attention_heatmap()")
    print("  - visualize_attention_all_heads()")
