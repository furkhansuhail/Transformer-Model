"""
================================================================================
TRANSFORMER ARCHITECTURE - COMPLETE IMPLEMENTATION
================================================================================
Paper: "Attention Is All You Need" (Vaswani et al., 2017)
       Published at NIPS 2017, arXiv:1706.03762v7

This implementation follows the original Transformer architecture exactly as
described in the paper. Each component is annotated with:
- Section references from the paper
- Mathematical formulas (equation numbers)
- Dimensional analysis at each step
- Design rationale and intuitions

Architecture Overview (Figure 1 in paper):
┌─────────────────────────────────────────────────────────────────────────────┐
│                              TRANSFORMER                                     │
│                                                                             │
│   ┌─────────────────────┐              ┌─────────────────────┐              │
│   │      ENCODER        │              │      DECODER        │              │
│   │                     │              │                     │              │
│   │  ┌───────────────┐  │              │  ┌───────────────┐  │              │
│   │  │ Multi-Head    │  │              │  │ Linear +      │  │              │
│   │  │ Self-Attention│  │              │  │ Softmax       │  │              │
│   │  └───────────────┘  │              │  └───────────────┘  │              │
│   │         ↓           │              │         ↑           │              │
│   │  ┌───────────────┐  │              │  ┌───────────────┐  │              │
│   │  │ Add & Norm    │  │              │  │ Feed Forward  │  │              │
│   │  └───────────────┘  │              │  └───────────────┘  │              │
│   │         ↓           │    ────────► │         ↑           │              │
│   │  ┌───────────────┐  │   Encoder    │  ┌───────────────┐  │              │
│   │  │ Feed Forward  │  │   Output     │  │ Cross-Attention│ │              │
│   │  └───────────────┘  │              │  └───────────────┘  │              │
│   │         ↓           │              │         ↑           │              │
│   │  ┌───────────────┐  │              │  ┌───────────────┐  │              │
│   │  │ Add & Norm    │  │              │  │ Masked        │  │              │
│   │  └───────────────┘  │              │  │ Self-Attention│  │              │
│   │         ↑           │              │  └───────────────┘  │              │
│   │    ×N layers        │              │    ×N layers        │              │
│   └─────────────────────┘              └─────────────────────┘              │
│            ↑                                      ↑                          │
│   ┌─────────────────┐                   ┌─────────────────┐                 │
│   │ Positional      │                   │ Positional      │                 │
│   │ Encoding        │                   │ Encoding        │                 │
│   └─────────────────┘                   └─────────────────┘                 │
│            ↑                                      ↑                          │
│   ┌─────────────────┐                   ┌─────────────────┐                 │
│   │ Input           │                   │ Output          │                 │
│   │ Embedding       │                   │ Embedding       │                 │
│   └─────────────────┘                   └─────────────────┘                 │
│            ↑                                      ↑                          │
│        [Inputs]                          [Outputs (shifted right)]          │
└─────────────────────────────────────────────────────────────────────────────┘

Key Hyperparameters from Paper (Table 3):
- d_model = 512     (embedding dimension, all sublayers output this dimension)
- N = 6             (number of encoder/decoder layers)
- h = 8             (number of attention heads)
- d_k = d_v = 64    (dimension per head = d_model / h)
- d_ff = 2048       (feed-forward inner dimension)
- P_drop = 0.1      (dropout rate)
================================================================================
"""

import torch
import torch.nn as nn
import math


# ==============================================================================
# LAYER NORMALIZATION
# ==============================================================================
# Paper Reference: Section 3.1 - "...followed by layer normalization [1]"
# Citation [1]: Ba, Kiros, Hinton - "Layer Normalization" (2016)
#
# Layer Normalization normalizes across the feature dimension (last dimension)
# for each position independently. This is different from Batch Normalization
# which normalizes across the batch dimension.
#
# Why Layer Norm instead of Batch Norm?
# 1. Works with variable sequence lengths (common in NLP)
# 2. No dependency on batch statistics during inference
# 3. More stable for recurrent/attention architectures
#
# Formula:
#   LayerNorm(x) = α * (x - μ) / (σ + ε) + β
#
# Where:
#   μ = mean of x across features (last dimension)
#   σ = standard deviation of x across features
#   α = learnable scale parameter (initialized to 1)
#   β = learnable bias parameter (initialized to 0)
#   ε = small constant for numerical stability (typically 1e-6)
# ==============================================================================
class LayerNormalization(nn.Module):
    """
    Layer Normalization as described in Ba et al. (2016).
    
    Used throughout the Transformer for stabilizing the hidden state dynamics.
    Applied after each sub-layer (attention and feed-forward) in combination
    with residual connections.
    
    The paper uses the formulation: LayerNorm(x + Sublayer(x))
    This implementation provides the LayerNorm component.
    
    Attributes:
        eps (float): Small constant to prevent division by zero. Default 1e-6.
        alpha (nn.Parameter): Learnable scale parameter, shape (features,).
                             Initialized to ones - allows the network to learn
                             to scale the normalized output.
        bias (nn.Parameter): Learnable shift parameter, shape (features,).
                            Initialized to zeros - allows the network to learn
                            to shift the normalized output.
    """

    def __init__(self, features: int, eps: float = 10**-6) -> None:
        """
        Initialize Layer Normalization.
        
        Args:
            features (int): The size of the last dimension of the input tensor.
                           In the Transformer, this equals d_model (512).
            eps (float): Epsilon for numerical stability. Default: 1e-6.
                        Prevents division by zero when std is very small.
        """
        super().__init__()
        
        # Epsilon for numerical stability in division
        # Prevents NaN/Inf when standard deviation is near zero
        self.eps = eps
        
        # Learnable scale parameter (γ in some notations)
        # Shape: (features,) = (512,) for d_model=512
        # Initialized to 1.0 - identity transformation initially
        # The network learns to scale different features differently
        self.alpha = nn.Parameter(torch.ones(features))
        
        # Learnable bias/shift parameter (β in some notations)
        # Shape: (features,) = (512,) for d_model=512
        # Initialized to 0.0 - no shift initially
        # The network learns optimal bias for each feature
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        """
        Apply layer normalization to input tensor.
        
        The normalization is applied across the last dimension (features),
        independently for each position in each sequence in the batch.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, hidden_size)
                             In Transformer: (batch, seq_len, d_model)
                             Example: (32, 100, 512)
        
        Returns:
            torch.Tensor: Normalized tensor of same shape as input.
                         Each position's features are normalized to have
                         approximately zero mean and unit variance,
                         then scaled by alpha and shifted by bias.
        
        Computation Flow:
            1. Compute mean across features: μ = E[x] 
            2. Compute std across features: σ = √(Var[x])
            3. Normalize: x_norm = (x - μ) / (σ + ε)
            4. Scale and shift: output = α * x_norm + β
        """
        # ──────────────────────────────────────────────────────────────────────
        # Step 1: Compute mean across the feature dimension (dim=-1)
        # ──────────────────────────────────────────────────────────────────────
        # Input shape: (batch, seq_len, hidden_size) e.g., (32, 100, 512)
        # Mean is computed for each position independently
        # keepdim=True maintains shape for broadcasting: (32, 100, 1)
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 2: Compute standard deviation across the feature dimension
        # ──────────────────────────────────────────────────────────────────────
        # std uses Bessel's correction by default (unbiased=True)
        # keepdim=True for broadcasting: (32, 100, 1)
        std = x.std(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 3: Normalize, scale, and shift
        # ──────────────────────────────────────────────────────────────────────
        # (x - mean): Center the data (zero mean)
        # / (std + eps): Scale to unit variance (eps prevents div by zero)
        # * alpha: Apply learned scaling (element-wise, broadcasts from (512,))
        # + bias: Apply learned shift (element-wise, broadcasts from (512,))
        #
        # Broadcasting:
        #   (batch, seq_len, hidden_size) - (batch, seq_len, 1) → works
        #   result * (hidden_size,) → broadcasts correctly
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


# ==============================================================================
# POSITION-WISE FEED-FORWARD NETWORK
# ==============================================================================
# Paper Reference: Section 3.3 - "Position-wise Feed-Forward Networks"
#
# Quote from paper:
# "In addition to attention sub-layers, each of the layers in our encoder and 
# decoder contains a fully connected feed-forward network, which is applied to 
# each position separately and identically."
#
# This is essentially a 2-layer MLP applied independently to each position.
# It's called "position-wise" because the same transformation is applied to
# every position, but there's no interaction between positions (unlike attention).
#
# Mathematical Formula (Equation 2 in paper):
#   FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
#
# Or equivalently:
#   FFN(x) = ReLU(xW₁ + b₁)W₂ + b₂
#
# Dimensions from paper:
#   - Input/Output: d_model = 512
#   - Inner layer: d_ff = 2048 (4× expansion)
#
# The expansion to a higher dimension (2048) followed by projection back down
# allows the network to learn richer representations. This bottleneck structure
# is similar to the expansion in ResNet bottleneck blocks.
#
# Another interpretation from paper:
# "Another way of describing this is as two convolutions with kernel size 1."
# This is because 1×1 convolutions over sequence positions are mathematically
# equivalent to position-wise linear transformations.
# ==============================================================================
class FeedForwardBlock(nn.Module):
    """
    Position-wise Feed-Forward Network as described in Section 3.3 of the paper.
    
    Applied identically to each position in the sequence, but with no
    interaction between positions. This is where the model learns complex
    feature transformations after attention has gathered contextual information.
    
    Architecture:
        Input (d_model) → Linear → ReLU → Dropout → Linear → Output (d_model)
              512      →  2048   →      →         →  512
    
    The inner dimension expansion (512 → 2048) allows the network to learn
    in a higher-dimensional space before projecting back down.
    
    Attributes:
        linear_1 (nn.Linear): First linear transformation, d_model → d_ff
                             Includes weights W₁ (d_model × d_ff) and bias b₁
        dropout (nn.Dropout): Dropout for regularization (P_drop = 0.1)
        linear_2 (nn.Linear): Second linear transformation, d_ff → d_model
                             Includes weights W₂ (d_ff × d_model) and bias b₂
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        """
        Initialize the Feed-Forward Network.
        
        Args:
            d_model (int): Model dimension (input and output size).
                          Paper default: 512
            d_ff (int): Inner layer dimension (hidden size).
                       Paper default: 2048 (4× d_model)
                       This expansion allows learning richer representations.
            dropout (float): Dropout probability for regularization.
                           Paper default: 0.1
        """
        super().__init__()
        
        # ──────────────────────────────────────────────────────────────────────
        # First Linear Layer: Expansion
        # ──────────────────────────────────────────────────────────────────────
        # W₁: (d_model, d_ff) = (512, 2048)
        # b₁: (d_ff,) = (2048,)
        # This expands the representation to a higher dimensional space
        # where complex feature interactions can be learned
        self.linear_1 = nn.Linear(d_model, d_ff)  # W₁ and b₁
        
        # ──────────────────────────────────────────────────────────────────────
        # Dropout Layer
        # ──────────────────────────────────────────────────────────────────────
        # Applied after ReLU activation
        # Paper Section 5.4: "We apply dropout to the output of each sub-layer"
        # Helps prevent overfitting by randomly zeroing elements
        self.dropout = nn.Dropout(dropout)
        
        # ──────────────────────────────────────────────────────────────────────
        # Second Linear Layer: Projection
        # ──────────────────────────────────────────────────────────────────────
        # W₂: (d_ff, d_model) = (2048, 512)
        # b₂: (d_model,) = (512,)
        # Projects back to model dimension for residual connection
        self.linear_2 = nn.Linear(d_ff, d_model)  # W₂ and b₂

    def forward(self, x):
        """
        Apply position-wise feed-forward transformation.
        
        Implements Equation 2: FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, d_model)
                             Example: (32, 100, 512)
        
        Returns:
            torch.Tensor: Output tensor of shape (batch, seq_len, d_model)
                         Same shape as input, ready for residual connection.
        
        Computation Flow:
            1. Linear_1: (batch, seq_len, 512) → (batch, seq_len, 2048)
            2. ReLU: Element-wise max(0, x) - introduces non-linearity
            3. Dropout: Regularization during training
            4. Linear_2: (batch, seq_len, 2048) → (batch, seq_len, 512)
        
        Note: The same weights are applied to every position, but positions
        don't interact with each other in this layer. Position interaction
        happens only in the attention layers.
        """
        # ──────────────────────────────────────────────────────────────────────
        # Complete forward pass in one line:
        # ──────────────────────────────────────────────────────────────────────
        # Step 1: self.linear_1(x)
        #         (batch, seq_len, d_model) → (batch, seq_len, d_ff)
        #         (32, 100, 512) → (32, 100, 2048)
        #
        # Step 2: torch.relu(...)
        #         ReLU activation: max(0, x)
        #         Introduces non-linearity, allows learning complex functions
        #         Shape unchanged: (32, 100, 2048)
        #
        # Step 3: self.dropout(...)
        #         Randomly zeros elements with probability dropout
        #         Only active during training (model.train())
        #         Shape unchanged: (32, 100, 2048)
        #
        # Step 4: self.linear_2(...)
        #         (batch, seq_len, d_ff) → (batch, seq_len, d_model)
        #         (32, 100, 2048) → (32, 100, 512)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


# ==============================================================================
# INPUT EMBEDDINGS
# ==============================================================================
# Paper Reference: Section 3.4 - "Embeddings and Softmax"
#
# Quote from paper:
# "Similarly to other sequence transduction models, we use learned embeddings 
# to convert the input tokens and output tokens to vectors of dimension d_model."
#
# And importantly:
# "In the embedding layers, we multiply those weights by √d_model."
#
# Why scale by √d_model?
# The embedding vectors are initialized with relatively small values (typically
# from a normal distribution with small variance). The positional encodings
# (which are added to embeddings) have values in [-1, 1]. Without scaling,
# the embedding signal would be drowned out by positional encoding.
#
# Scaling by √512 ≈ 22.6 brings embedding magnitudes closer to positional
# encoding magnitudes, ensuring both signals contribute meaningfully.
#
# The paper also mentions weight tying (Section 3.4):
# "In our model, we share the same weight matrix between the two embedding 
# layers and the pre-softmax linear transformation"
# (This sharing is not implemented here but can be added for parameter efficiency)
# ==============================================================================
class InputEmbeddings(nn.Module):
    """
    Token Embedding Layer with √d_model scaling as described in Section 3.4.
    
    Converts discrete token indices into continuous d_model-dimensional vectors.
    The learned embedding matrix serves as a lookup table where each row
    corresponds to a token in the vocabulary.
    
    The √d_model scaling is crucial for ensuring embedding magnitudes are
    comparable to positional encoding magnitudes after addition.
    
    Attributes:
        d_model (int): Embedding dimension (512 in base model)
        vocab_size (int): Size of vocabulary (number of unique tokens)
        embedding (nn.Embedding): Learnable embedding matrix of shape
                                 (vocab_size, d_model)
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        """
        Initialize the embedding layer.
        
        Args:
            d_model (int): Dimension of embedding vectors.
                          Paper default: 512
                          All embeddings will be d_model-dimensional.
            vocab_size (int): Number of tokens in vocabulary.
                            Typical values: 30000-50000 for subword tokenization
                            Paper: ~37000 for EN-DE (byte-pair encoding)
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # ──────────────────────────────────────────────────────────────────────
        # Embedding Layer
        # ──────────────────────────────────────────────────────────────────────
        # Creates a lookup table of shape (vocab_size, d_model)
        # Example: (37000, 512) for 37K vocabulary
        #
        # Each row is a learnable d_model-dimensional vector representing
        # the semantic meaning of that token.
        #
        # PyTorch initializes embeddings from N(0, 1) by default
        # (later Xavier initialized in build_transformer)
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        """
        Convert token indices to scaled embedding vectors.
        
        Args:
            x (torch.Tensor): Token indices of shape (batch, seq_len)
                             Each value is an integer in [0, vocab_size-1]
                             Example: (32, 100) for batch of 32, length 100
        
        Returns:
            torch.Tensor: Embedding vectors of shape (batch, seq_len, d_model)
                         Scaled by √d_model as per paper Section 3.4.
                         Example: (32, 100, 512)
        
        Why √d_model scaling?
            - Embeddings initialized with small values (variance ≈ 1)
            - Positional encodings have values in range [-1, 1]
            - Without scaling: embeddings ~O(1), PE ~O(1), but PE dominates
            - With √512 ≈ 22.6 scaling: embeddings ~O(22), better balance
            
            This ensures that the token identity and position information
            both contribute meaningfully to the final representation.
        """
        # ──────────────────────────────────────────────────────────────────────
        # Embedding lookup and scaling
        # ──────────────────────────────────────────────────────────────────────
        # self.embedding(x): (batch, seq_len) → (batch, seq_len, d_model)
        #                    Looks up embedding vector for each token
        #
        # * math.sqrt(self.d_model): Scales by √512 ≈ 22.6
        #                            Critical for proper magnitude balance
        return self.embedding(x) * math.sqrt(self.d_model)


# ==============================================================================
# POSITIONAL ENCODING
# ==============================================================================
# Paper Reference: Section 3.5 - "Positional Encoding"
#
# Quote from paper:
# "Since our model contains no recurrence and no convolution, in order for 
# the model to make use of the order of the sequence, we must inject some 
# information about the relative or absolute position of the tokens in 
# the sequence."
#
# The Transformer, unlike RNNs, processes all positions in parallel.
# Without positional encoding, the model would be permutation invariant -
# it couldn't distinguish "dog bites man" from "man bites dog".
#
# Sinusoidal Positional Encoding Formula (from paper):
#   PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# Where:
#   pos = position in sequence (0, 1, 2, ..., seq_len-1)
#   i = dimension index (0, 1, 2, ..., d_model/2 - 1)
#   2i = even dimensions get sine
#   2i+1 = odd dimensions get cosine
#
# Why sinusoidal functions?
# 1. Bounded values: sin/cos ∈ [-1, 1], numerically stable
# 2. Unique encoding: Each position gets a unique pattern
# 3. Relative positions: PE(pos+k) can be expressed as linear function of PE(pos)
#    This allows the model to easily learn to attend by relative position
# 4. Extrapolation: Can handle sequences longer than seen during training
#
# The wavelengths form a geometric progression from 2π to 10000·2π
# (from high frequency to low frequency across dimensions)
#
# Paper also experimented with learned positional embeddings (Table 3, row E)
# and found "nearly identical results" - they chose sinusoidal for extrapolation.
# ==============================================================================
class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding as described in Section 3.5 of the paper.
    
    Adds position-dependent patterns to embeddings so the model can
    distinguish between different positions in the sequence. Uses
    fixed (non-learned) sinusoidal functions at different frequencies.
    
    The encoding for each position is a unique d_model-dimensional vector
    where even indices use sine and odd indices use cosine, with frequencies
    that decrease geometrically across dimensions.
    
    Attributes:
        d_model (int): Model dimension (must match embedding dimension)
        seq_len (int): Maximum sequence length supported
        dropout (nn.Dropout): Dropout applied after adding positional encoding
        pe (torch.Tensor): Pre-computed positional encodings, registered as
                          a buffer (not a parameter - not learned)
    """

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        """
        Initialize positional encoding.
        
        Pre-computes the sinusoidal patterns for all positions up to seq_len.
        These are stored as a buffer (not parameter) since they're fixed.
        
        Args:
            d_model (int): Dimension of the model (embedding size).
                          Paper default: 512
            seq_len (int): Maximum sequence length to pre-compute.
                          Paper: 512 for translation tasks
            dropout (float): Dropout probability.
                           Paper default: 0.1
                           Section 5.4: "we apply dropout to the sums of 
                           the embeddings and the positional encodings"
        """
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        
        # ──────────────────────────────────────────────────────────────────────
        # Dropout: Applied after adding PE to embeddings
        # ──────────────────────────────────────────────────────────────────────
        # Paper Section 5.4: "we apply dropout to the sums of the embeddings 
        # and the positional encodings in both the encoder and decoder stacks"
        self.dropout = nn.Dropout(dropout)
        
        # ──────────────────────────────────────────────────────────────────────
        # Pre-compute Positional Encoding Matrix
        # ──────────────────────────────────────────────────────────────────────
        # Create empty matrix: (seq_len, d_model) e.g., (512, 512)
        pe = torch.zeros(seq_len, d_model)
        
        # ──────────────────────────────────────────────────────────────────────
        # Position indices: 0, 1, 2, ..., seq_len-1
        # ──────────────────────────────────────────────────────────────────────
        # Shape: (seq_len, 1) for broadcasting
        # Example: [[0], [1], [2], ..., [511]]
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        
        # ──────────────────────────────────────────────────────────────────────
        # Division term for frequency calculation
        # ──────────────────────────────────────────────────────────────────────
        # Formula: 10000^(2i/d_model) where i = 0, 1, 2, ..., d_model/2 - 1
        #
        # We compute this as: exp(2i * (-log(10000) / d_model))
        # Which equals: exp(-2i * log(10000) / d_model)
        #             = exp(log(10000^(-2i/d_model)))
        #             = 10000^(-2i/d_model)
        #             = 1 / 10000^(2i/d_model)
        #
        # Shape: (d_model/2,) = (256,) for d_model=512
        #
        # torch.arange(0, d_model, 2) gives [0, 2, 4, ..., d_model-2]
        # These are the "2i" values (even indices)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # ──────────────────────────────────────────────────────────────────────
        # Apply sine to even indices: PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        # ──────────────────────────────────────────────────────────────────────
        # position * div_term: (seq_len, 1) * (d_model/2,) → (seq_len, d_model/2)
        # Broadcasting: each position multiplied by each frequency term
        #
        # pe[:, 0::2] selects columns 0, 2, 4, ... (even indices)
        # Shape being assigned: (seq_len, d_model/2)
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # ──────────────────────────────────────────────────────────────────────
        # Apply cosine to odd indices: PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        # ──────────────────────────────────────────────────────────────────────
        # pe[:, 1::2] selects columns 1, 3, 5, ... (odd indices)
        # Uses same frequency as corresponding even index (paired sin/cos)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # ──────────────────────────────────────────────────────────────────────
        # Add batch dimension and register as buffer
        # ──────────────────────────────────────────────────────────────────────
        # Unsqueeze adds batch dimension: (seq_len, d_model) → (1, seq_len, d_model)
        # This allows broadcasting when adding to batched embeddings
        pe = pe.unsqueeze(0)  # (1, seq_len, d_model)
        
        # register_buffer: Saves pe with model state but NOT as a parameter
        # - Included when calling model.state_dict()
        # - Moves with model to GPU/CPU via model.to(device)
        # - NOT updated by optimizer (fixed, not learned)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x (torch.Tensor): Input embeddings of shape (batch, seq_len, d_model)
                             These should be the scaled token embeddings.
                             Example: (32, 100, 512)
        
        Returns:
            torch.Tensor: Position-encoded embeddings of shape (batch, seq_len, d_model)
                         The positional encoding is added element-wise, then
                         dropout is applied.
        
        Note on requires_grad_(False):
            The positional encoding is fixed/frozen - we don't want gradients
            to flow through it. This is made explicit with requires_grad_(False).
        
        Broadcasting:
            pe: (1, seq_len, d_model)
            x:  (batch, seq_len, d_model)
            Addition broadcasts pe across the batch dimension.
        """
        # ──────────────────────────────────────────────────────────────────────
        # Add positional encoding to embeddings
        # ──────────────────────────────────────────────────────────────────────
        # self.pe[:, :x.shape[1], :] slices to match input sequence length
        # This handles variable-length sequences (don't need full seq_len PE)
        #
        # x.shape[1] is the actual sequence length of input
        # pe slice: (1, actual_seq_len, d_model)
        # Broadcasting: (batch, seq_len, d_model) + (1, seq_len, d_model)
        #             → (batch, seq_len, d_model)
        #
        # requires_grad_(False): Explicitly marks PE as non-differentiable
        # This is defensive - register_buffer already doesn't track gradients
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        
        # ──────────────────────────────────────────────────────────────────────
        # Apply dropout (Section 5.4)
        # ──────────────────────────────────────────────────────────────────────
        # "we apply dropout to the sums of the embeddings and the positional 
        # encodings in both the encoder and decoder stacks"
        return self.dropout(x)


# ==============================================================================
# RESIDUAL CONNECTION WITH LAYER NORMALIZATION
# ==============================================================================
# Paper Reference: Section 3.1 - Encoder and Decoder Stacks
#
# Quote from paper:
# "We employ a residual connection [11] around each of the two sub-layers, 
# followed by layer normalization [1]. That is, the output of each sub-layer 
# is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function 
# implemented by the sub-layer itself."
#
# Citation [11]: He et al. - "Deep Residual Learning" (ResNet paper)
#
# Residual connections (skip connections) are crucial for training deep networks:
# 1. Enable gradient flow through many layers (mitigate vanishing gradients)
# 2. Allow layers to learn residual functions (easier than full mappings)
# 3. Enable training of much deeper networks
#
# IMPORTANT ARCHITECTURAL NOTE:
# The paper describes POST-NORM: LayerNorm(x + Sublayer(x))
# This implementation uses PRE-NORM: x + Sublayer(LayerNorm(x))
#
# Pre-norm applies layer normalization BEFORE the sublayer, which:
# - Improves training stability (gradients flow more easily)
# - Is used in GPT-2, GPT-3, and most modern Transformers
# - May require different learning rate schedules than post-norm
#
# The difference:
#   POST-NORM (original paper): output = LayerNorm(x + Sublayer(x))
#   PRE-NORM (this implementation): output = x + Sublayer(LayerNorm(x))
# ==============================================================================
class ResidualConnection(nn.Module):
    """
    Residual Connection with Pre-Layer Normalization.
    
    Wraps a sublayer (attention or feed-forward) with:
    1. Layer normalization (applied first - Pre-LN variant)
    2. The sublayer transformation
    3. Dropout on sublayer output
    4. Residual addition (skip connection)
    
    This deviates from the original paper's Post-LN but is more stable
    for training and is standard in modern implementations.
    
    Attributes:
        dropout (nn.Dropout): Dropout applied to sublayer output
        norm (LayerNormalization): Layer normalization applied before sublayer
    """
    
    def __init__(self, features: int, dropout: float) -> None:
        """
        Initialize residual connection block.
        
        Args:
            features (int): Feature dimension for layer normalization.
                           Should equal d_model (512).
            dropout (float): Dropout probability.
                           Paper default: 0.1
        """
        super().__init__()
        
        # ──────────────────────────────────────────────────────────────────────
        # Dropout: Applied to sublayer output before residual addition
        # ──────────────────────────────────────────────────────────────────────
        # Section 5.4: "We apply dropout to the output of each sub-layer, 
        # before it is added to the sub-layer input and normalized."
        self.dropout = nn.Dropout(dropout)
        
        # ──────────────────────────────────────────────────────────────────────
        # Layer Normalization
        # ──────────────────────────────────────────────────────────────────────
        # In this PRE-NORM variant, LayerNorm is applied BEFORE the sublayer
        # This differs from the paper but improves training stability
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        """
        Apply residual connection with pre-normalization.
        
        Computation: output = x + Dropout(Sublayer(LayerNorm(x)))
        
        This is the PRE-NORM variant, differing from paper's POST-NORM:
        Paper: LayerNorm(x + Sublayer(x))
        Here:  x + Sublayer(LayerNorm(x))
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, d_model)
            sublayer (callable): The sublayer function to apply.
                                Either attention or feed-forward.
                                Takes normalized x and returns same shape.
        
        Returns:
            torch.Tensor: Output of shape (batch, seq_len, d_model)
                         Residual connection allows gradient flow and
                         enables learning of residual functions.
        
        Why this helps training:
            - Gradient can flow directly through the skip connection
            - Sublayer only needs to learn the "residual" (what to add)
            - Easier than learning the full transformation from scratch
            - Enables training of 6+ layer deep networks
        """
        # ──────────────────────────────────────────────────────────────────────
        # Pre-LayerNorm Residual Connection
        # ──────────────────────────────────────────────────────────────────────
        # Step 1: self.norm(x) - Normalize input before sublayer
        #         Stabilizes the input distribution for sublayer
        #
        # Step 2: sublayer(...) - Apply attention or feed-forward
        #         Operates on normalized input
        #
        # Step 3: self.dropout(...) - Regularization on sublayer output
        #         Randomly zeros elements during training
        #
        # Step 4: x + ... - Residual connection (skip connection)
        #         Direct path for gradients, enables identity function
        return x + self.dropout(sublayer(self.norm(x)))


# ==============================================================================
# MULTI-HEAD ATTENTION
# ==============================================================================
# Paper Reference: Section 3.2.2 - "Multi-Head Attention"
#
# This is the core innovation of the Transformer architecture.
#
# Quote from paper:
# "Instead of performing a single attention function with d_model-dimensional 
# keys, values and queries, we found it beneficial to linearly project the 
# queries, keys and values h times with different, learned linear projections 
# to dk, dk and dv dimensions, respectively."
#
# Multi-Head Attention Formula (from paper):
#   MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
#   where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
#
# And Scaled Dot-Product Attention (Equation 1):
#   Attention(Q, K, V) = softmax(QK^T / √d_k) V
#
# Parameter matrices (from paper):
#   W_i^Q ∈ R^(d_model × d_k)  - Query projection for head i
#   W_i^K ∈ R^(d_model × d_k)  - Key projection for head i
#   W_i^V ∈ R^(d_model × d_v)  - Value projection for head i
#   W^O   ∈ R^(h·d_v × d_model) - Output projection
#
# Paper hyperparameters:
#   h = 8 (number of heads)
#   d_k = d_v = d_model / h = 512 / 8 = 64
#
# Why √d_k scaling? (Section 3.2.1):
# "We suspect that for large values of d_k, the dot products grow large in 
# magnitude, pushing the softmax function into regions where it has extremely 
# small gradients. To counteract this effect, we scale the dot products by 1/√d_k."
#
# Mathematical intuition: If q and k have components with mean 0 and variance 1,
# then q·k has variance d_k. Dividing by √d_k normalizes variance back to 1.
#
# Why Multiple Heads? (Section 3.2.2):
# "Multi-head attention allows the model to jointly attend to information from 
# different representation subspaces at different positions. With a single 
# attention head, averaging inhibits this."
#
# Different heads can learn to attend to:
# - Different syntactic relationships (subject-verb, adjective-noun)
# - Different semantic relationships (coreference, entailment)
# - Different distance patterns (local vs long-range)
# ==============================================================================
class MultiHeadAttentionBlock(nn.Module):
    """
    Multi-Head Attention as described in Section 3.2.2 of the paper.
    
    Performs attention in parallel across h heads, allowing the model to
    jointly attend to information from different representation subspaces.
    
    Architecture:
        Input (Q, K, V) → Linear projections (h heads) → Scaled Dot-Product 
        Attention → Concat → Linear → Output
    
    Three types of attention in the Transformer (Section 3.2.3):
    1. Encoder self-attention: Q=K=V from encoder (attend to all positions)
    2. Decoder self-attention: Q=K=V from decoder (attend to previous positions)
    3. Encoder-decoder attention: Q from decoder, K=V from encoder
    
    Attributes:
        d_model (int): Model dimension (512)
        h (int): Number of attention heads (8)
        d_k (int): Dimension per head (64 = 512/8)
        w_q (nn.Linear): Query projection matrix W^Q
        w_k (nn.Linear): Key projection matrix W^K
        w_v (nn.Linear): Value projection matrix W^V
        w_o (nn.Linear): Output projection matrix W^O
        dropout (nn.Dropout): Dropout on attention weights
        attention_scores: Stored attention weights for visualization
    """

    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        """
        Initialize Multi-Head Attention.
        
        Args:
            d_model (int): Model dimension. Paper default: 512
                          Must be divisible by h.
            h (int): Number of attention heads. Paper default: 8
                    Each head operates in d_model/h dimensional space.
            dropout (float): Dropout on attention weights. Paper default: 0.1
        """
        super().__init__()
        self.d_model = d_model  # 512
        self.h = h  # 8 heads
        
        # ──────────────────────────────────────────────────────────────────────
        # Verify d_model is divisible by h
        # ──────────────────────────────────────────────────────────────────────
        # Each head processes d_model/h dimensions
        # 512 / 8 = 64 dimensions per head
        assert d_model % h == 0, "d_model is not divisible by h"
        
        # ──────────────────────────────────────────────────────────────────────
        # Dimension per head: d_k = d_v = d_model / h
        # ──────────────────────────────────────────────────────────────────────
        # Paper: "For each of these we use d_k = d_v = d_model/h = 64"
        # This keeps total computation similar to single-head full-dimension attention
        self.d_k = d_model // h  # 64
        
        # ──────────────────────────────────────────────────────────────────────
        # Query, Key, Value Projection Matrices
        # ──────────────────────────────────────────────────────────────────────
        # Paper notation: W_i^Q, W_i^K, W_i^V for each head i
        # 
        # Implementation: Single large matrices that project all heads at once
        # W_q: (d_model, d_model) = (512, 512) 
        #      Conceptually 8 matrices of (512, 64) stacked
        #
        # bias=False: Paper doesn't mention biases, many implementations omit them
        #
        # These are the LEARNED projection matrices that transform input embeddings
        # into queries, keys, and values for attention computation
        self.w_q = nn.Linear(d_model, d_model, bias=False)  # W^Q
        self.w_k = nn.Linear(d_model, d_model, bias=False)  # W^K
        self.w_v = nn.Linear(d_model, d_model, bias=False)  # W^V
        
        # ──────────────────────────────────────────────────────────────────────
        # Output Projection Matrix
        # ──────────────────────────────────────────────────────────────────────
        # Paper: W^O ∈ R^(h·d_v × d_model)
        # After concatenating h heads (each d_v=64 dimensional), we have h*d_v=512
        # W_o projects back to d_model: (512, 512)
        #
        # This combines information from all heads into the final output
        self.w_o = nn.Linear(d_model, d_model, bias=False)  # W^O
        
        # ──────────────────────────────────────────────────────────────────────
        # Dropout on attention weights
        # ──────────────────────────────────────────────────────────────────────
        # Applied to attention probabilities (after softmax, before value weighting)
        # Helps prevent overfitting to specific attention patterns
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        """
        Scaled Dot-Product Attention (Section 3.2.1, Equation 1).
        
        Attention(Q, K, V) = softmax(QK^T / √d_k) V
        
        This is the core attention mechanism that:
        1. Computes compatibility between queries and keys (dot product)
        2. Scales by √d_k to prevent gradient vanishing in softmax
        3. Applies softmax to get attention weights (probability distribution)
        4. Uses weights to compute weighted sum of values
        
        Args:
            query (torch.Tensor): Query tensor of shape (batch, h, seq_len, d_k)
            key (torch.Tensor): Key tensor of shape (batch, h, seq_len, d_k)
            value (torch.Tensor): Value tensor of shape (batch, h, seq_len, d_k)
            mask (torch.Tensor or None): Attention mask. 0 = masked (don't attend),
                                        1 = not masked. Shape varies by use case.
            dropout (nn.Dropout): Dropout layer for attention weights.
        
        Returns:
            tuple: (attention_output, attention_weights)
                - attention_output: Shape (batch, h, seq_len, d_k)
                  Weighted sum of values based on attention
                - attention_weights: Shape (batch, h, seq_len, seq_len)
                  The attention probability matrix (useful for visualization)
        
        Why scaling by √d_k?
            Without scaling, for large d_k, dot products can be very large.
            Large values → softmax outputs very close to 0 or 1 (saturated)
            → very small gradients (vanishing gradient problem)
            
            Mathematical: If q, k have components with variance 1,
            q·k has variance d_k. Dividing by √d_k gives variance 1.
        """
        # Get d_k from query shape (last dimension)
        d_k = query.shape[-1]
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 1: Compute attention scores (QK^T / √d_k)
        # ──────────────────────────────────────────────────────────────────────
        # query @ key.transpose(-2, -1):
        #   (batch, h, seq_len, d_k) @ (batch, h, d_k, seq_len)
        #   → (batch, h, seq_len, seq_len)
        #
        # This gives dot product between every query and every key
        # Entry [b, h, i, j] = how much position i should attend to position j
        #
        # / math.sqrt(d_k): Scale by √64 ≈ 8 to prevent extreme values
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        # Shape: (batch, h, seq_len, seq_len)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 2: Apply mask (if provided)
        # ──────────────────────────────────────────────────────────────────────
        # Masking is used for:
        # 1. Padding mask: Don't attend to padding tokens
        # 2. Causal mask: In decoder, don't attend to future positions
        #
        # mask==0 indicates positions to mask out
        # We set those scores to -1e9 (large negative number)
        # After softmax, exp(-1e9) ≈ 0, so those positions get ~0 attention
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 3: Apply softmax to get attention weights
        # ──────────────────────────────────────────────────────────────────────
        # Softmax along last dimension (over keys for each query)
        # Converts scores to probability distribution that sums to 1
        # Each query's attention weights sum to 1 (except masked to ~0)
        attention_scores = attention_scores.softmax(dim=-1)
        # Shape: (batch, h, seq_len, seq_len)
        # attention_scores[b, h, i, :] sums to 1 (or ~1 if masking)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 4: Apply dropout to attention weights
        # ──────────────────────────────────────────────────────────────────────
        # Randomly zeros some attention weights during training
        # Helps prevent overfitting to specific attention patterns
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 5: Weighted sum of values
        # ──────────────────────────────────────────────────────────────────────
        # attention_scores @ value:
        #   (batch, h, seq_len, seq_len) @ (batch, h, seq_len, d_k)
        #   → (batch, h, seq_len, d_k)
        #
        # For each position, output is weighted combination of all value vectors
        # Weights determined by attention_scores
        #
        # Return both:
        # - The attention output (for forward pass)
        # - The attention weights (for visualization, as shown in paper's appendix)
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        """
        Multi-Head Attention forward pass.
        
        Implements: MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
        
        Args:
            q (torch.Tensor): Query source, shape (batch, seq_len, d_model)
            k (torch.Tensor): Key source, shape (batch, seq_len, d_model)
            v (torch.Tensor): Value source, shape (batch, seq_len, d_model)
            mask (torch.Tensor or None): Attention mask
        
        For different attention types (Section 3.2.3):
            - Encoder self-attention: q=k=v (all from encoder)
            - Decoder self-attention: q=k=v (all from decoder)
            - Cross-attention: q from decoder, k=v from encoder
        
        Returns:
            torch.Tensor: Output of shape (batch, seq_len, d_model)
                         Ready for residual connection.
        
        Processing flow:
            1. Linear projections: (batch, seq, d_model) → (batch, seq, d_model)
            2. Reshape for heads: → (batch, h, seq, d_k)
            3. Attention: Each head computes independently
            4. Concat heads: (batch, seq, h*d_k) = (batch, seq, d_model)
            5. Output projection: → (batch, seq, d_model)
        """
        # ──────────────────────────────────────────────────────────────────────
        # Step 1: Linear projections for Q, K, V
        # ──────────────────────────────────────────────────────────────────────
        # Project inputs through learned weight matrices
        # Shape: (batch, seq_len, d_model) → (batch, seq_len, d_model)
        # Example: (32, 100, 512) → (32, 100, 512)
        query = self.w_q(q)  # Q = q @ W^Q
        key = self.w_k(k)    # K = k @ W^K
        value = self.w_v(v)  # V = v @ W^V
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 2: Reshape and transpose for multi-head computation
        # ──────────────────────────────────────────────────────────────────────
        # We need to split d_model into h heads, each with d_k dimensions
        #
        # Reshape: (batch, seq_len, d_model) → (batch, seq_len, h, d_k)
        #          (32, 100, 512) → (32, 100, 8, 64)
        #
        # Transpose: (batch, seq_len, h, d_k) → (batch, h, seq_len, d_k)
        #           (32, 100, 8, 64) → (32, 8, 100, 64)
        #
        # Now each head can process independently:
        # - Batch dimension: different sequences
        # - Head dimension: different attention heads
        # - Seq_len: positions in sequence
        # - d_k: features per head
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)
        # Shape: (batch, h, seq_len, d_k) = (32, 8, 100, 64)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 3: Compute attention for all heads in parallel
        # ──────────────────────────────────────────────────────────────────────
        # The static attention() method handles:
        # - Scaled dot-product: QK^T / √d_k
        # - Masking (if provided)
        # - Softmax
        # - Dropout
        # - Weighted sum of values
        x, self.attention_scores = MultiHeadAttentionBlock.attention(
            query, key, value, mask, self.dropout
        )
        # x shape: (batch, h, seq_len, d_k) = (32, 8, 100, 64)
        # attention_scores stored for visualization (see paper appendix figures)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 4: Concatenate all heads
        # ──────────────────────────────────────────────────────────────────────
        # Transpose: (batch, h, seq_len, d_k) → (batch, seq_len, h, d_k)
        #           (32, 8, 100, 64) → (32, 100, 8, 64)
        #
        # contiguous(): Ensures memory layout is contiguous for view()
        # Transpose creates a non-contiguous tensor; view() requires contiguous memory
        #
        # view(): (batch, seq_len, h, d_k) → (batch, seq_len, h*d_k)
        #        (32, 100, 8, 64) → (32, 100, 512)
        #
        # This concatenates all head outputs: Concat(head_1, ..., head_h)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)
        # Shape: (batch, seq_len, d_model) = (32, 100, 512)
        
        # ──────────────────────────────────────────────────────────────────────
        # Step 5: Final linear projection
        # ──────────────────────────────────────────────────────────────────────
        # Apply output projection W^O: (batch, seq_len, d_model) → (batch, seq_len, d_model)
        # This combines information from all heads
        # Paper: "These are concatenated and once again projected"
        return self.w_o(x)


# ==============================================================================
# ENCODER BLOCK
# ==============================================================================
# Paper Reference: Section 3.1 - "Encoder and Decoder Stacks"
#
# Quote from paper:
# "The encoder is composed of a stack of N = 6 identical layers. Each layer 
# has two sub-layers. The first is a multi-head self-attention mechanism, 
# and the second is a simple, position-wise fully connected feed-forward 
# network."
#
# Each encoder layer:
#   1. Multi-Head Self-Attention
#      - Q, K, V all come from the same source (previous layer output)
#      - Each position can attend to ALL positions in the sequence
#      - No masking needed (full bidirectional context)
#
#   2. Position-wise Feed-Forward Network
#      - Applied to each position independently
#      - Same parameters for all positions (like 1x1 convolution)
#
# Both sub-layers have:
#   - Residual connection: output = x + Sublayer(x)
#   - Layer normalization
#
# Paper quote on residual connections:
# "To facilitate these residual connections, all sub-layers in the model, 
# as well as the embedding layers, produce outputs of dimension d_model = 512."
# ==============================================================================
class EncoderBlock(nn.Module):
    """
    Single Encoder Layer as described in Section 3.1.
    
    One of N=6 identical layers in the encoder stack.
    
    Structure:
        Input
          ↓
        ┌─────────────────────────┐
        │ Multi-Head Self-Attn    │ ← All positions attend to all positions
        │   + Add & Norm          │
        └─────────────────────────┘
          ↓
        ┌─────────────────────────┐
        │ Feed-Forward Network    │ ← Applied position-wise
        │   + Add & Norm          │
        └─────────────────────────┘
          ↓
        Output (to next layer or decoder)
    
    Attributes:
        self_attention_block: Multi-head self-attention mechanism
        feed_forward_block: Position-wise feed-forward network
        residual_connections: List of two residual connection wrappers
    """

    def __init__(
        self, 
        features: int, 
        self_attention_block: MultiHeadAttentionBlock, 
        feed_forward_block: FeedForwardBlock, 
        dropout: float
    ) -> None:
        """
        Initialize encoder block.
        
        Args:
            features (int): Feature dimension (d_model = 512)
            self_attention_block: Pre-constructed attention module
            feed_forward_block: Pre-constructed FFN module
            dropout (float): Dropout rate (0.1)
        """
        super().__init__()
        
        # Multi-head self-attention sub-layer
        # In self-attention: Q = K = V (all from same source)
        self.self_attention_block = self_attention_block
        
        # Position-wise feed-forward sub-layer
        self.feed_forward_block = feed_forward_block
        
        # Two residual connections (one for each sub-layer)
        # Each wraps its sub-layer with: LayerNorm → Sublayer → Dropout → Add
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) 
            for _ in range(2)
        ])

    def forward(self, x, src_mask):
        """
        Forward pass through encoder block.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, d_model)
                             Either from embeddings (first layer) or
                             previous encoder layer.
            src_mask (torch.Tensor): Source mask for padding tokens.
                                    Shape: (batch, 1, 1, seq_len)
                                    0 = masked (padding), 1 = valid token
        
        Returns:
            torch.Tensor: Output of shape (batch, seq_len, d_model)
                         Ready for next encoder layer or decoder.
        
        Note: The lambda wrapper is used because self-attention needs
        Q, K, V to all be the same (x), but ResidualConnection expects
        a single-argument callable.
        """
        # ──────────────────────────────────────────────────────────────────────
        # Sub-layer 1: Multi-Head Self-Attention
        # ──────────────────────────────────────────────────────────────────────
        # In encoder self-attention, Q=K=V=x (all from same source)
        # Paper Section 3.2.3: "In a self-attention layer all of the keys, 
        # values and queries come from the same place"
        #
        # Lambda creates a callable that passes x as Q, K, V with mask
        # ResidualConnection handles: LayerNorm → Attention → Dropout → Add
        x = self.residual_connections[0](
            x, 
            lambda x: self.self_attention_block(x, x, x, src_mask)
        )
        
        # ──────────────────────────────────────────────────────────────────────
        # Sub-layer 2: Position-wise Feed-Forward
        # ──────────────────────────────────────────────────────────────────────
        # FFN is a simple callable, no special wrapping needed
        # ResidualConnection handles: LayerNorm → FFN → Dropout → Add
        x = self.residual_connections[1](x, self.feed_forward_block)
        
        return x


# ==============================================================================
# ENCODER
# ==============================================================================
# Paper Reference: Section 3.1 - "Encoder"
#
# Quote: "The encoder is composed of a stack of N = 6 identical layers."
#
# The encoder processes the entire input sequence at once (parallelizable!)
# and produces a representation that captures contextual information from
# all positions. This representation is then used by the decoder's
# cross-attention mechanism.
#
# Key insight: Unlike RNNs which process sequentially, the encoder can
# process all positions in parallel. This is why Transformers train faster.
# ==============================================================================
class Encoder(nn.Module):
    """
    Complete Encoder Stack as described in Section 3.1.
    
    Stacks N=6 identical encoder layers, each with:
    - Multi-head self-attention (full bidirectional context)
    - Position-wise feed-forward network
    
    A final layer normalization is applied after the stack.
    
    Attributes:
        layers (nn.ModuleList): List of N encoder blocks
        norm (LayerNormalization): Final layer normalization
    """

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        """
        Initialize encoder.
        
        Args:
            features (int): Feature dimension (d_model = 512)
            layers (nn.ModuleList): List of N encoder blocks
        """
        super().__init__()
        self.layers = layers
        
        # Final layer normalization
        # This is the Pre-LN variant where we need a final norm
        # (In Post-LN, the final sublayer already ends with LayerNorm)
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        """
        Forward pass through all encoder layers.
        
        Args:
            x (torch.Tensor): Input embeddings with positional encoding.
                             Shape: (batch, seq_len, d_model)
            mask (torch.Tensor): Source padding mask.
                                Shape: (batch, 1, 1, seq_len)
        
        Returns:
            torch.Tensor: Encoder output of shape (batch, seq_len, d_model)
                         This becomes K and V for decoder cross-attention.
        
        The output contains contextualized representations:
        - Each position has "seen" all other positions through attention
        - Rich semantic information captured through 6 layers of processing
        """
        # Pass through each encoder layer sequentially
        # Each layer refines the representation
        for layer in self.layers:
            x = layer(x, mask)
        
        # Final layer normalization
        return self.norm(x)


# ==============================================================================
# DECODER BLOCK
# ==============================================================================
# Paper Reference: Section 3.1 - "Decoder"
#
# Quote from paper:
# "The decoder is also composed of a stack of N = 6 identical layers. 
# In addition to the two sub-layers in each encoder layer, the decoder 
# inserts a third sub-layer, which performs multi-head attention over 
# the output of the encoder stack."
#
# Each decoder layer has THREE sub-layers:
#
# 1. MASKED Multi-Head Self-Attention
#    - Q, K, V all from decoder (previous layer output)
#    - MASKED: Can only attend to previous positions (not future!)
#    - This preserves auto-regressive property (predict next token)
#    - Paper: "prevent positions from attending to subsequent positions"
#
# 2. Multi-Head Cross-Attention (Encoder-Decoder Attention)
#    - Q from decoder, K and V from encoder output
#    - Allows decoder to "look at" the entire input sequence
#    - Paper: "allows every position in the decoder to attend over 
#      all positions in the input sequence"
#
# 3. Position-wise Feed-Forward Network
#    - Same as encoder FFN
#
# Why masked self-attention?
# - During training, we process the entire target sequence at once
# - But at each position, we should only use information from past positions
# - Otherwise, the model would "cheat" by seeing future tokens
# - This masking is implemented via the causal mask (lower triangular)
# ==============================================================================
class DecoderBlock(nn.Module):
    """
    Single Decoder Layer as described in Section 3.1.
    
    One of N=6 identical layers in the decoder stack.
    Has three sub-layers (compared to encoder's two).
    
    Structure:
        Input (from previous decoder layer or embeddings)
          ↓
        ┌─────────────────────────────────┐
        │ MASKED Multi-Head Self-Attn     │ ← Only attend to past positions
        │   + Add & Norm                  │
        └─────────────────────────────────┘
          ↓
        ┌─────────────────────────────────┐
        │ Multi-Head Cross-Attention      │ ← Q from decoder, K,V from encoder
        │   + Add & Norm                  │
        └─────────────────────────────────┘
          ↓
        ┌─────────────────────────────────┐
        │ Feed-Forward Network            │
        │   + Add & Norm                  │
        └─────────────────────────────────┘
          ↓
        Output (to next layer or projection)
    
    Attributes:
        self_attention_block: Masked multi-head self-attention
        cross_attention_block: Encoder-decoder cross-attention
        feed_forward_block: Position-wise feed-forward network
        residual_connections: List of three residual connection wrappers
    """

    def __init__(
        self, 
        features: int, 
        self_attention_block: MultiHeadAttentionBlock, 
        cross_attention_block: MultiHeadAttentionBlock, 
        feed_forward_block: FeedForwardBlock, 
        dropout: float
    ) -> None:
        """
        Initialize decoder block.
        
        Args:
            features (int): Feature dimension (d_model = 512)
            self_attention_block: Pre-constructed attention for self-attention
            cross_attention_block: Pre-constructed attention for cross-attention
            feed_forward_block: Pre-constructed FFN module
            dropout (float): Dropout rate (0.1)
        """
        super().__init__()
        
        # Sub-layer 1: Masked self-attention
        # Uses causal mask to prevent attending to future positions
        self.self_attention_block = self_attention_block
        
        # Sub-layer 2: Cross-attention (encoder-decoder attention)
        # Q from decoder, K and V from encoder
        self.cross_attention_block = cross_attention_block
        
        # Sub-layer 3: Position-wise feed-forward
        self.feed_forward_block = feed_forward_block
        
        # Three residual connections (one for each sub-layer)
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) 
            for _ in range(3)
        ])

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        Forward pass through decoder block.
        
        Args:
            x (torch.Tensor): Decoder input of shape (batch, tgt_seq_len, d_model)
                             From embeddings (first layer) or previous decoder layer.
            encoder_output (torch.Tensor): Encoder output of shape 
                                          (batch, src_seq_len, d_model)
                                          Used as K and V in cross-attention.
            src_mask (torch.Tensor): Source padding mask.
                                    Shape: (batch, 1, 1, src_seq_len)
                                    Used in cross-attention.
            tgt_mask (torch.Tensor): Target causal + padding mask.
                                    Shape: (batch, 1, tgt_seq_len, tgt_seq_len)
                                    Causal mask prevents looking at future positions.
        
        Returns:
            torch.Tensor: Output of shape (batch, tgt_seq_len, d_model)
        """
        # ──────────────────────────────────────────────────────────────────────
        # Sub-layer 1: Masked Self-Attention
        # ──────────────────────────────────────────────────────────────────────
        # Q=K=V=x (decoder attends to itself)
        # tgt_mask includes causal mask (lower triangular) to prevent
        # attending to future positions
        #
        # Paper: "prevent positions from attending to subsequent positions"
        x = self.residual_connections[0](
            x, 
            lambda x: self.self_attention_block(x, x, x, tgt_mask)
        )
        
        # ──────────────────────────────────────────────────────────────────────
        # Sub-layer 2: Cross-Attention (Encoder-Decoder Attention)
        # ──────────────────────────────────────────────────────────────────────
        # Q from decoder (x), K and V from encoder (encoder_output)
        # This is how the decoder "looks at" the source sequence
        #
        # Paper Section 3.2.3: "the queries come from the previous decoder layer,
        # and the memory keys and values come from the output of the encoder"
        #
        # src_mask ensures we don't attend to padding tokens in source
        x = self.residual_connections[1](
            x, 
            lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask)
        )
        
        # ──────────────────────────────────────────────────────────────────────
        # Sub-layer 3: Position-wise Feed-Forward
        # ──────────────────────────────────────────────────────────────────────
        x = self.residual_connections[2](x, self.feed_forward_block)
        
        return x


# ==============================================================================
# DECODER
# ==============================================================================
# Paper Reference: Section 3.1 - "Decoder"
#
# The decoder generates the output sequence one token at a time (during inference)
# but can process in parallel during training (teacher forcing).
#
# Key difference from encoder:
# - Masked self-attention (causal, auto-regressive)
# - Cross-attention to encoder output
# ==============================================================================
class Decoder(nn.Module):
    """
    Complete Decoder Stack as described in Section 3.1.
    
    Stacks N=6 identical decoder layers, each with:
    - Masked multi-head self-attention (causal)
    - Multi-head cross-attention to encoder
    - Position-wise feed-forward network
    
    Attributes:
        layers (nn.ModuleList): List of N decoder blocks
        norm (LayerNormalization): Final layer normalization
    """

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        """
        Initialize decoder.
        
        Args:
            features (int): Feature dimension (d_model = 512)
            layers (nn.ModuleList): List of N decoder blocks
        """
        super().__init__()
        self.layers = layers
        
        # Final layer normalization (Pre-LN variant needs this)
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        Forward pass through all decoder layers.
        
        Args:
            x (torch.Tensor): Target embeddings with positional encoding.
                             Shape: (batch, tgt_seq_len, d_model)
            encoder_output (torch.Tensor): Encoder output.
                                          Shape: (batch, src_seq_len, d_model)
            src_mask (torch.Tensor): Source padding mask.
            tgt_mask (torch.Tensor): Target causal + padding mask.
        
        Returns:
            torch.Tensor: Decoder output of shape (batch, tgt_seq_len, d_model)
                         Ready for projection to vocabulary.
        """
        # Pass through each decoder layer
        # Each layer refines the output representation
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        # Final layer normalization
        return self.norm(x)


# ==============================================================================
# PROJECTION LAYER (OUTPUT LAYER)
# ==============================================================================
# Paper Reference: Section 3.4 - "Embeddings and Softmax"
#
# Quote from paper:
# "We also use the usual learned linear transformation and softmax function 
# to convert the decoder output to predicted next-token probabilities."
#
# This layer projects from d_model dimensions to vocab_size dimensions,
# giving logits that can be converted to probabilities via softmax.
#
# The paper mentions weight sharing:
# "In our model, we share the same weight matrix between the two embedding 
# layers and the pre-softmax linear transformation"
# (This is not implemented here but can save significant parameters)
# ==============================================================================
class ProjectionLayer(nn.Module):
    """
    Output Projection Layer (Linear + Softmax) as described in Section 3.4.
    
    Projects decoder output to vocabulary size for next-token prediction.
    The softmax is typically handled by the loss function (CrossEntropyLoss)
    for numerical stability.
    
    Attributes:
        proj (nn.Linear): Linear projection (d_model → vocab_size)
    """

    def __init__(self, d_model, vocab_size) -> None:
        """
        Initialize projection layer.
        
        Args:
            d_model (int): Model dimension (512)
            vocab_size (int): Target vocabulary size
        """
        super().__init__()
        
        # Linear projection to vocabulary size
        # Weight shape: (vocab_size, d_model) e.g., (37000, 512)
        # Paper suggests sharing this with embedding weights
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x) -> None:
        """
        Project to vocabulary logits.
        
        Args:
            x (torch.Tensor): Decoder output of shape (batch, seq_len, d_model)
        
        Returns:
            torch.Tensor: Logits of shape (batch, seq_len, vocab_size)
                         Apply softmax to get probabilities.
                         
        Note: Return type annotation says None but actually returns tensor.
        Softmax is typically applied in loss function for numerical stability.
        """
        # Project to vocabulary size
        # (batch, seq_len, d_model) → (batch, seq_len, vocab_size)
        # (32, 100, 512) → (32, 100, 37000)
        return self.proj(x)


# ==============================================================================
# COMPLETE TRANSFORMER MODEL
# ==============================================================================
# Paper Reference: Figure 1 - "The Transformer - model architecture"
#
# This class combines all components into the complete Transformer model.
#
# Architecture flow:
#   Source: tokens → embedding → + positional encoding → encoder stack → encoder_output
#   Target: tokens → embedding → + positional encoding → decoder stack(with encoder_output) 
#           → projection → logits → softmax → probabilities
#
# During inference (generation):
#   1. Encode entire source sequence once
#   2. Auto-regressively decode:
#      - Start with <SOS> token
#      - Generate one token at a time
#      - Feed generated token back as input
#      - Continue until <EOS> or max length
# ==============================================================================
class Transformer(nn.Module):
    """
    Complete Transformer Model as described in "Attention Is All You Need".
    
    Combines encoder and decoder with embeddings, positional encodings,
    and output projection layer.
    
    For sequence-to-sequence tasks like translation:
    - Encoder processes source sequence (e.g., English)
    - Decoder generates target sequence (e.g., German)
    
    Attributes:
        encoder: Complete encoder stack
        decoder: Complete decoder stack
        src_embed: Source embedding layer
        tgt_embed: Target embedding layer
        src_pos: Source positional encoding
        tgt_pos: Target positional encoding
        projection_layer: Output projection to vocabulary
    """

    def __init__(
        self, 
        encoder: Encoder, 
        decoder: Decoder, 
        src_embed: InputEmbeddings, 
        tgt_embed: InputEmbeddings, 
        src_pos: PositionalEncoding, 
        tgt_pos: PositionalEncoding, 
        projection_layer: ProjectionLayer
    ) -> None:
        """
        Initialize the complete Transformer.
        
        All components are pre-constructed and passed in, allowing
        flexibility in configuration (different vocab sizes, etc.)
        
        Args:
            encoder: Encoder stack
            decoder: Decoder stack
            src_embed: Source language embedding
            tgt_embed: Target language embedding
            src_pos: Source positional encoding
            tgt_pos: Target positional encoding
            projection_layer: Output projection layer
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        """
        Encode the source sequence.
        
        Called once per source sequence. Output is reused for all decoding steps.
        
        Args:
            src (torch.Tensor): Source token indices, shape (batch, src_seq_len)
            src_mask (torch.Tensor): Source padding mask
        
        Returns:
            torch.Tensor: Encoder output, shape (batch, src_seq_len, d_model)
                         Used as K and V for decoder cross-attention.
        
        Processing:
            1. Embedding: token indices → vectors (with √d_model scaling)
            2. Positional encoding: add position information
            3. Encoder stack: 6 layers of self-attention + FFN
        """
        # Embed source tokens and add positional encoding
        src = self.src_embed(src)  # (batch, src_seq_len, d_model)
        src = self.src_pos(src)    # Add positional encoding + dropout
        
        # Pass through encoder stack
        return self.encoder(src, src_mask)

    def decode(
        self, 
        encoder_output: torch.Tensor, 
        src_mask: torch.Tensor, 
        tgt: torch.Tensor, 
        tgt_mask: torch.Tensor
    ):
        """
        Decode the target sequence given encoder output.
        
        During training: Process entire target sequence at once (parallel)
        During inference: Process one token at a time (auto-regressive)
        
        Args:
            encoder_output (torch.Tensor): From encode(), shape (batch, src_seq_len, d_model)
            src_mask (torch.Tensor): Source padding mask (for cross-attention)
            tgt (torch.Tensor): Target token indices, shape (batch, tgt_seq_len)
            tgt_mask (torch.Tensor): Target causal + padding mask
        
        Returns:
            torch.Tensor: Decoder output, shape (batch, tgt_seq_len, d_model)
                         Ready for projection to vocabulary.
        
        Processing:
            1. Embedding: token indices → vectors (with √d_model scaling)
            2. Positional encoding: add position information
            3. Decoder stack: 6 layers of masked self-attn + cross-attn + FFN
        """
        # Embed target tokens and add positional encoding
        tgt = self.tgt_embed(tgt)  # (batch, tgt_seq_len, d_model)
        tgt = self.tgt_pos(tgt)    # Add positional encoding + dropout
        
        # Pass through decoder stack
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        """
        Project decoder output to vocabulary logits.
        
        Args:
            x (torch.Tensor): Decoder output, shape (batch, seq_len, d_model)
        
        Returns:
            torch.Tensor: Logits, shape (batch, seq_len, vocab_size)
                         Apply softmax for probabilities.
        """
        return self.projection_layer(x)


# ==============================================================================
# MODEL BUILDER FUNCTION
# ==============================================================================
# This function assembles all components with the paper's default hyperparameters.
#
# Default hyperparameters from Table 3 (base model):
#   - d_model = 512 (embedding/model dimension)
#   - N = 6 (number of encoder/decoder layers)
#   - h = 8 (number of attention heads)
#   - d_k = d_v = 64 (dimension per head = d_model / h)
#   - d_ff = 2048 (feed-forward inner dimension)
#   - P_drop = 0.1 (dropout rate)
#
# The big model (Table 2) uses:
#   - d_model = 1024
#   - h = 16
#   - d_ff = 4096
#   - P_drop = 0.3
# ==============================================================================
def build_transformer(
    src_vocab_size: int, 
    tgt_vocab_size: int, 
    src_seq_len: int, 
    tgt_seq_len: int, 
    d_model: int = 512, 
    N: int = 6, 
    h: int = 8, 
    dropout: float = 0.1, 
    d_ff: int = 2048
) -> Transformer:
    """
    Build a complete Transformer model with specified hyperparameters.
    
    Assembles all components according to the paper's architecture:
    - Embedding layers with √d_model scaling
    - Sinusoidal positional encodings
    - N encoder layers (self-attention + FFN)
    - N decoder layers (masked self-attention + cross-attention + FFN)
    - Output projection layer
    
    Also applies Xavier initialization to all parameters with dim > 1.
    
    Args:
        src_vocab_size (int): Source vocabulary size.
                             Paper: ~37000 for EN-DE (byte-pair encoding)
        tgt_vocab_size (int): Target vocabulary size.
                             Paper: ~37000 (shared vocabulary)
        src_seq_len (int): Maximum source sequence length.
                          Paper: 512 (for PE pre-computation)
        tgt_seq_len (int): Maximum target sequence length.
                          Paper: 512
        d_model (int): Model dimension. Default: 512 (base), 1024 (big)
        N (int): Number of encoder/decoder layers. Default: 6
        h (int): Number of attention heads. Default: 8 (base), 16 (big)
        dropout (float): Dropout rate. Default: 0.1 (base), 0.3 (big)
        d_ff (int): Feed-forward inner dimension. Default: 2048 (base), 4096 (big)
    
    Returns:
        Transformer: Initialized Transformer model ready for training.
    
    Example usage:
        model = build_transformer(
            src_vocab_size=37000,
            tgt_vocab_size=37000,
            src_seq_len=512,
            tgt_seq_len=512
        )
        # Total params: ~65 million (base model)
    """
    # ──────────────────────────────────────────────────────────────────────────
    # Create Embedding Layers
    # ──────────────────────────────────────────────────────────────────────────
    # Separate embeddings for source and target (could share if same vocabulary)
    # Paper Section 3.4: "learned embeddings to convert input/output tokens"
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

    # ──────────────────────────────────────────────────────────────────────────
    # Create Positional Encoding Layers
    # ──────────────────────────────────────────────────────────────────────────
    # Pre-compute sinusoidal encodings up to max sequence length
    # Paper Section 3.5: "sine and cosine functions of different frequencies"
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Create Encoder Stack (N = 6 layers)
    # ──────────────────────────────────────────────────────────────────────────
    # Paper: "The encoder is composed of a stack of N = 6 identical layers"
    encoder_blocks = []
    for _ in range(N):
        # Each encoder layer has:
        # 1. Multi-head self-attention
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        # 2. Position-wise feed-forward network
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        # Wrapped with residual connections and layer normalization
        encoder_block = EncoderBlock(
            d_model, 
            encoder_self_attention_block, 
            feed_forward_block, 
            dropout
        )
        encoder_blocks.append(encoder_block)

    # ──────────────────────────────────────────────────────────────────────────
    # Create Decoder Stack (N = 6 layers)
    # ──────────────────────────────────────────────────────────────────────────
    # Paper: "The decoder is also composed of a stack of N = 6 identical layers"
    decoder_blocks = []
    for _ in range(N):
        # Each decoder layer has:
        # 1. Masked multi-head self-attention
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        # 2. Multi-head cross-attention (encoder-decoder attention)
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        # 3. Position-wise feed-forward network
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        # Wrapped with residual connections and layer normalization
        decoder_block = DecoderBlock(
            d_model, 
            decoder_self_attention_block, 
            decoder_cross_attention_block, 
            feed_forward_block, 
            dropout
        )
        decoder_blocks.append(decoder_block)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Create Complete Encoder and Decoder
    # ──────────────────────────────────────────────────────────────────────────
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))
    
    # ──────────────────────────────────────────────────────────────────────────
    # Create Output Projection Layer
    # ──────────────────────────────────────────────────────────────────────────
    # Paper Section 3.4: "learned linear transformation and softmax function"
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Assemble Complete Transformer
    # ──────────────────────────────────────────────────────────────────────────
    transformer = Transformer(
        encoder, 
        decoder, 
        src_embed, 
        tgt_embed, 
        src_pos, 
        tgt_pos, 
        projection_layer
    )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Initialize Parameters with Xavier/Glorot Uniform
    # ──────────────────────────────────────────────────────────────────────────
    # Xavier initialization maintains variance through layers
    # Helps with gradient flow in deep networks
    # Only applied to parameters with dim > 1 (matrices, not biases)
    #
    # Formula: weights ~ U(-√(6/(fan_in + fan_out)), √(6/(fan_in + fan_out)))
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer


# ==============================================================================
# VERIFICATION AND USAGE EXAMPLE
# ==============================================================================
if __name__ == "__main__":
    """
    Quick verification that the model builds correctly.
    
    Expected parameter count for base model (d_model=512, N=6, h=8):
    - Embedding: 2 × vocab_size × 512
    - Encoder: 6 × (4×512×512 + 2×512×2048 + 2×512×2) ≈ 25M
    - Decoder: 6 × (6×512×512 + 2×512×2048 + 3×512×2) ≈ 38M
    - Projection: 512 × vocab_size
    
    Total for vocab_size=37000: ~65 million parameters (as in paper Table 3)
    """
    
    # Build model with paper's default hyperparameters
    model = build_transformer(
        src_vocab_size=10000,   # Smaller vocab for testing
        tgt_vocab_size=10000,
        src_seq_len=512,
        tgt_seq_len=512,
        d_model=512,           # Base model dimension
        N=6,                   # 6 encoder/decoder layers
        h=8,                   # 8 attention heads
        dropout=0.1,           # 10% dropout
        d_ff=2048              # FFN inner dimension
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("=" * 60)
    print("TRANSFORMER MODEL SUMMARY")
    print("=" * 60)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model dimension:      512")
    print(f"Attention heads:      8")
    print(f"Encoder layers:       6")
    print(f"Decoder layers:       6")
    print(f"FFN dimension:        2048")
    print("=" * 60)
    
    # Test forward pass
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    
    # Dummy inputs
    src = torch.randint(0, 10000, (batch_size, src_seq_len))
    tgt = torch.randint(0, 10000, (batch_size, tgt_seq_len))
    
    # Dummy masks (all ones = no masking for simplicity)
    src_mask = torch.ones(batch_size, 1, 1, src_seq_len)
    tgt_mask = torch.ones(batch_size, 1, tgt_seq_len, tgt_seq_len)
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        encoder_output = model.encode(src, src_mask)
        decoder_output = model.decode(encoder_output, src_mask, tgt, tgt_mask)
        logits = model.project(decoder_output)
    
    print(f"\nForward pass successful!")
    print(f"Input shapes:  src={src.shape}, tgt={tgt.shape}")
    print(f"Output shape:  logits={logits.shape}")
    print(f"Expected:      (batch={batch_size}, tgt_seq={tgt_seq_len}, vocab=10000)")
