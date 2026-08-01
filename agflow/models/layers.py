"""
Layers for AGFlow's Sequential Denoising Transformer (SDT).
============================================================

Implements:
  1. PatchEmbed       - Image-to-token embedding
  2. AdaLN            - Adaptive LayerNorm for flow-time conditioning
  3. RotaryPositionalEncoding (RoPE) - Smooth temporal encoding
  4. MultiHeadAttention (with learned time bias) - Self + cross-attention
  5. TransformerBlock - Combined attention + MLP with AdaLN gating
  6. DateEncoder      - Absolute + query-relative date embedding
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────
# 1. Patch Embedding: Image → 2D grid of tokens
# ─────────────────────────────────────────────────────────────────
class PatchEmbed(nn.Module):
    """Convert image into flat patch tokens with linear projection.
    
    Input:  (B, C, H, W) image
    Output: (B, N, M)    tokens, where N = (H/px)×(W/py), M = embed_dim
    """
    def __init__(self, in_channels, patch_size, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.patch_size = patch_size

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)                      # (B, M, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)      # (B, N, M)
        return x


# ─────────────────────────────────────────────────────────────────
# 2. Adaptive LayerNorm (AdaLN) — flow-time conditioning
# ─────────────────────────────────────────────────────────────────
class AdaLN(nn.Module):
    """Adaptive LayerNorm with learned scale γ(c) and shift β(c).
    
    From the paper (Eq. 15):
        AdaLN(X; c) = (1 + γ(c)) ⊙ LN(X) + β(c)
        X ← X + g(c) ⊙ f(AdaLN(X; c))
    
    Here c is the flow-time embedding produced by ψ(τ).
    """
    def __init__(self, hidden_dim, cond_dim=None):
        super().__init__()
        if cond_dim is None:
            cond_dim = hidden_dim
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # Project condition → scale, shift, gate
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 3),
        )

    def forward(self, x, c):
        # x: (B, N, M)  or (B*T, N, M)
        # c: (B, M)     flow-time conditioning
        gamma, beta, gate = self.mlp(c).chunk(3, dim=-1)
        # Add dimensions for token dimension
        gamma = gamma.unsqueeze(1)   # (B, 1, M)
        beta = beta.unsqueeze(1)     # (B, 1, M)
        gate = gate.unsqueeze(1)     # (B, 1, M)
        # Apply adaptive norm
        x_norm = self.norm(x)
        x_ada = (1 + gamma) * x_norm + beta
        # Gate the sublayer output
        return gate * x_ada


# ─────────────────────────────────────────────────────────────────
# 3. Rotary Positional Encoding (RoPE) for temporal positions
# ─────────────────────────────────────────────────────────────────
class RotaryPositionalEncoding(nn.Module):
    """Rotary Positional Encoding for temporal attention.
    
    Applies rotation to Q and K based on real date values (day numbers),
    giving smooth continuous phase shifts for irregular sampling.
    """
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, q, k, time_positions):
        """Apply rotary encoding to Q and K using time positions.
        
        Args:
            q, k: (B, num_heads, T, head_dim)  or flattened
            time_positions: (T,) or (B, T) day values
        """
        # time_positions: (T,) → expand for rotary
        if time_positions.dim() == 1:
            time_positions = time_positions.unsqueeze(0)  # (1, T)
        
        # Compute sin/cos for each position
        t = time_positions.unsqueeze(-1) * self.inv_freq  # (B, T, d/2)
        cos = t.cos().repeat(1, 1, 2)                     # (B, T, d)
        sin = t.sin().repeat(1, 1, 2)                     # (B, T, d)

        def rotate(x):
            # x: (B, nh, T, d) or (...)
            x_rot = x.clone()
            x1, x2 = x[..., ::2], x[..., 1::2]
            x_rot[..., ::2] = x1 * cos.unsqueeze(1) - x2 * sin.unsqueeze(1)
            x_rot[..., 1::2] = x1 * sin.unsqueeze(1) + x2 * cos.unsqueeze(1)
            return x_rot

        return rotate(q), rotate(k)


# ─────────────────────────────────────────────────────────────────
# 4. Multi-Head Attention with Learned Time Bias
# ─────────────────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """Multi-head self-attention or cross-attention with optional time bias.
    
    Supports:
      - Self-attention (same Q, K, V source)
      - Cross-attention (Q from optical, K,V from SAR)
      - Learned time bias B_Δd (for temporal alignment)
      - RoPE for continuous temporal positions
    
    From the paper (Eq. 18, 19):
        Attn(Q, K, V) = softmax(QK^T/√d_h + B_Δd) V
    """
    def __init__(self, hidden_dim, num_heads, dropout=0.0, use_rope=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv_proj = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Rotary positional encoding for temporal positions
        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryPositionalEncoding(self.head_dim)
        
        # Learned day-difference bias buckets
        self.time_bias_buckets = 128  # Number of day-difference buckets
        self.time_bias = nn.Embedding(self.time_bias_buckets, num_heads)

    def _day_diff_to_bucket(self, day_diff):
        """Map day differences to discrete buckets (Eq. 20).
        
        ρ(Δd) maps day differences to [0, B-1] where B = num_buckets.
        Uses log-spacing for small differences and linear for large.
        """
        # day_diff: (T_opt, T_sar) integer day differences
        day_diff = day_diff.abs().long()
        # Log-spaced buckets for small values
        log_buckets = torch.logspace(0, math.log(365), self.time_bias_buckets // 2,
                                     base=math.e, device=day_diff.device).long()
        buckets = torch.zeros_like(day_diff)
        for b in range(self.time_bias_buckets // 2):
            mask = (day_diff >= log_buckets[b].item())
            buckets[mask] = b
        # Cap at max bucket
        buckets = buckets.clamp(0, self.time_bias_buckets - 1)
        return buckets

    def forward(self, query, key=None, value=None, mask=None,
                time_diffs=None, time_positions_q=None, time_positions_k=None):
        """Forward pass with optional cross-attention and time bias.
        
        Args:
            query: (B, T_q, N, M) or (B, T_q*N, M)
            key:   (B, T_k, N, M) or None (self-attention)
            value: (B, T_k, N, M) or None
            mask:  attention mask or None
            time_diffs: (T_q, T_k) day differences for learned bias
            time_positions_q: (T_q,) or (B, T_q) for RoPE
            time_positions_k: (T_k,) or (B, T_k) for RoPE
        """
        if key is None:
            key = value = query
        
        # Determine shape
        B, L_q, D = query.shape
        L_k = key.shape[1]
        
        # Project Q, K, V
        qkv = self.qkv_proj(query).reshape(B, L_q, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, nh, L_q, d)
        k = self.qkv_proj(key).reshape(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.qkv_proj(value).reshape(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE if temporal positions provided
        if self.use_rope and time_positions_q is not None:
            q, k = self.rope(q, k, time_positions_q)
        
        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, nh, L_q, L_k)
        
        # Add learned time bias (Eq. 18, 19)
        if time_diffs is not None:
            buckets = self._day_diff_to_bucket(time_diffs)  # (T_q, T_k)
            bias = self.time_bias(buckets).permute(2, 0, 1)  # (nh, T_q, T_k)
            bias = bias.unsqueeze(0)  # (1, nh, T_q, T_k)
            attn = attn + bias
        
        # Apply mask
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        # Softmax + dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Output
        out = (attn @ v).transpose(1, 2).reshape(B, L_q, -1)
        out = self.out_proj(out)
        return out


# ─────────────────────────────────────────────────────────────────
# 5. Transformer Block (Attention + MLP with AdaLN)
# ─────────────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """Single transformer block with AdaLN conditioning.
    
    Architecture (per the paper):
        1. Self-Attention (temporal + spatial) with AdaLN
        2. Cross-Attention (SAR → optical) with AdaLN
        3. MLP (Feed-Forward) with AdaLN
    """
    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0, dropout=0.0,
                 use_rope=False, use_time_bias=True):
        super().__init__()
        
        # Self-attention sublayer
        self.norm1 = AdaLN(hidden_dim)
        self.self_attn = MultiHeadAttention(
            hidden_dim, num_heads, dropout, use_rope
        )
        
        # Cross-attention sublayer (SAR → optical)
        self.norm2 = AdaLN(hidden_dim)
        self.cross_attn = MultiHeadAttention(
            hidden_dim, num_heads, dropout, use_rope=False
        )
        
        # MLP sublayer
        self.norm3 = AdaLN(hidden_dim)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )
        
        self.use_time_bias = use_time_bias

    def forward(self, x, c, sar_tokens=None, 
                time_diffs_self=None, time_diffs_cross=None,
                time_positions=None):
        """Forward pass through one transformer block.
        
        Args:
            x: (B, T*N, M) optical tokens
            c: (B, M) flow-time condition
            sar_tokens: (B, Ts*N, M) SAR tokens or None
            time_diffs_self: internal optical day diffs
            time_diffs_cross: cross-sensor day diffs (optical-optical)
            time_positions: day positions for RoPE
        """
        # Self-attention
        x_ada = self.norm1(x, c)
        x_self = self.self_attn(
            x_ada, x_ada, x_ada,
            time_diffs=time_diffs_self if self.use_time_bias else None,
            time_positions_q=time_positions,
            time_positions_k=time_positions,
        )
        x = x + x_self
        
        # Cross-attention (SAR → optical)
        if sar_tokens is not None:
            x_ada = self.norm2(x, c)
            x_cross = self.cross_attn(
                x_ada, sar_tokens, sar_tokens,
                time_diffs=time_diffs_cross if self.use_time_bias else None,
            )
            x = x + x_cross
        
        # MLP
        x_ada = self.norm3(x, c)
        x_mlp = self.mlp(x_ada)
        x = x + x_mlp
        
        return x


# ─────────────────────────────────────────────────────────────────
# 6. Date Encoder — Absolute + Query-Relative embeddings
# ─────────────────────────────────────────────────────────────────
class DateEncoder(nn.Module):
    """Encodes acquisition dates into learned embeddings (Eq. 12, 13).
    
    e_abs_i = φ(d_i)      — absolute date encoding
    e_delta_i = φ(d_i-d_q) — relative-to-query encoding
    e_i = λ_abs·e_abs_i + λ_delta·e_delta_i
    
    The date encoder φ(·) uses sinusoidal + learnable MLP.
    """
    def __init__(self, embed_dim, max_days=365*2):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_days = max_days
        
        # Learnable scalar weights for absolute vs relative
        self.lambda_abs = nn.Parameter(torch.ones(1))
        self.lambda_delta = nn.Parameter(torch.ones(1))
        
        # Date MLP encoder φ(·)
        self.date_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        # Sinusoidal position encoding
        self.register_buffer('freqs', None)

    def _sinusoidal_encoding(self, days):
        """Create sinusoidal encoding for day values.
        
        Uses log-spaced frequencies like standard positional encoding.
        """
        B, T = days.shape
        if self.freqs is None or self.freqs.shape[0] != self.embed_dim:
            freqs = torch.logspace(
                0, math.log10(self.max_days), self.embed_dim // 2,
                device=days.device
            )
            self.freqs = freqs
        
        days = days.unsqueeze(-1)  # (B, T, 1)
        angles = days * self.freqs.unsqueeze(0).unsqueeze(0)  # (B, T, d/2)
        enc = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, T, d)
        return enc

    def forward(self, absolute_days, query_days=None):
        """Encode dates.
        
        Args:
            absolute_days: (T,) or (B, T) absolute day values
            query_days:    scalar or None — query timestamp for Δ encoding
        
        Returns:
            e: (T, M) or (B, T, M) date embeddings
        """
        if absolute_days.dim() == 1:
            absolute_days = absolute_days.unsqueeze(0)
        
        # Absolute date encoding
        abs_enc = self._sinusoidal_encoding(absolute_days)  # (B, T, d)
        e_abs = self.date_mlp(abs_enc)
        
        # Query-relative encoding
        if query_days is not None:
            if torch.is_tensor(query_days):
                if query_days.dim() == 0:
                    query_days = query_days.unsqueeze(0).unsqueeze(0)
                elif query_days.dim() == 1:
                    query_days = query_days.unsqueeze(0)
            delta = absolute_days - query_days  # (B, T)
            delta_enc = self._sinusoidal_encoding(delta)
            e_delta = self.date_mlp(delta_enc)
        else:
            e_delta = 0
        
        # Combine (Eq. 13)
        e = self.lambda_abs * e_abs + self.lambda_delta * e_delta
        return e
