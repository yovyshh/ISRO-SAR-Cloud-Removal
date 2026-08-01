"""
Sequential Denoising Transformer (SDT)
=======================================

The core denoising backbone of AGFlow, parameterizing v_θ(z_τ, τ, cond).

Architecture (from paper):
  1. PatchEmbed layers for S2 optical and S1 SAR inputs
  2. DateEncoder for acquisition timestamps
  3. Spatial position encoding (fixed 2D sine/cosine)
  4. Flow-time conditioning via sinusoidal embedding + MLP → c = ψ(τ)
  5. Stack of TransformerBlocks ×4 with AdaLN
  6. Output projection to predict velocity field v_θ

Input:  z_τ (masked noisy S2), S1 SAR frames, dates, flow-time τ
Output: v_θ(z_τ, τ, cond) — predicted velocity field
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    PatchEmbed, TransformerBlock, DateEncoder, AdaLN,
)


class FlowTimeEmbedding(nn.Module):
    """Sinusoidal flow-time embedding with MLP (ψ(τ) in the paper).
    
    c = ψ(τ) ∈ R^M, where τ ∼ U(0,1) is the flow time.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Sinusoidal embedding
        half_dim = hidden_dim // 2
        self.register_buffer('freqs', torch.logspace(0, 6, half_dim, base=math.e))
        # MLP projection
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, tau):
        """Embed flow time τ.
        
        Args:
            tau: (B,) or (B, 1) continuous flow time in [0, 1]
        Returns:
            c: (B, M) flow-time conditioning vector
        """
        if tau.dim() == 1:
            tau = tau.unsqueeze(-1)
        # Sinusoidal encoding
        angles = tau * self.freqs.unsqueeze(0)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, M)
        if emb.shape[-1] != self.hidden_dim:
            emb = emb[:, :self.hidden_dim]
        # MLP
        c = self.mlp(emb)
        return c


class SpatialPositionEncoding(nn.Module):
    """Fixed 2D sine/cosine spatial position encoding (P in the paper).
    
    Added to all patch tokens: H_i^(0) ← H_i^(0) + P
    Where P ∈ R^(N×M), N = (H/p)×(W/p)
    """
    def __init__(self, embed_dim, grid_size):
        super().__init__()
        # grid_size = H/p (number of patches per spatial dimension)
        pe = self._create_2d_sincos(embed_dim, grid_size)
        self.register_buffer('pe', pe)

    def _create_2d_sincos(self, dim, grid_size):
        """Create 2D sine-cosine positional encoding."""
        assert dim % 2 == 0, "dim must be even"
        # 1D positional encoding
        pe_1d = torch.zeros(grid_size, dim)
        position = torch.arange(0, grid_size, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * 
                           (-math.log(10000.0) / dim))
        pe_1d[:, 0::2] = torch.sin(position * div_term)
        pe_1d[:, 1::2] = torch.cos(position * div_term)
        
        # 2D grid
        pe_2d = torch.zeros(grid_size * grid_size, dim)
        for i in range(grid_size):
            for j in range(grid_size):
                pe_2d[i * grid_size + j, :dim//2] = pe_1d[i, :dim//2]
                pe_2d[i * grid_size + j, dim//2:] = pe_1d[j, dim//2:]
        return pe_2d

    def forward(self):
        """Return position encoding.
        
        Returns: (1, N, M) position encoding
        """
        return self.pe.unsqueeze(0)


class SequentialDenoisingTransformer(nn.Module):
    """The full SDT model (v_θ in the paper).
    
    Parameters:
        s2_channels:  10 (Sentinel-2 spectral bands)
        s1_channels:  3  (VV, VH, VV/VH)
        hidden_dim:   256 (token embedding dimension M)
        depth:        4   (number of transformer blocks)
        num_heads:    4
        patch_size:   4   (4×4 patches)
        mlp_ratio:    4.0
        dropout:      0.0-0.1
        temporal_window: 15 (T, number of frames per window)
        use_rope:     True
        use_time_bias: True
        use_query_relative: True
    
    Forward:
        Forward pass produces v_θ(z_τ, τ, cond) where:
          - z_τ:  masked noisy S2 sequence (B, T, 10, H, W)
          - τ:    flow time (B,)
          - cond: conditioning info (dates, SAR)
        
        During training, we compute MSE loss against target v* = ε - y.
        During inference, we integrate from τ=1 to τ=0 via ODE solver.
    """
    def __init__(self, s2_channels=10, s1_channels=3, hidden_dim=256,
                 depth=4, num_heads=4, patch_size=4, mlp_ratio=4.0,
                 dropout=0.0, temporal_window=15,
                 use_rope=True, use_time_bias=True, use_query_relative=True):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.temporal_window = temporal_window
        self.use_query_relative = use_query_relative
        
        # 1. Patch embedding for S2 optical
        self.s2_patch_embed = PatchEmbed(s2_channels, patch_size, hidden_dim)
        
        # 2. Patch embedding for S1 SAR
        self.s1_patch_embed = PatchEmbed(s1_channels, patch_size, hidden_dim)
        
        # 3. Spatial position encoding (shared for S2 and S1)
        self.spatial_pos_enc = None  # built lazily in forward
        
        # 4. Date encoder
        self.date_encoder = DateEncoder(hidden_dim)
        
        # 5. Flow-time embedding
        self.time_embed = FlowTimeEmbedding(hidden_dim)
        
        # 6. Transformer blocks × depth
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_dim, num_heads, mlp_ratio, dropout,
                use_rope=use_rope, use_time_bias=use_time_bias
            )
            for _ in range(depth)
        ])
        
        # 7. Output projection (velocity field prediction)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, patch_size * patch_size * s2_channels)
        
        # 8. Learned modulation for output (AdaLN-style)
        self.out_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
    
    def _build_position_encoding(self, h, w, device):
        """Build spatial position encoding lazily based on input size."""
        grid_h = h // self.patch_size
        grid_w = w // self.patch_size
        n_patches = grid_h * grid_w
        if (self.spatial_pos_enc is None or 
            self.spatial_pos_enc.pe.shape[0] != n_patches):
            self.spatial_pos_enc = SpatialPositionEncoding(
                self.hidden_dim, grid_h
            ).to(device)
        return self.spatial_pos_enc()
    
    def _compute_day_diffs(self, dates_s2, dates_s1=None):
        """Compute day difference matrices for attention bias (Eq. 20, 21).
        
        For self-attention: Δd_ik = d_i - d_k  (within optical)
        For cross-attention: Δd_ij = d_i - d_j^(s)  (optical ← SAR)
        """
        T = dates_s2.shape[0]
        d1 = dates_s2.unsqueeze(1)  # (T, 1)
        d2 = dates_s2.unsqueeze(0)  # (1, T)
        diff_self = d1 - d2  # (T, T)
        
        diff_cross = None
        if dates_s1 is not None:
            Ts = dates_s1.shape[0]
            d1 = dates_s2.unsqueeze(1)  # (T, 1)
            d2 = dates_s1.unsqueeze(0)  # (1, Ts)
            diff_cross = d1 - d2  # (T, Ts)
        
        return diff_self, diff_cross

    def forward(self, z_tau, tau, s1_frames=None, dates_s2=None, dates_s1=None,
                query_date=None):
        """Forward pass: predict velocity field v_θ.
        
        Args:
            z_tau: masked noisy S2 sequence (B, T, C_s2, H, W)
            tau:   flow time (B,) or (B, 1)
            s1_frames: SAR frames (B, Ts, C_s1, H, W) or None
            dates_s2: optical date vector (T,) day values
            dates_s1: SAR date vector (Ts,) day values
            query_date: scalar day value for query-relative encoding
            
        Returns:
            v_pred: predicted velocity (B, T, C_s2, H, W)
        """
        B, T, C, H, W = z_tau.shape
        device = z_tau.device
        
        # ── Tokenize ───────────────────────────────────────────
        # S2 optical: (B, T, C, H, W) → (B*T, C, H, W) → (B*T, N, M)
        z_flat = z_tau.reshape(B * T, C, H, W)
        h_s2 = self.s2_patch_embed(z_flat)  # (B*T, N, M)
        _, N, M = h_s2.shape
        
        # Add spatial position encoding: H_i ← H_i + P
        pos_enc = self._build_position_encoding(H, W, device)
        h_s2 = h_s2 + pos_enc
        
        # Reshape to (B, T*N, M)
        h_s2 = h_s2.reshape(B, T * N, M)
        
        # ── Date encoding ──────────────────────────────────────
        # e_abs + e_delta added to all patch tokens of each frame
        if dates_s2 is not None:
            # Repeat date embedding for each patch in frame
            e_dates = self.date_encoder(
                dates_s2.unsqueeze(0).expand(B, -1),  # (B, T)
                query_date
            )  # (B, T, M)
            e_dates = e_dates.unsqueeze(2).expand(-1, -1, N, -1)  # (B, T, N, M)
            e_dates = e_dates.reshape(B, T * N, M)  # (B, T*N, M)
            h_s2 = h_s2 + e_dates
        
        # ── SAR tokenization ───────────────────────────────────
        s1_tokens = None
        if s1_frames is not None:
            Ts = s1_frames.shape[1]
            s_flat = s1_frames.reshape(B * Ts, -1, H, W)
            h_s1 = self.s1_patch_embed(s_flat)  # (B*Ts, N, M)
            h_s1 = h_s1 + pos_enc
            s1_tokens = h_s1.reshape(B, Ts * N, M)
            
            # Add SAR date encoding
            if dates_s1 is not None:
                e_sar_dates = self.date_encoder(
                    dates_s1.unsqueeze(0).expand(B, -1),  # (B, Ts)
                    query_date
                )  # (B, Ts, M)
                e_sar_dates = e_sar_dates.unsqueeze(2).expand(-1, -1, N, -1)
                e_sar_dates = e_sar_dates.reshape(B, Ts * N, M)
                s1_tokens = s1_tokens + e_sar_dates
        
        # ── Flow-time conditioning ─────────────────────────────
        c = self.time_embed(tau)  # (B, M)
        
        # ── Day-difference matrices for attention bias ─────────
        diff_self, diff_cross = self._compute_day_diffs(dates_s2, dates_s1)
        
        # Day positions for RoPE (broadcast to all patches)
        time_positions = dates_s2  # (T,) day values
        
        # ── Transformer blocks × 4 ────────────────────────────
        for block in self.blocks:
            h_s2 = block(
                h_s2, c, s1_tokens,
                time_diffs_self=diff_self,
                time_diffs_cross=diff_cross,
                time_positions=time_positions,
            )
        
        # ── Output projection ─────────────────────────────────
        h_s2 = self.norm_out(h_s2)  # (B, T*N, M)
        
        # Scale and shift output using flow-time conditioning
        scale, shift = self.out_mod(c).chunk(2, dim=-1)
        h_s2 = h_s2 * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        
        # Project to pixel-space velocity
        # (B, T*N, M) → (B, T, N, p*p*C) → (B, T, C, H, W)
        v_out = self.output_proj(h_s2)  # (B, T*N, p*p*C)
        v_out = v_out.reshape(B, T, N, self.patch_size, self.patch_size, C)
        v_out = v_out.permute(0, 1, 5, 2, 3, 4)  # (B, T, C, N, p, p)
        
        # Fold patches back into image
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        v_out = v_out.reshape(B, T, C, grid_h, grid_w, self.patch_size, self.patch_size)
        v_out = v_out.permute(0, 1, 2, 3, 5, 4, 6)  # (B, T, C, gh, p, gw, p)
        v_out = v_out.reshape(B, T, C, H, W)
        
        return v_out


# ─────────────────────────────────────────────────────────────────
# Convenience: build model from config dict
# ─────────────────────────────────────────────────────────────────
def build_model(config):
    """Build SDT model from a configuration dictionary."""
    model_config = config['model']
    data_config = config['data']
    
    model = SequentialDenoisingTransformer(
        s2_channels=data_config['bands_s2'],
        s1_channels=data_config['bands_s1'],
        hidden_dim=model_config['hidden_dim'],
        depth=model_config['depth'],
        num_heads=model_config['num_heads'],
        patch_size=model_config['patch_size'],
        mlp_ratio=model_config['mlp_ratio'],
        dropout=model_config.get('dropout', 0.0),
        temporal_window=data_config['temporal_window'],
        use_rope=model_config.get('use_rope', True),
        use_time_bias=model_config.get('use_time_bias', True),
        use_query_relative=model_config.get('use_query_relative', True),
    )
    return model
