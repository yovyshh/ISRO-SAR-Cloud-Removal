import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .config import config


def sinusoidal_timestep_embedding(timesteps, dim):
    """Sinusoidal time embedding from DDPM."""
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class RotaryPositionalEncoding(nn.Module):
    """
    Rotary Positional Encoding (RoPE) for temporal alignment.
    Applies rotation to Q/K based on temporal position.
    """
    def __init__(self, dim, max_seq_len=30):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
        
        # Precompute rotation matrices
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.einsum('i,j->ij', t, inv_freq)  # [max_seq_len, dim//2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, dim]
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def forward(self, x, positions=None):
        """
        x: [B, H, N, D] where N is temporal dimension
        positions: [B, N] temporal positions (day-of-year or index)
        Returns: rotated x
        """
        B, H, N, D = x.shape
        
        if positions is None:
            positions = torch.arange(N, device=x.device).unsqueeze(0).expand(B, N)
        
        # Get cos/sin for positions: [B, N, D]
        cos = self.cos_cached[positions]  # [B, N, D]
        sin = self.sin_cached[positions]  # [B, N, D]
        
        # Reshape for broadcasting: [B, 1, N, D]
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        
        # Rotate: split into pairs and apply rotation
        x1, x2 = x[..., :D//2], x[..., D//2:]
        x_rotated = torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)
        
        return x_rotated


class AdaLayerNorm(nn.Module):
    """
    Adaptive LayerNorm with scale + shift from a conditioning vector (flow time c).
    Used in DiT/AGFlow SDT blocks.  (paper Eq. 14)
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim, elementwise_affine=False)  # no learnable affine
        self.scale_shift = nn.Linear(hidden_dim, hidden_dim * 2)      # predict γ, β

    def forward(self, x, c):
        # x: [B, N, C]  (batch, tokens, channels)
        # c: [B, C]     (conditioning vector)
        gamma, beta = self.scale_shift(c).chunk(2, dim=-1)           # [B, C], [B, C]
        x = self.ln(x)
        return x * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE on temporal dimension."""
    def __init__(self, hidden_dim, num_heads, max_seq_len=30):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        
        # RoPE for temporal encoding
        self.rope = RotaryPositionalEncoding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x, temporal_positions=None):
        # x: [B, N, C]
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, H, N, D]
        
        # Apply RoPE to Q and K for temporal alignment
        q = self.rope(q, temporal_positions)
        k = self.rope(k, temporal_positions)
        
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention with temporal date-difference bias.
    Q from optical, K,V from SAR.
    Implements time-aligned cross-attention (paper §3.5).
    """
    def __init__(self, hidden_dim, num_heads, max_date_diff=365):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.kv = nn.Linear(hidden_dim, hidden_dim * 2)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Learned date-difference bias (paper Eq. 12)
        # Maps date difference to attention bias
        self.date_bias_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_heads)
        )
        self.max_date_diff = max_date_diff

    def forward(self, x_opt, x_sar, dates_opt=None, dates_sar=None):
        """
        x_opt: [B*P, T_opt, C]   (query)
        x_sar: [B*P, T_sar, C]   (key/value)
        dates_opt: [B*P, T_opt]  day-of-year for optical frames
        dates_sar: [B*P, T_sar]  day-of-year for SAR frames
        """
        B, T_opt, C = x_opt.shape
        T_sar = x_sar.shape[1]
        
        Q = self.q(x_opt).reshape(B, T_opt, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        KV = self.kv(x_sar).reshape(B, T_sar, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        K, V = KV.unbind(0)
        
        # Compute base attention scores
        attn = (Q @ K.transpose(-2, -1)) * (self.head_dim ** -0.5)  # [B, H, T_opt, T_sar]
        
        # Add date-difference bias if dates provided
        if dates_opt is not None and dates_sar is not None:
            # Compute date differences: [B*P, T_opt, T_sar]
            date_diff = dates_opt.unsqueeze(-1) - dates_sar.unsqueeze(-2)  # [B*P, T_opt, T_sar]
            date_diff = date_diff.float() / self.max_date_diff  # normalize to [-1, 1]
            
            # Compute bias: [B*P, T_opt, T_sar, H] -> [B*P, H, T_opt, T_sar]
            bias = self.date_bias_mlp(date_diff.unsqueeze(-1))  # [B*P, T_opt, T_sar, H]
            bias = bias.permute(0, 3, 1, 2)  # [B*P, H, T_opt, T_sar]
            
            # Reshape to match attention: [B*P, H, T_opt, T_sar] -> [B, H, T_opt, T_sar]
            # (already correct shape since B*P is flattened B)
            attn = attn + bias
        
        attn = attn.softmax(dim=-1)
        x = (attn @ V).transpose(1, 2).reshape(B, T_opt, C)
        return self.proj(x)


class SDTBlock(nn.Module):
    """
    Sequential Denoising Transformer block (paper §3.3–3.5).
    Contains: spatial self-attn, temporal self-attn with RoPE, SAR cross-attn with date bias, MLP.
    All conditioned on flow time c via AdaLN.

    Supports `gradient_checkpointing` to trade 15 % compute for ~2× VRAM headroom.
    Set via the enclosing transformer's `use_checkpoint` attribute.
    """
    def __init__(self, hidden_dim, num_heads, has_sar=True, max_seq_len=30):
        super().__init__()
        self.has_sar = has_sar
        self.use_checkpoint = False  # set externally

        self.norm1 = AdaLayerNorm(hidden_dim)
        self.spatial_attn = SelfAttention(hidden_dim, num_heads, max_seq_len=max_seq_len)
        self.temporal_attn = SelfAttention(hidden_dim, num_heads, max_seq_len=max_seq_len)

        if has_sar:
            self.norm_sar = AdaLayerNorm(hidden_dim)
            self.sar_cross_attn = CrossAttention(hidden_dim, num_heads)

        self.norm2 = AdaLayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def _forward_impl(self, h, h_sar, c, dates_opt=None, dates_sar=None):
        """
        h:         [B, T, P, C]  optical patch tokens
        h_sar:     [B, Ts, P, C] SAR patch tokens
        c:         [B, C]        flow-time condition
        dates_opt: [B, T]        day-of-year for optical frames
        dates_sar: [B, Ts]       day-of-year for SAR frames
        """
        B, T, P, C = h.shape

        # --- Spatial self-attention (within each frame) ---
        # Reshape: [B*T, P, C]
        h_spatial = h.reshape(B * T, P, C)
        h_spatial = self.norm1(h_spatial, c.repeat_interleave(T, dim=0))
        h_spatial = self.spatial_attn(h_spatial, temporal_positions=None)  # no RoPE for spatial
        h_spatial = h_spatial.reshape(B, T, P, C)
        h = h + h_spatial

        # --- Temporal self-attention with RoPE (across time, per patch) ---
        # Reshape: [B*P, T, C]
        h_temporal = h.permute(0, 2, 1, 3).reshape(B * P, T, C)
        
        # Expand dates for patches: [B, T] -> [B*P, T]
        temporal_positions = None
        if dates_opt is not None:
            temporal_positions = dates_opt.repeat_interleave(P, dim=0)  # [B*P, T]
        
        h_temporal = self.norm1(h_temporal, c.repeat_interleave(P, dim=0))
        h_temporal = self.temporal_attn(h_temporal, temporal_positions=temporal_positions)
        h_temporal = h_temporal.reshape(B, P, T, C).permute(0, 2, 1, 3)
        h = h + h_temporal

        # --- SAR cross-attention with date-difference bias (temporal, per patch) ---
        if self.has_sar and h_sar is not None:
            Ts = h_sar.shape[1]
            # Reshape both: [B*P, T, C] and [B*P, Ts, C]
            h_cross = h.permute(0, 2, 1, 3).reshape(B * P, T, C)
            sar_cross = h_sar.permute(0, 2, 1, 3).reshape(B * P, Ts, C)
            
            # Expand dates for patches
            dates_opt_expanded = None
            dates_sar_expanded = None
            if dates_opt is not None and dates_sar is not None:
                dates_opt_expanded = dates_opt.repeat_interleave(P, dim=0)  # [B*P, T]
                dates_sar_expanded = dates_sar.repeat_interleave(P, dim=0)  # [B*P, Ts]
            
            h_cross = self.norm_sar(h_cross, c.repeat_interleave(P, dim=0))
            h_cross = self.sar_cross_attn(h_cross, sar_cross, 
                                          dates_opt=dates_opt_expanded, 
                                          dates_sar=dates_sar_expanded)
            h_cross = h_cross.reshape(B, P, T, C).permute(0, 2, 1, 3)
            h = h + h_cross

        # --- MLP (operate on all tokens: flat [B, T*P, C]) ---
        h_flat = h.reshape(B, T * P, C)  # [B, N, C] where N = T*P
        h_mlp = self.norm2(h_flat, c)
        h_mlp = self.mlp(h_mlp).reshape(B, T, P, C)
        return h + h_mlp

    def forward(self, h, h_sar=None, c=None, dates_opt=None, dates_sar=None):
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, h, h_sar, c, dates_opt, dates_sar,
                use_reentrant=False,
            )
        return self._forward_impl(h, h_sar, c, dates_opt, dates_sar)


class SequentialDenoisingTransformer(nn.Module):
    """AGFlow's SDT backbone (paper §3.3).  Operates on spatiotemporal patches."""
    def __init__(self, in_channels_s2=10, in_channels_s1=3, hidden_dim=256, num_heads=8, depth=6, 
                 patch_size=16, use_checkpoint=False, max_seq_len=30):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.use_checkpoint = use_checkpoint
        self.in_channels_s2 = in_channels_s2
        self.in_channels_s1 = in_channels_s1

        # Patch embedding for Sentinel-2 (10 bands)
        self.patch_embed_s2 = nn.Conv2d(in_channels_s2, hidden_dim, kernel_size=patch_size, stride=patch_size)

        # Fixed 2D spatial positional encoding
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, (256 // patch_size) ** 2, hidden_dim) * 0.02)

        # Flow-time conditioning MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # Patch embedding for Sentinel-1 (3 bands)
        self.patch_embed_s1 = nn.Conv2d(in_channels_s1, hidden_dim, kernel_size=patch_size, stride=patch_size)

        # SDT blocks with RoPE and date-difference bias
        self.blocks = nn.ModuleList([
            SDTBlock(hidden_dim, num_heads, has_sar=True, max_seq_len=max_seq_len) 
            for _ in range(depth)
        ])

        # Apply checkpointing toggle to all blocks
        if use_checkpoint:
            for block in self.blocks:
                block.use_checkpoint = True

        # Output projection: patch tokens back to pixel velocities (S2 channels)
        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, in_channels_s2, 1),
        )

    def forward(self, x_s2, x_s1=None, t=None, dates_s2=None, dates_s1=None):
        """
        x_s2:     [B, T, C_s2, H, W]  optical sequence (noisy + masked)
        x_s1:     [B, Ts, C_s1, H, W] SAR sequence
        t:        [B, 1]               flow time τ
        dates_s2: [B, T]               day-of-year for optical frames
        dates_s1: [B, Ts]              day-of-year for SAR frames
        Returns:  [B, T, C_s2, H, W]   predicted velocity field
        """
        B, T, C_s2, H, W = x_s2.shape
        p = self.patch_size
        Hp, Wp = H // p, W // p
        N = Hp * Wp  # patches per frame

        # Embed optical patches: [B*T, C_s2, H, W] → [B*T, D, Hp, Wp] → [B, T, N, D]
        opt_tokens = self.patch_embed_s2(x_s2.reshape(B * T, C_s2, H, W))
        opt_tokens = opt_tokens.reshape(B, T, self.hidden_dim, -1).permute(0, 1, 3, 2)  # [B, T, N, D]

        # Add spatial position encoding
        opt_tokens = opt_tokens + self.spatial_pos_embed[:, :, :N, :]

        # Embed SAR tokens
        if x_s1 is not None:
            Ts, C_s1 = x_s1.shape[1], x_s1.shape[2]
            sar_tokens = self.patch_embed_s1(x_s1.reshape(B * Ts, C_s1, H, W))
            sar_tokens = sar_tokens.reshape(B, Ts, self.hidden_dim, -1).permute(0, 1, 3, 2)
            sar_tokens = sar_tokens + self.spatial_pos_embed[:, :, :N, :]
        else:
            sar_tokens = None

        # Flow-time condition
        if t is None:
            c = torch.zeros(B, self.hidden_dim, device=x_s2.device)
        else:
            t_flat = t.view(B)  # [B]
            t_emb = sinusoidal_timestep_embedding(t_flat, self.hidden_dim)  # [B, 256]
            c = self.time_mlp(t_emb)  # [B, D]

        # Process through SDT blocks
        h = opt_tokens
        for block in self.blocks:
            h = block(h, sar_tokens, c, dates_opt=dates_s2, dates_sar=dates_s1)

        # Project back to pixel space: [B, T, N, D] → [B, T, D, Hp, Wp] → conv → [B, T, C_s2, H, W]
        h = h.permute(0, 1, 3, 2).reshape(B * T, self.hidden_dim, Hp, Wp)
        v_pred = self.output_conv(h)  # [B*T, C_s2, Hp, Wp]
        v_pred = F.interpolate(v_pred, size=(H, W), mode='bilinear', align_corners=False)
        return v_pred.reshape(B, T, C_s2, H, W)


class AGFlowModel(nn.Module):
    """
    AGFlow: Time-Aligned Generative Flow Matching for S1/S2 cloud removal.
    Combines CoarseUNet (color prefill) + SequentialDenoisingTransformer (flow matching).
    """
    def __init__(self, use_checkpoint=False):
        super().__init__()
        self.sdt = SequentialDenoisingTransformer(
            in_channels_s2=config.input_channels_s2,
            in_channels_s1=config.input_channels_s1,
            hidden_dim=config.hidden_dims,
            num_heads=config.num_heads,
            depth=config.depth,
            patch_size=config.patch_size,
            use_checkpoint=use_checkpoint,
            max_seq_len=config.max_seq_len + 5,  # +5 for safety margin
        )

    def forward(self, x_s2, x_s1=None, t=None, dates_s2=None, dates_s1=None):
        """
        Predict velocity field.
        x_s2:     [B, T, C_s2, H, W]
        x_s1:     [B, Ts, C_s1, H, W] or None
        t:        [B, 1]
        dates_s2: [B, T]
        dates_s1: [B, Ts]
        """
        return self.sdt(x_s2, x_s1, t, dates_s2, dates_s1)

    @torch.no_grad()
    def sample(self, x_obs, mask, x_s1, steps=50, dates_s2=None, dates_s1=None):
        """
        ODE sampling (paper §3.3 Eq. 7–8).
        x_obs:    [B, T, C_s2, H, W]  observed optical (fill value on missing pixels)
        mask:     [B, T, 1, H, W]     1 = missing (generate), 0 = observed (clamp)
        x_s1:     [B, Ts, C_s1, H, W] SAR sequence
        steps:    number of Euler steps
        dates_s2: [B, T]              day-of-year for optical frames
        dates_s1: [B, Ts]             day-of-year for SAR frames
        """
        B, T, C_s2, H, W = x_obs.shape
        device = x_obs.device

        # Start from noise on masked pixels
        y_tilde = torch.randn_like(x_obs)  # τ = 1
        z_tilde = mask * y_tilde + (1 - mask) * x_obs  # clamp observed

        dt = 1.0 / steps
        for i in range(steps):
            τ = torch.ones((B, 1), device=device) * (1.0 - i * dt)
            v_pred = self.sdt(z_tilde, x_s1, τ, dates_s2=dates_s2, dates_s1=dates_s1)

            # Euler step: only update masked pixels (paper Eq. 8: dy/dτ = m ⊙ v_θ)
            y_tilde = y_tilde + mask * v_pred * dt
            z_tilde = mask * y_tilde + (1 - mask) * x_obs  # re-clamp observed

        return z_tilde  # τ = 0, clean reconstruction
