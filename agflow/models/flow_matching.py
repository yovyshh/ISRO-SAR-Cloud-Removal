"""
Flow Matching Formulation
==========================

Implements the core flow matching equations from the paper:

  Training:
    - y_τ = (1-τ)y + τ·ε       (Eq. 3) — linear interpolation
    - v*  = ε - y               (Eq. 4) — target velocity
    - z_τ = m ⊙ y_τ + (1-m)⊙x  (Eq. 5) — masked input
    - L(θ)= E[||m ⊙ (v_θ - v*)||²_F] (Eq. 6) — MSE on masked pixels

  Inference (ODE sampling):
    - dz̃_τ/dτ = m ⊙ v_θ(z̃_τ, τ, cond)  (Eq. 8) — ODE with frozen obs
    - Integrate from τ=1 to τ=0 using Euler or Heun solver

Note: We use 'e' (epsilon) instead of 'ε', 't' instead of 'τ' for ASCII compatibility.
"""

import torch
import torch.nn.functional as F


def linear_interpolate(y, epsilon, t):
    """Linear interpolation between data and noise (Eq. 3).
    
    Args:
        y: (B, ...) clean data
        epsilon: (B, ...) Gaussian noise ε ~ N(0, I)
        t: (B,) or scalar flow time in [0, 1]
    
    Returns:
        y_t: (B, ...) interpolated samples
    """
    if not torch.is_tensor(t):
        t = torch.full((y.shape[0],), t, device=y.device)
    # Reshape t for broadcasting: (B,) → (B, 1, 1, 1, ...)
    shape = [y.shape[0]] + [1] * (y.dim() - 1)
    t = t.view(*shape)
    return (1 - t) * y + t * epsilon


def target_velocity(y, epsilon):
    """Target velocity field (Eq. 4).
    
    v* = ε - y
    
    The velocity is constant along the linear interpolation path.
    """
    return epsilon - y


def mask_input(y_t, x, mask):
    """Clamp observed pixels (Eq. 5).
    
    z_τ = m ⊙ y_τ + (1-m) ⊙ x
    
    Args:
        y_t: (B, ...) interpolated sample
        x:   (B, ...) observed (cloudy) input
        mask: (B, ...) binary mask: 1=missing, 0=observed
    
    Returns:
        z_t: (B, ...) masked input with observed pixels frozen
    """
    return mask * y_t + (1 - mask) * x


def flow_matching_loss(model, y, x, mask, s1_frames, dates_s2, dates_s1,
                       query_date=None):
    """Compute flow matching loss (Eq. 6).
    
    L(θ) = E[ ||m ⊙ (v_θ(z_τ, τ, cond) - (ε - y))||²_F ]
    
    The loss is computed ONLY on masked pixels (clouds/gaps).
    
    Args:
        model: SDT model (v_θ)
        y:  (B, T, C, H, W) clean target S2 sequence
        x:  (B, T, C, H, W) masked/cloudy S2 input
        mask: (B, T, 1, H, W) or (B, T, C, H, W) — 1=missing, 0=observed
        s1_frames: (B, Ts, C1, H, W) SAR frames
        dates_s2: (T,) optical date vector
        dates_s1: (Ts,) SAR date vector
        query_date: scalar query date for relative encoding
    
    Returns:
        loss: scalar MSE loss on masked pixels
        v_pred: predicted velocity (B, T, C, H, W)
        v_target: target velocity (B, T, C, H, W)
    """
    B, T, C, H, W = y.shape
    device = y.device
    
    # 1. Sample noise ε ~ N(0, I)
    epsilon = torch.randn_like(y)
    
    # 2. Sample flow time τ ~ U(0, 1)
    tau = torch.rand(B, device=device)
    
    # 3. Linear interpolation (Eq. 3)
    y_tau = linear_interpolate(y, epsilon, tau)
    
    # 4. Mask input (Eq. 5) — clamp observed pixels
    z_tau = mask_input(y_tau, x, mask)
    
    # 5. Compute target velocity (Eq. 4)
    v_target = target_velocity(y, epsilon)
    
    # 6. Model prediction
    v_pred = model(z_tau, tau, s1_frames, dates_s2, dates_s1, query_date)
    
    # 7. Compute MSE only on masked pixels (Eq. 6)
    loss = F.mse_loss(mask * v_pred, mask * v_target, reduction='mean')
    
    return loss, v_pred, v_target


# ─────────────────────────────────────────────────────────────────
# ODE Solvers for Inference
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def euler_solver(model, z_init, s1_frames, dates_s2, dates_s1,
                 query_date=None, num_steps=100, mask=None):
    """Euler ODE solver (integration from τ=1 to τ=0).
    
    This is the simplest ODE solver. For better quality, use the
    Heun solver below (RK2).
    
    Args:
        model: SDT model
        z_init: (B, T, C, H, W) initial noise (or masked input)
        s1_frames: (B, Ts, C1, H, W) SAR conditioning
        dates_s2: (T,) optical dates
        dates_s1: (Ts,) SAR dates
        query_date: scalar query date
        num_steps: number of ODE steps
        mask: (B, T, 1, H, W) — if provided, observed pixels stay frozen
    
    Returns:
        y_clean: (B, T, C, H, W) reconstructed clean image
    """
    dt = -1.0 / num_steps
    z = z_init.clone()
    
    for i in range(num_steps):
        tau = 1.0 - i / num_steps
        tau = torch.full((z.shape[0],), tau, device=z.device)
        
        # Predict velocity
        v = model(z, tau, s1_frames, dates_s2, dates_s1, query_date)
        
        # Euler step
        z = z + dt * v
        
        # Clamp observed pixels (Eq. 5)
        if mask is not None:
            z = mask * z + (1 - mask) * z_init  # keep observed pixels
    
    return z


@torch.no_grad()
def heun_solver(model, z_init, s1_frames, dates_s2, dates_s1,
                query_date=None, num_steps=100, mask=None):
    """Heun's 2nd-order ODE solver (RK2).
    
    Better quality than Euler with roughly 2× the compute cost.
    Recommended for final reconstructions.
    """
    dt = -1.0 / num_steps
    z = z_init.clone()
    
    for i in range(num_steps):
        tau = 1.0 - i / num_steps
        tau_tensor = torch.full((z.shape[0],), tau, device=z.device)
        
        # Stage 1: k1 = v_θ(z, τ)
        k1 = model(z, tau_tensor, s1_frames, dates_s2, dates_s1, query_date)
        
        # Stage 2: k2 = v_θ(z + dt*k1, τ + dt)
        z_star = z + dt * k1
        tau_star = tau + dt
        tau_star_tensor = torch.full((z.shape[0],), tau_star, device=z.device)
        k2 = model(z_star, tau_star_tensor, s1_frames, dates_s2, dates_s1, query_date)
        
        # Combine
        z = z + 0.5 * dt * (k1 + k2)
        
        # Clamp observed pixels
        if mask is not None:
            z = mask * z + (1 - mask) * z_init
    
    return z
