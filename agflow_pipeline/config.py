from dataclasses import dataclass, field


@dataclass
class AGFlowConfig:
    # ── Model Dimensions ────────────────────────────────────────────────
    input_channels_s2: int = 10          # Sentinel-2: 10 optical bands
    input_channels_s1: int = 3           # Sentinel-1: VV, VH, VV-VH
    hidden_dims: int = 256
    patch_size: int = 16
    num_heads: int = 8
    depth: int = 6

    # ── Dataset ─────────────────────────────────────────────────────────
    max_seq_len: int = 15                # AGFlow paper: T=15 temporal frames
    img_size: int = 256                 # 256×256 patches
    test_subset_scenes: int = 0         # 0 = full dataset; N = only N scenes (quick tests)
    val_split: float = 0.90             # fraction for training (rest for validation)

    # ── Training Hyperparameters ──────────────────────────────────
    batch_size: int = 16                # per-GPU batch (A100 80GB: 16 comfortably fits)
    lr: float = 2e-4
    weight_decay: float = 1e-5
    max_epochs: int = 3000              # AGFlow paper default
    seed: int = 42

    # ── Optimisation Toggles ──────────────────────────────────────
    mixed_precision: bool = True        # BF16 autocast + GradScaler (2× speed, no quality loss)
    gradient_accumulation_steps: int = 1     # 1 = off; 2–4 simulates larger batch
    gradient_checkpointing: bool = False     # trade 15 % compute for ~2× VRAM headroom

    # ── LR Schedule ───────────────────────────────────────────────
    lr_scheduler: str = "cosine"        # "cosine" | "multistep" | "none"
    warmup_epochs: int = 10             # linear warmup (0 = skip)
    cosine_t_max: int = 1500            # T_max for CosineAnnealingLR
    cosine_eta_min: float = 1e-6

    # ── Early Stopping ────────────────────────────────────────────
    early_stopping_patience: int = 200  # 0 = disabled
    early_stopping_min_delta: float = 1e-5

    # ── Validation ────────────────────────────────────────────────
    validation_freq: int = 5            # validate every N epochs
    val_ode_steps: int = 25             # fewer ODE steps during training validation (4× faster)
    val_ode_steps_full: int = 50        # steps for final evaluation

    # ── Flow Matching ─────────────────────────────────────────────
    sigma_min: float = 0.0001
    num_inference_steps: int = 50

    # ── Paths ─────────────────────────────────────────────────────
    data_dir: str = "data/sen12ms"
    checkpoint_dir: str = "checkpoints/agflow"
    log_dir: str = "logs"


config = AGFlowConfig()
