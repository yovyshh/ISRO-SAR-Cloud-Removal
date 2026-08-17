"""
AGFlow: Time-Aligned Generative Flow Matching for S1/S2 Cloud Removal.
Implements the architecture from "Asynchronous Remote Sensing Time-Series Fusion
for Cloud Removal and Anytime Reconstruction" (arXiv:2605.27726).

Entry points:
    python -m agflow_pipeline.train        # single-GPU
    torchrun --nproc_per_node=4 -m agflow_pipeline.train_ddp   # multi-GPU DDP
"""

from .config import config, AGFlowConfig
from .model import AGFlowModel, SequentialDenoisingTransformer


def __getattr__(name):
    """Lazy imports for dataset/train/inference (avoid PIL/torchvision at module level)."""
    if name == 'SEN12MSTSCRDataset':
        from .dataset import SEN12MSTSCRDataset
        return SEN12MSTSCRDataset
    if name == 'train':
        from .train import train
        return train
    if name == 'inference_single':
        from .inference import inference_single
        return inference_single
    raise AttributeError(f"module 'agflow_pipeline' has no attribute {name!r}")
