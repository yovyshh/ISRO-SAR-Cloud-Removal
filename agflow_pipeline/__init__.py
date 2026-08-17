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
from .dataset import SEN12MSTSCRDataset
from .train import train
from .inference import inference_single
