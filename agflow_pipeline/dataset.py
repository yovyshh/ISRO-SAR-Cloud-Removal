import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from .config import config


class SEN12MSTSCRDataset(Dataset):
    """
    SEN12MS-TS-CR dataset loader for AGFlow.
    
    The dataset has 3 seasonal timestamps per location (spring, summer, fall-winter).
    Each timestamp contains a co-registered S1 (SAR) and S2 (optical) image pair.
    
    Expected folder structure per the Kaggle SEN12MS-TS-CR layout:
      data_dir / scene_id / 
        s1_spring.tif, s1_summer.tif, s1_fall.tif
        s2_spring.tif, s2_summer.tif, s2_fall.tif
    
    Or alternatively the standard:
      data_dir / [category] / 
        s1 / [files]
        s2 / [files]
    
    AGFlow requires: optical sequence (cloudy) + SAR sequence + clean target + mask
    """
    def __init__(self, root_dir: str, mode: str = 'train', max_seq_len: int = 3, subset_scenes: int = None):
        """
        Args:
            root_dir: Path to dataset directory
            mode: 'train' or 'test'
            max_seq_len: Number of temporal frames per sample
            subset_scenes: If set, load only this many scene folders for quick testing.
                           Overrides config.test_subset_scenes if provided.
        """
        super().__init__()
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.max_seq_len = max_seq_len
        self.subset_scenes = subset_scenes if subset_scenes is not None else config.test_subset_scenes
        self.samples = []  # list of dicts: each contains paths for a time series
        
        self._scan_directory()
        
        # Transform: PIL → resized tensor with normalization (no torchvision needed)
        self._img_size = config.img_size

    def _scan_directory(self):
        """Scan the dataset directory and build a list of time series samples."""
        # Try SEN12MS-TS-CR triplet structure: scene folders with s1_*.tif, s2_*.tif
        all_scenes = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        
        # Subset mode: only load N scenes for quick testing
        if config.test_subset_scenes > 0 and len(all_scenes) > config.test_subset_scenes:
            scenes = all_scenes[:config.test_subset_scenes]
            print(f"[SUBSET MODE] Loading only {config.test_subset_scenes} scenes out of {len(all_scenes)} total")
        else:
            scenes = all_scenes
        
        if not scenes:
            # Fallback: try category-based structure (agri/barrenland/grassland/urban)
            for category in ['agri', 'barrenland', 'grassland', 'urban']:
                cat_path = self.root_dir / category
                if not cat_path.exists():
                    continue
                    
                s1_dir = cat_path / 's1'
                s2_dir = cat_path / 's2'
                
                if s1_dir.exists() and s2_dir.exists():
                    s1_files = sorted([f for f in os.listdir(s1_dir) if f.endswith(('.tif', '.png', '.jpg'))])
                    
                    # Group files by base name to build time series
                    # Each location can have multiple timestamps
                    for s1_file in s1_files:
                        s2_file = s1_file.replace('_s1_', '_s2_')
                        s2_path = s2_dir / s2_file
                        
                        if s2_path.exists():
                            self.samples.append({
                                's1_paths': [s1_dir / s1_file],
                                's2_paths': [s2_path],
                                'category': category,
                                'timestamps': [0.0],  # dummy timestamp
                            })
        else:
            # SEN12MS-TS-CR scene-based structure
            for scene_path in scenes:
                s1_files = sorted(scene_path.glob('s1_*.tif'))
                s2_files = sorted(scene_path.glob('s2_*.tif'))
                
                if len(s1_files) == 0 or len(s2_files) == 0:
                    continue
                
                # Match S1 and S2 by extracting timestamps from filenames
                # e.g., s1_spring.tif, s1_summer.tif, s1_fall.tif
                # Or: s1_0.tif, s1_1.tif, ... s1_n.tif
                s1_dict = {f.stem.replace('s1_', ''): f for f in s1_files}
                s2_dict = {f.stem.replace('s2_', ''): f for f in s2_files}
                
                common_timestamps = sorted(set(s1_dict.keys()) & set(s2_dict.keys()))
                
                if len(common_timestamps) > 0:
                    s1_paths = [s1_dict[ts] for ts in common_timestamps]
                    s2_paths = [s2_dict[ts] for ts in common_timestamps]
                    
                    # Assign numeric timestamps (e.g., day-of-year)
                    numeric_ts = list(range(len(common_timestamps)))
                    
                    self.samples.append({
                        's1_paths': s1_paths,
                        's2_paths': s2_paths,
                        'category': scene_path.name,
                        'timestamps': numeric_ts,
                    })

        print(f"Found {len(self.samples)} time series in {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def _generate_synthetic_cloud_mask(self, H, W):
        """Generate a random cloud mask (simulates real cloud cover patterns)."""
        mask = np.zeros((H, W), dtype=np.float32)
        num_clouds = np.random.randint(1, 4)
        for _ in range(num_clouds):
            cx = np.random.randint(0, W)
            cy = np.random.randint(0, H)
            r = np.random.randint(H // 8, H // 3)
            # Draw filled circle
            Y, X = np.ogrid[:H, :W]
            mask += ((X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2).astype(np.float32)
        # Blur for soft edges
        from scipy.ndimage import gaussian_filter
        mask = gaussian_filter(mask.clip(0, 1), sigma=5)
        return (mask > 0.5).astype(np.float32)

    def _transform(self, img):
        """Resize, convert to tensor, and normalize without torchvision."""
        img = img.resize((self._img_size, self._img_size), Image.Resampling.BILINEAR)
        # PIL RGB → numpy → torch tensor [C, H, W] float32
        arr = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # [C, H, W]
        # Normalize: (x - 0.5) / 0.5 = 2*x - 1
        tensor = tensor * 2.0 - 1.0
        return tensor

    def __getitem__(self, idx):
        sample = self.samples[idx]
        s1_paths = sample['s1_paths']
        s2_paths = sample['s2_paths']
        timestamps = sample['timestamps']
        T = min(len(s2_paths), self.max_seq_len)
        
        # If we have fewer timestamps than max_seq_len, pad with duplicates
        s1_paths = s1_paths[:self.max_seq_len] if len(s1_paths) >= self.max_seq_len else \
                   (s1_paths * (self.max_seq_len // len(s1_paths) + 1))[:self.max_seq_len]
        s2_paths = s2_paths[:self.max_seq_len] if len(s2_paths) >= self.max_seq_len else \
                   (s2_paths * (self.max_seq_len // len(s2_paths) + 1))[:self.max_seq_len]
        
        # Load all images
        s1_imgs = []
        s2_clean_imgs = []
        for i in range(self.max_seq_len):
            s1_idx = min(i, len(s1_paths) - 1)
            s2_idx = min(i, len(s2_paths) - 1)
            
            s1_img = Image.open(s1_paths[s1_idx]).convert('RGB')
            s2_img = Image.open(s2_paths[s2_idx]).convert('RGB')
            
            s1_imgs.append(self._transform(s1_img))
            s2_clean_imgs.append(self._transform(s2_img))
        
        # Stack into tensors: [T, C, H, W]
        s1_tensor = torch.stack(s1_imgs, dim=0)       # [T, C, H, W]
        s2_clean = torch.stack(s2_clean_imgs, dim=0)  # [T, C, H, W]
        
        H, W = s2_clean.shape[2], s2_clean.shape[3]
        
        # Generate cloud masks for each frame (different random masks per frame)
        cloud_masks = []
        for i in range(self.max_seq_len):
            mask_np = self._generate_synthetic_cloud_mask(H, W)
            cloud_masks.append(torch.from_numpy(mask_np))
        cloud_mask = torch.stack(cloud_masks, dim=0).unsqueeze(1)  # [T, 1, H, W]
        
        # Optionally: fully mask one frame for "anytime generation" training
        # (paper §3.2: randomly select a query frame and set m=1 everywhere)
        if np.random.rand() < 0.3:  # 30% of batches get a fully-masked frame
            q_idx = np.random.randint(0, self.max_seq_len)
            cloud_mask[q_idx] = 1.0  # fully mask one frame
        
        # Create cloudy optical: fill masked pixels with -1 (or 0, or a learned fill value)
        fill_value = -1.0  # value 1 in normalized space (paper says v_fill = 1)
        s2_cloudy = s2_clean * (1 - cloud_mask) + fill_value * cloud_mask
        
        # Timestamps: convert to day-of-year or temporal positions for RoPE
        # For SEN12MS-TS-CR with 3 seasons, use approximate day-of-year:
        # spring ~ 90, summer ~ 180, fall-winter ~ 270
        if 'spring' in sample['category'].lower():
            season_days = [90, 180, 270]  # spring, summer, fall
        else:
            # Generic temporal positions (evenly spaced through year)
            season_days = [int(365 * i / max(1, len(timestamps) - 1)) for i in range(len(timestamps))]
        
        # Pad or truncate to max_seq_len
        dates_padded = (season_days * (self.max_seq_len // len(season_days) + 1))[:self.max_seq_len]
        dates_tensor = torch.tensor(dates_padded, dtype=torch.long)  # [T] day-of-year
        
        # Return temporal information for time-aligned cross-attention
        # dates_s2 and dates_s1 are the same since S1/S2 are co-registered
        return {
            's1': s1_tensor,           # [T, C, H, W]  SAR sequence (always observed)
            's2_cloudy': s2_cloudy,    # [T, C, H, W]  Cloudy optical input
            's2_clean': s2_clean,      # [T, C, H, W]  Ground truth clean optical
            'mask': cloud_mask,        # [T, 1, H, W]  1=missing, 0=observed
            'dates_s2': dates_tensor,  # [T] day-of-year for optical frames
            'dates_s1': dates_tensor,  # [T] day-of-year for SAR frames
            'category': sample['category'],
        }