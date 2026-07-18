import os
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class SentinelDataset(Dataset):
    def __init__(self, root_dir):
        """
        Crawls the Sentinel dataset structure. Assumes folders:
        root_dir / [agricultural, barren, grassland, urban] / [s1, s2]
        """
        super().__init__()
        self.root_dir = root_dir
        self.samples = []
        
        # Valid land cover subfolders according to Kaggle dataset
        valid_categories = ['agri', 'barrenland', 'grassland', 'urban']
        
        for category in valid_categories:
            cat_path = os.path.join(root_dir, category)
            if not os.path.isdir(cat_path):
                continue
                
            # 's1' is SAR, 's2' is Optical
            s1_dir = os.path.join(cat_path, 's1')
            s2_dir = os.path.join(cat_path, 's2')
            
            if os.path.isdir(s1_dir) and os.path.isdir(s2_dir):
                # Retrieve files and enforce paired mapping via identical filenames
                s1_files = sorted(os.listdir(s1_dir))
                for s1_file_name in s1_files:
                    s1_path = os.path.join(s1_dir, s1_file_name)
                    # Kaggle dataset names s1 files with '_s1_' and s2 files with '_s2_'
                    s2_file_name = s1_file_name.replace('_s1_', '_s2_')
                    s2_path = os.path.join(s2_dir, s2_file_name)
                    
                    # Only append if the optical ground truth exists
                    if os.path.isfile(s2_path):
                        self.samples.append((s1_path, s2_path))

        # Standard transforms: ToTensor scales 8-bit to [0.0, 1.0]
        # Normalize shifts data to [-1.0, 1.0] for stable GAN/U-Net processing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1_path, s2_path = self.samples[idx]
        
        # Open and ensure 3-channel RGB representation
        sar_img = Image.open(s1_path).convert('RGB')
        opt_img = Image.open(s2_path).convert('RGB')
        
        # Apply standard transforms
        sar_tensor = self.transform(sar_img)
        opt_tensor = self.transform(opt_img)
        
        return sar_tensor, opt_tensor
