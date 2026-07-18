conda create -n sar_translation python=3.10 -y
call conda activate sar_translation
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install torchmetrics Pillow tqdm
