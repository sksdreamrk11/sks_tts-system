import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import time
import torch
from transformers import AutoModel

torch.set_num_threads(4)

MODEL_ID = "ai4bharat/IndicF5"

print("=" * 50)
print("SKS DREAM - DIVINE TTS")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Device: CPU")
print("Loading IndicF5 model...")

start_time = time.time()

model = AutoModel.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    cache_dir="./models"
)

model.eval()

print("=" * 50)
print("MODEL LOADED SUCCESSFULLY")
print(f"Time taken: {time.time() - start_time:.2f} seconds")
print("=" * 50)