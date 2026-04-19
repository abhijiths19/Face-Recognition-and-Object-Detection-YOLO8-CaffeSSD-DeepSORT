import os, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

print("Step 1: env set", flush=True)

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
print("Step 2: torch OK", flush=True)

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
print("Step 3: transformers imported", flush=True)

proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
print("Step 4: processor loaded", flush=True)

model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
print("Step 5: model loaded — Grounding DINO READY", flush=True)
