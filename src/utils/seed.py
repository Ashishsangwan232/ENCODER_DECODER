"""
seed.py — make every run reproducible.

A neural network starts from random weights and sees data in a random order.
If we fix the "seed" of every random number generator, the same code gives the
same numbers every time we run it. This is how we can trust a comparison.
"""
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all sources of randomness we use."""
    random.seed(seed)                      # Python's built-in random
    np.random.seed(seed)                   # NumPy
    torch.manual_seed(seed)                # PyTorch on CPU
    torch.cuda.manual_seed_all(seed)       # PyTorch on every GPU (safe if no GPU)
    os.environ["PYTHONHASHSEED"] = str(seed)  # hashing order (affects sets/dicts of strings)

    # cuDNN (NVIDIA's GPU library) can pick faster but non-deterministic
    # algorithms. We ask it to be deterministic instead.
    # Honest note: results can still differ slightly between DIFFERENT GPUs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
