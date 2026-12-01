import numpy as np


def seed_everything(seed: int):
    import os
    import random

    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def window_mean(vals, size):
    window = np.zeros(size)
    means = np.zeros(vals.shape)
    for idx, val in enumerate(vals):
        if idx < size:
            means[idx] = vals[0:size].mean()
        else:
            if idx == size:
                window[:size] = vals[:size]
            window = np.roll(window, -1)
            window[-1] = val
            means[idx] = window.mean()
    return means
