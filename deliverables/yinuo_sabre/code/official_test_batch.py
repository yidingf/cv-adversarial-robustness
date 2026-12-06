"""Read the verified, pre-existing official CIFAR-10 Python test batch."""

import hashlib
import pickle

import numpy as np
import torch
from torch.utils.data import TensorDataset


SHA256 = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'


def load_test_batch(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError('Expected the official CIFAR-10 Python test batch')
    batch = pickle.loads(content, encoding='bytes')
    data = batch[b'data']
    labels = np.asarray(batch[b'labels'], dtype=np.int64)
    if data.shape != (10000, 3072) or data.dtype != np.uint8:
        raise ValueError('Unexpected CIFAR-10 data shape or type')
    if labels.shape != (10000,) or np.bincount(labels).tolist() != [1000] * 10:
        raise ValueError('Unexpected CIFAR-10 label counts')
    images = torch.from_numpy(data.reshape(10000, 3, 32, 32)).to(torch.float32).div_(255)
    return TensorDataset(images, torch.from_numpy(labels))
