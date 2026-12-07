"""Disk cache for Qwen2.5-VL image features."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def _hash_tensor(digest, tensor):
    digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
    digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())


class VisionCache:
    def __init__(self, directory, model_path, visual, attention):
        self.directory = Path(directory)
        device = next(visual.parameters()).device
        hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
        digest = hashlib.sha256(str((model_path, attention, hardware, torch.__version__)).encode())
        # Read each vision tensor once per model. Decoder weights never enter the key.
        for name, tensor in visual.state_dict().items():
            digest.update(name.encode())
            _hash_tensor(digest, tensor)
        self.identity = digest.digest()

    def key(self, pixels, grid):
        digest = hashlib.sha256(self.identity)
        _hash_tensor(digest, grid)
        _hash_tensor(digest, pixels)
        return digest.hexdigest()

    def get_or_encode(self, pixels, grid, encode):
        key = self.key(pixels, grid)
        path = self.directory / key[:2] / (key + ".pt")
        if path.is_file():
            return torch.load(path, weights_only=True, map_location=pixels.device)

        embeds = encode(pixels, grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                torch.save(embeds.detach().cpu(), tmp)
                tmp.flush()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return embeds
