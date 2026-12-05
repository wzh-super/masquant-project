"""Reuse the unchanged vision encoder across quantization experiments on identical batches."""
from pathlib import Path

import torch

from sara.common import atomic_torch, encode, json_hash, to_gpu


class EvaluationInputs:
    def __init__(self, model, processor, dtype, directory, max_pixels):
        self.processor = processor
        self.dtype = dtype
        self.directory = directory
        self.max_pixels = max_pixels
        self.full_window = False
        self.embeddings = None
        self.width = model.config.hidden_size
        self.vision = model.model.get_image_features
        self.device = torch.cuda.get_device_name()
        if directory:
            model.model.get_image_features = self.cached_vision

    def cached_vision(self, pixel_values, image_grid_thw):
        if self.embeddings is None:
            raise RuntimeError("missing embeddings for current batch")
        return self.embeddings

    def batch(self, rows, data):
        self.embeddings = None
        samples = [([data / name for name in row["images"]], row["prompt"]) for row in rows]
        if self.directory is None:
            return to_gpu(encode(self.processor, samples, self.max_pixels), self.dtype)
        key = json_hash(dict(rows=[(r["images"], r["prompt"]) for r in rows],
                             pixels=self.max_pixels, dtype=str(self.dtype), model="66285546",
                             torch=str(torch.__version__), device=self.device, version=2 if self.full_window else 1))
        file = Path(self.directory) / key[:2] / (key + ".pt")
        if file.is_file():
            rec = torch.load(file, weights_only=True, map_location="cpu")
        else:
            encoded = encode(self.processor, samples, self.max_pixels)
            pixels = encoded.pop("pixel_values", None)
            embeds = None
            if pixels is not None:
                embeds = self.vision(pixels.to("cuda", self.dtype), encoded["image_grid_thw"].to("cuda")).cpu()
            rec = {"inputs": dict(encoded), "embeddings": embeds}
            atomic_torch(file, rec)
        inputs = to_gpu(rec["inputs"], self.dtype)
        self.embeddings = None
        if rec["embeddings"] is not None:
            self.embeddings = rec["embeddings"].to("cuda", self.dtype)
            if self.embeddings.shape != (int(inputs["image_grid_thw"].prod(-1).sum()) // 4, self.width):
                raise ValueError("embedding grid mismatch")
            inputs["pixel_values"] = self.embeddings.new_empty(0)
        return inputs
