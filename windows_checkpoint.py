"""Map individual safetensors weights read-only on Windows."""

from dataclasses import dataclass
import json
from math import prod
import mmap
from pathlib import Path
import struct

import torch


DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


@dataclass(frozen=True)
class TensorSlice:
    path: Path
    offset: int
    size: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    def __getitem__(self, index):
        if index is not Ellipsis:
            raise IndexError("The checkpoint loader only reads whole tensors")
        # The Transformers loader immediately copies the weight to CUDA.
        # A read-only mapping avoids committing a private copy of the buffer.
        offset = self.offset - self.offset % mmap.ALLOCATIONGRANULARITY
        within_view = self.offset - offset
        with self.path.open("rb") as shard:
            view = mmap.mmap(shard.fileno(), within_view + self.size, access=mmap.ACCESS_READ, offset=offset)
        return torch.frombuffer(
            view, dtype=self.dtype, count=prod(self.shape), offset=within_view
        ).reshape(self.shape)



def shard_slices(path):
    with path.open("rb") as shard:
        prefix = shard.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors file: {path.name}")
        header_size, = struct.unpack("<Q", prefix)
        if not 2 <= header_size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header size: {path.name}")
        header = json.loads(shard.read(header_size))
    data_start = 8 + header_size
    data_size = path.stat().st_size - data_start
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        dtype = DTYPES[info["dtype"]]
        size = end - start
        if not 0 <= start <= end <= data_size or size != prod(shape) * dtype.itemsize:
            raise ValueError(f"Invalid tensor size for {name} in {path.name}")
        yield name, TensorSlice(path, data_start + start, size, shape, dtype)


def windows_state_dict(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    tensors = {}
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename:
            raise ValueError("Invalid checkpoint shard filename")
        for name, tensor in shard_slices(directory / filename):
            if weight_map.get(name) != filename or name in tensors:
                raise ValueError(f"Unexpected or duplicate tensor: {name}")
            tensors[name] = tensor
    if tensors.keys() != weight_map.keys():
        raise ValueError("The checkpoint shards do not match their index")
    return tensors
