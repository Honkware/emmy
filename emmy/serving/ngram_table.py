"""An EXL3 checkpoint's n-gram table, kept in its codes in host memory and decoded row by row as a step reads it."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from emmy.compiler.loader.exl3 import codebook_values, row_rate

#: Rows a lookup decodes at a time, which bounds its temporaries on the device.
_ROWS = 32768


class CodedNGramTable(nn.Module):
    """Stands in for the embedding the 1Cat fork's n-gram module gathers from: row ids in, their values out.

    The coded rows lie in pinned host memory, one tensor-parallel rank's share each. A lookup reads the rows it names
    over the link and decodes them on the device (``loader/exl3.py``'s ``decode_rows`` in torch, bit for bit). Only
    tensor operations on the device run, so a captured CUDA graph replays it and no step waits for the host."""

    def __init__(self, path, key, num_embeddings, embedding_dim, dtype, *, shard=(0, 1), reduce=None):
        from safetensors import safe_open

        super().__init__()
        self.dtype, self.reduce = dtype, reduce
        with safe_open(path, framework="pt") as f:
            slices = [f.get_slice(f"{key}.shard_{i}.trellis") for i in range(sum(k.startswith(f"{key}.shard_") for k in f.keys()))]
            starts = np.cumsum([0] + [s.get_shape()[0] for s in slices]).tolist()
            if starts[-1] != num_embeddings:
                raise ValueError(f"the coded n-gram table {key} holds {starts[-1]} rows, the model reads {num_embeddings}")
            words = slices[0].get_shape()[1]
            self.rate = row_rate(words, 1, embedding_dim)
            # ``torch.tensor`` places the small tables on the device the surrounding module is built on.
            word, shift = np.divmod(np.arange(embedding_dim) * self.rate, 16)
            self.register_buffer("word", torch.tensor(word), persistent=False)
            self.register_buffer("next_word", torch.tensor((word + 1) % (words - 1)), persistent=False)
            self.register_buffer("shift", torch.tensor(shift.astype(np.int32)), persistent=False)
            codebook = codebook_values(np.arange(1 << 16, dtype=np.uint16), 2).astype(np.float32)
            self.register_buffer("codebook", torch.tensor(codebook), persistent=False)
            self.register_buffer("head_bias", torch.tensor(f.get_tensor(f"{key}.head_bias").float().numpy()), persistent=False)
            self.register_buffer("head_offsets", torch.tensor(f.get_tensor(f"{key}.head_offsets").numpy()), persistent=False)

            rank, ranks = shard
            share = -(-num_embeddings // ranks)
            self.first, self.end = min(rank * share, num_embeddings), min((rank + 1) * share, num_embeddings)
            shape = (self.end - self.first, words)
            if self.codebook.is_cuda:
                from emmy.serving.gen_runner import _pinned

                # The view does not keep the pinned bytes alive; the module does.
                self._host, view = _pinned(torch.empty(0, dtype=torch.uint8), nbytes=2 * shape[0] * words)
                host, self.codes = (t.view(torch.int16).view(shape) for t in (self._host, view))
            else:
                host = self.codes = torch.empty(shape, dtype=torch.int16)
            for rows, start, stop in zip(slices, starts, starts[1:], strict=False):
                lo, hi = max(start, self.first), min(stop, self.end)
                if lo < hi:
                    host[lo - self.first : hi - self.first] = rows[lo - start : hi - start]

    def _decode(self, ids):
        rows = self.codes.index_select(0, ids - self.first)
        stream = rows[:, 1:].int() & 0xFFFF
        symbols = stream.index_select(1, self.word) | (stream.index_select(1, self.next_word) << 16)
        symbols = (symbols >> self.shift) & ((1 << self.rate) - 1)
        state = symbols
        for back in range(1, -(-16 // self.rate)):
            state = state | (symbols.roll(back, 1) << (back * self.rate))
        values = self.codebook[state & 0xFFFF] * rows[:, :1].view(torch.float16).float()
        values += self.head_bias[torch.searchsorted(self.head_offsets, ids, right=True) - 1]
        return values.half().to(self.dtype)

    def forward(self, ids):
        flat = ids.reshape(-1)
        mine = flat.clamp(self.first, self.end - 1)  # a row of another rank's share reads one of this rank's, then zero
        out = torch.cat([self._decode(part) for part in mine.split(_ROWS)])
        if self.reduce is not None:
            out = self.reduce(out * (flat == mine).unsqueeze(1))
        return out.view(*ids.shape, out.shape[1])
