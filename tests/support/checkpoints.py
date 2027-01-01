"""Synthetic checkpoint builders shared across subsystem tests."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.loader.exl3 import codebook_values, decode_trellis, fold_hadamard, pack_trellis, sylvester_hadamard

_rng = np.random.default_rng(7)


def exl3_linear_tensors(base: str, n: int, k: int, K: float = 2, cb: int = 0):
    """Build one EXL3-coded linear and its logical ``(n, k)`` fp16 reference weight."""
    torch = pytest.importorskip("torch")

    n_pad, k_pad = -(-n // 128) * 128, -(-k // 128) * 128
    windows = _rng.integers(0, 1 << 16, (k_pad // 16, n_pad // 16, 256)).astype(np.uint16)
    trellis = pack_trellis(windows, K)
    suh = (_rng.standard_normal(k_pad) * 0.01).astype(np.float16)
    svh = _rng.choice([-1.0, 1.0], n_pad).astype(np.float16)
    tensors = {
        f"{base}.trellis": torch.from_numpy(trellis),
        f"{base}.suh": torch.from_numpy(suh),
        f"{base}.svh": torch.from_numpy(svh),
    }
    if cb == 1:
        tensors[f"{base}.mcg"] = torch.tensor(0x7BAC1FED, dtype=torch.int32)
    elif cb == 2:
        tensors[f"{base}.mul1"] = torch.tensor(0, dtype=torch.int32)
    reference = fold_hadamard(decode_trellis(trellis, cb), suh, svh).T[:n, :k]
    return tensors, reference


def _ring_reference(rows: np.ndarray, dim: int, K: int) -> np.ndarray:
    """The f32 values of packed rings of ``dim`` steps before any rotation or bias, read bit by bit: bit ``b`` of the
    state of step ``i`` is bit ``b % K`` of the symbol ``b // K`` steps before it, on a ring."""
    bits = np.unpackbits(np.ascontiguousarray(rows[:, 1:]).view(np.uint8), axis=1, bitorder="little").astype(np.uint32)
    states = sum(bits[:, (np.arange(dim) - b // K) % dim * K + b % K] << b for b in range(16))
    scale = np.ascontiguousarray(rows[:, :1]).view(np.float16).astype(np.float32)
    return codebook_values(states.astype(np.uint16), 2).astype(np.float32) * scale


def _random_rings(n: int, dim: int, K: int) -> np.ndarray:
    """``n`` packed rings: random words are a valid code, behind a small fp16 scale."""
    codes = _rng.integers(-(2**15), 2**15, (n, dim * K // 16)).astype(np.int16)
    return np.concatenate([_rng.uniform(0.01, 0.02, (n, 1)).astype(np.float16).view(np.int16), codes], axis=1)


def exl3_embedding_tensors(base: str, vocab: int, hidden: int, K: int = 8):
    """Build one EXL3-coded token embedding and its logical ``(vocab, hidden)`` fp16 reference table."""
    torch = pytest.importorskip("torch")

    groups = -(-hidden // 256)
    rings = _random_rings(vocab * groups, 256, K)
    signs = _rng.choice([-1.0, 1.0], (groups, 256)).astype(np.float16)
    rotated = _ring_reference(rings, 256, K) @ sylvester_hadamard(256) / 16
    table = (rotated.reshape(vocab, groups, 256) * signs).reshape(vocab, -1)[:, :hidden].astype(np.float16)
    trellis = torch.from_numpy(rings.reshape(vocab, -1))
    return {f"{base}.trellis": trellis, f"{base}.signs": torch.from_numpy(signs)}, table


def exl3_ngram_table(dirpath, key: str, rows: list[int], heads: int, dim: int, K: int = 8) -> list[np.ndarray]:
    """Write exllamav3's n-gram table file for the embedding ``key``, one row shard per entry of ``rows``, and return
    each shard's fp16 reference values."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    shards = [_random_rings(n, dim, K) for n in rows]
    bias = _rng.standard_normal((heads, dim)).astype(np.float16)
    sizes = np.diff(np.linspace(0, sum(rows), heads + 1).astype(np.int64))
    tensors = {f"{key}.shard_{i}.trellis": torch.from_numpy(shard) for i, shard in enumerate(shards)}
    tensors |= {f"{key}.head_bias": torch.from_numpy(bias), f"{key}.head_offsets": torch.from_numpy(np.cumsum(sizes) - sizes)}
    save_file(tensors, str(dirpath / "ngram_embedding.safetensors"))
    values = _ring_reference(np.concatenate(shards), dim, K) + np.repeat(bias, sizes, axis=0)
    return np.split(values.astype(np.float16), np.cumsum(rows)[:-1])
