"""The EXL3-coded n-gram table of a hosted PLE: the codes stay in host memory and a lookup decodes the rows it reads."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.loader.exl3 import decode_rows
from tests.support.checkpoints import exl3_ngram_table

torch = pytest.importorskip("torch")

from emmy.serving.ngram_table import CodedNGramTable  # noqa: E402

KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
SHARDS, HEADS, DIM = [24, 24, 17], 4, 16


def _decoded(path):
    """Every row of the file's table as the host reference decodes it."""
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as f:
        codes = np.concatenate([f.get_tensor(f"{KEY}.shard_{i}.trellis") for i in range(len(SHARDS))])
        offsets = f.get_tensor(f"{KEY}.head_offsets")
        heads = np.searchsorted(offsets, np.arange(len(codes)), side="right") - 1
        return codes, decode_rows(codes, head_bias=f.get_tensor(f"{KEY}.head_bias"), heads=heads)


@pytest.mark.parametrize("K", range(1, 9))
def test_a_lookup_gives_the_rows_the_host_reference_decodes(tmp_path, monkeypatch, K):
    """Bit for bit, for ids in every shard and under every head, repeated and out of order, and for a lookup wider than
    the rows decoded at a time."""
    monkeypatch.setattr("emmy.serving.ngram_table._ROWS", 7)
    exl3_ngram_table(tmp_path, KEY, rows=SHARDS, heads=HEADS, dim=DIM, K=K)
    codes, want = _decoded(tmp_path / "ngram_embedding.safetensors")
    table = CodedNGramTable(tmp_path / "ngram_embedding.safetensors", KEY, sum(SHARDS), DIM, torch.float16)
    ids = np.concatenate([np.random.default_rng(K).permutation(sum(SHARDS)), [0, 23, 24, 47, 48, 64, 64]]).reshape(-1, HEADS)

    got = table(torch.from_numpy(ids))

    assert got.dtype == torch.float16 and got.shape == (*ids.shape, DIM)
    np.testing.assert_array_equal(got.numpy().view(np.uint16), want[ids].view(np.uint16))
    assert table(torch.zeros((0, HEADS), dtype=torch.long)).shape == (0, HEADS, DIM)


def test_only_the_codes_are_held(tmp_path):
    exl3_ngram_table(tmp_path, KEY, rows=SHARDS, heads=HEADS, dim=DIM)
    codes, _ = _decoded(tmp_path / "ngram_embedding.safetensors")
    table = CodedNGramTable(tmp_path / "ngram_embedding.safetensors", KEY, sum(SHARDS), DIM, torch.float16)

    assert not list(table.parameters())
    np.testing.assert_array_equal(table.codes.numpy(), codes)
    assert {name for name, t in vars(table).items() if torch.is_tensor(t)} == {"codes"}
    assert sum(SHARDS) not in {t.shape[0] for t in table.buffers()}


@pytest.mark.parametrize("ranks", [2, 3])
def test_the_ranks_hold_a_share_each_and_sum_to_the_table(tmp_path, ranks):
    exl3_ngram_table(tmp_path, KEY, rows=SHARDS, heads=HEADS, dim=DIM)
    path = tmp_path / "ngram_embedding.safetensors"
    codes, want = _decoded(path)
    parts = [CodedNGramTable(path, KEY, sum(SHARDS), DIM, torch.float16, shard=(r, ranks), reduce=lambda t: t) for r in range(ranks)]
    ids = torch.arange(sum(SHARDS))

    np.testing.assert_array_equal(torch.cat([part.codes for part in parts]).numpy(), codes)
    np.testing.assert_array_equal(sum(part(ids) for part in parts).numpy(), want)


def test_a_table_of_another_size_is_refused(tmp_path):
    exl3_ngram_table(tmp_path, KEY, rows=SHARDS, heads=HEADS, dim=DIM)
    with pytest.raises(ValueError, match="65 rows"):
        CodedNGramTable(tmp_path / "ngram_embedding.safetensors", KEY, 66, DIM, torch.float16)
