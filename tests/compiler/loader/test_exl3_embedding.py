"""An EXL3 checkpoint that codes its token embedding: rows of rings under per-group signs, with no channel vectors."""

from __future__ import annotations

import json

import numpy as np
import pytest

from emmy.compiler.loader.exl3 import decode_rows
from tests.support.checkpoints import exl3_embedding_tensors, exl3_linear_tensors


@pytest.mark.parametrize("K", range(1, 9))
def test_coded_rows_decode_as_the_bitwise_reference(K):
    tensors, want = exl3_embedding_tensors("e", 70, 512, K)
    got = decode_rows(tensors["e.trellis"].numpy(), signs=tensors["e.signs"].numpy())
    assert got.dtype == np.float16
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-5)


def test_rows_that_encode_no_rate_are_refused():
    with pytest.raises(ValueError, match="rate"):
        decode_rows(np.zeros((4, 100), np.int16), signs=np.ones((1, 256), np.float16))


def _checkpoint(dirpath):
    """Tiny Llama whose embedding and head are both coded. Its hidden size leaves padding in the embedding's group."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file

    config = transformers.LlamaConfig(
        vocab_size=128, hidden_size=128, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64, tie_word_embeddings=False,
    )  # fmt: skip
    torch.manual_seed(0)
    tensors = transformers.AutoModelForCausalLM.from_config(config).to(torch.float16).state_dict()
    del tensors["model.embed_tokens.weight"], tensors["lm_head.weight"]
    coded, table = exl3_embedding_tensors("model.embed_tokens", 128, 128)
    tensors |= coded | exl3_linear_tensors("lm_head", 128, 128, K=6)[0]
    save_file({name: t.contiguous() for name, t in tensors.items()}, str(dirpath / "model.safetensors"))
    cfg = config.to_dict() | {"quantization_config": {"quant_method": "exl3", "version": "1.7.0", "bits": 2.5, "embed_bits": 8}}
    (dirpath / "config.json").write_text(json.dumps(cfg))
    return table


@pytest.mark.parametrize("compress_trunk", [False, True])
def test_the_serving_load_holds_a_coded_embedding_as_values(tmp_path, compress_trunk):
    """The runner gathers rows from the table on the device, so it is decoded in the lane that keeps the trunk coded too."""
    torch = pytest.importorskip("torch")
    from emmy.compiler.trace.huggingface import load_quantized_split

    table = _checkpoint(tmp_path)
    model, _store = load_quantized_split(tmp_path, torch.float16, compress_trunk=compress_trunk)
    np.testing.assert_allclose(model.model.embed_tokens.weight.detach().numpy(), table, rtol=2e-3, atol=2e-5)
