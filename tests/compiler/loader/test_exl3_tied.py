"""An EXL3 checkpoint whose config ties the embeddings while its file codes a separate ``lm_head``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.support.checkpoints import exl3_linear_tensors


def _tied_checkpoint(dirpath, *, store_table=True, code_head=True):
    """Tiny Llama with ``tie_word_embeddings``: a plain fp16 embedding table and, with ``code_head``, a coded head
    of other values. Returns the table and the head's decoded reference (``None`` when the file has no head)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file

    config = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    state = transformers.AutoModelForCausalLM.from_config(config).to(torch.float16).state_dict()
    tensors = {k: v.clone() for k, v in state.items() if k != "lm_head.weight"}
    table = tensors["model.embed_tokens.weight"]
    if not store_table:
        del tensors["model.embed_tokens.weight"]
    head = None
    if code_head:
        coded, head = exl3_linear_tensors("lm_head", 256, 128, K=6)
        tensors.update(coded)
    save_file(tensors, str(dirpath / "model.safetensors"))
    cfg = config.to_dict()
    cfg["quantization_config"] = {"quant_method": "exl3", "version": "0.0.5", "bits": 2.0, "head_bits": 6}
    (dirpath / "config.json").write_text(json.dumps(cfg))
    return table, head


def _trace(path):
    from emmy.commands.compile import _trace_model

    graph, (wrapper, _args, _kwargs) = _trace_model(str(path), None, 16)
    return graph, wrapper.model


def test_coded_head_beside_a_tied_table_is_spelled_and_the_gather_reads_the_table(tmp_path):
    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.ir.tensor.ir import GatherOp

    table, head = _tied_checkpoint(tmp_path)
    graph, model = _trace(tmp_path)

    constants = dict(graph.loadable_constants())
    paths = [op.source_path for op in constants.values() if op.source_path]
    assert {"lm_head.trellis", "lm_head.suh", "lm_head.svh"} <= set(paths)
    assert "lm_head.weight" not in paths
    (table_id,) = [nid for nid, op in constants.items() if op.source_path == "model.embed_tokens.weight"]
    (reader,) = graph.users(table_id)
    assert isinstance(graph.nodes[reader].op, GatherOp)
    assert not any(isinstance(node.op, LinearOp) and table_id in node.inputs for node in graph.nodes.values())

    # The eager reference holds the two stored tensors too.
    np.testing.assert_array_equal(model.model.embed_tokens.weight.detach().numpy(), table.float().numpy())
    np.testing.assert_array_equal(model.lm_head.weight.detach().numpy(), head.astype(np.float32))


def test_a_tied_checkpoint_without_its_own_head_stays_tied(tmp_path):
    table, _head = _tied_checkpoint(tmp_path, code_head=False)
    _graph, model = _trace(tmp_path)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    np.testing.assert_array_equal(model.lm_head.weight.detach().numpy(), table.float().numpy())


def test_a_coded_head_that_is_also_the_embedding_table_is_refused(tmp_path):
    """With no table stored the tie is real, so the gather reads the coded weight, which has no coded form."""
    _tied_checkpoint(tmp_path, store_table=False)
    with pytest.raises(ValueError, match="exactly one consumer"):
        _trace(tmp_path)
