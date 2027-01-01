"""Hermetic equivalence tests for the MoE third-seam carve (no GPU/vLLM).

Proves the carve is correct on a tiny random OLMoE layer: ``post_attn`` (o_proj + residual +
post-attention norm, both ``h`` and ``xn`` out) plus the runner-style torch half (HF router
module → per-expert ``expert(x, w_gate_up, w_down)`` launches → weighted ``index_add_``)
reproduces the eager block tail exactly. Pure eager, CPU, fp32 — no compile.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.serving.helpers import per_expert
from tests.support.checkpoints import exl3_linear_tensors


def _tiny_olmoe_config(transformers):
    return transformers.OlmoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
    )


def _tiny_gpt_oss_config(transformers):
    return transformers.GptOssConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )


def _tiny_laguna_config(transformers):
    return transformers.LagunaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_attention_heads_per_layer=[4, 4],
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
        moe_routed_scaling_factor=2.5,
        max_position_embeddings=64,
        gating=True,
    )


def _combine(gate, experts, expert, xn):
    """The runner's torch half with the eager expert wrapper in place of the compiled program —
    the routing math itself is the SHARED ``combine_routed_experts`` serving runs."""
    from emmy.serving.gen_runner import combine_routed_experts

    return combine_routed_experts(
        xn,
        gate(xn),
        per_expert(lambda e, rows: expert(rows, experts.gate_up_proj[e], experts.down_proj[e])),
        num_experts=experts.gate_up_proj.shape[0],
    )


def test_moe_split_matches_eager_block_tail():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper, moe_block_parts

    torch.manual_seed(0)
    cfg = _tiny_olmoe_config(transformers)
    block = OlmoeDecoderLayer(cfg, layer_idx=0).eval()
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.2)
    block.mlp.routed_scaling_factor = 2.5

    _, post_attn, expert = build_moe_split_wrapper(block)
    gate, experts = moe_block_parts(block.mlp)

    t = 5
    attn_width = cfg.num_attention_heads * (cfg.hidden_size // cfg.num_attention_heads)
    attn_out = torch.randn(t, attn_width)
    residual = torch.randn(t, cfg.hidden_size)
    with torch.no_grad():
        h, xn = post_attn(attn_out, residual)
        got = h + _combine(gate, experts, expert, xn)
        h_ref = residual + block.self_attn.o_proj(attn_out)
        ref = h_ref + block.mlp(block.post_attention_layernorm(h_ref).unsqueeze(0)).squeeze(0) * 2.5
    assert torch.allclose(ref, got, atol=1e-5)


def test_moe_expert_shares_one_shape_across_experts():
    """Every expert must be servable by ONE wrapper: the expert forward takes the weights as
    forward ARGUMENTS (they trace as inputs), and dim-0 slices of the 3-D expert tensors all
    have the same shape."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper, moe_block_parts

    torch.manual_seed(0)
    cfg = _tiny_olmoe_config(transformers)
    block = OlmoeDecoderLayer(cfg, layer_idx=0).eval()
    for p in block.parameters():  # bare-layer params are torch.empty — init or the assert below is nondeterministic
        torch.nn.init.normal_(p, std=0.2)
    _, _, expert = build_moe_split_wrapper(block)
    _, experts = moe_block_parts(block.mlp)

    assert len(list(expert.parameters())) == 0, "expert wrapper must carry NO parameters (weights are inputs)"
    x = torch.randn(3, cfg.hidden_size)
    with torch.no_grad():
        y0 = expert(x, experts.gate_up_proj[0], experts.down_proj[0])
        y1 = expert(x, experts.gate_up_proj[1], experts.down_proj[1])
    assert y0.shape == y1.shape == x.shape
    assert not torch.allclose(y0, y1), "different experts' weights must produce different outputs"


def test_moe_split_folds_shared_experts_into_post_attn():
    """DeepSeek/GLM lineage blocks carry an always-on ``shared_experts`` MLP beside the routed
    ones; the carve folds it into ``post_attn``'s returned ``h`` (over the same normed ``xn``),
    so the runner's route-and-combine half needs no seam change."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper

    torch.manual_seed(0)
    block = OlmoeDecoderLayer(_tiny_olmoe_config(transformers), layer_idx=0).eval()
    block.mlp.shared_experts = torch.nn.Linear(64, 64)
    _, post_attn, _ = build_moe_split_wrapper(block)
    attn_out = torch.randn(5, 64)
    residual = torch.randn(5, 64)
    with torch.no_grad():
        h, xn = post_attn(attn_out, residual)
        h_ref = residual + block.self_attn.o_proj(attn_out)
        xn_ref = block.post_attention_layernorm(h_ref)
    assert torch.allclose(xn, xn_ref, atol=1e-6)
    assert torch.allclose(h, h_ref + block.mlp.shared_experts(xn_ref), atol=1e-6)


def test_moe_split_folds_gated_shared_expert():
    """Qwen-MoE's shared expert is scaled by a per-token sigmoid gate (``shared_expert_gate``) before the fold."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper

    torch.manual_seed(0)
    block = OlmoeDecoderLayer(_tiny_olmoe_config(transformers), layer_idx=0).eval()
    block.mlp.shared_expert = torch.nn.Linear(64, 64)
    block.mlp.shared_expert_gate = torch.nn.Linear(64, 1)
    _, post_attn, _ = build_moe_split_wrapper(block)
    attn_out, residual = torch.randn(5, 64), torch.randn(5, 64)
    with torch.no_grad():
        h, xn = post_attn(attn_out, residual)
        h_ref = residual + block.self_attn.o_proj(attn_out)
        shared = torch.sigmoid(block.mlp.shared_expert_gate(xn)) * block.mlp.shared_expert(xn)
    torch.testing.assert_close(h, h_ref + shared)


def _tiny_glm4_moe_config(transformers):
    return transformers.Glm4MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        use_qk_norm=False,
        partial_rotary_factor=0.5,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )


def test_glm4_moe_split_matches_eager_block_tail():
    """GLM-4.5-Air's block layout (Glm4Moe: 3-tuple router, packed v5 experts, always-on
    shared expert) through the carve: ``post_attn`` (shared experts folded in) + the runner's
    route-and-combine reproduces the eager MoE block tail."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper, moe_block_parts

    torch.manual_seed(0)
    cfg = _tiny_glm4_moe_config(transformers)
    block = Glm4MoeDecoderLayer(cfg, layer_idx=1).eval()  # layer 1 = the MoE form
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.2)

    _, post_attn, expert = build_moe_split_wrapper(block)
    gate, experts = moe_block_parts(block.mlp)
    assert gate is block.mlp.gate  # the 3-tuple Glm4MoeTopkRouter; combine reads its LAST two entries

    t = 5
    attn_width = cfg.num_attention_heads * cfg.head_dim
    attn_out = torch.randn(t, attn_width)
    residual = torch.randn(t, cfg.hidden_size)
    with torch.no_grad():
        h, xn = post_attn(attn_out, residual)
        got = h + _combine(gate, experts, expert, xn)
        h_ref = residual + block.self_attn.o_proj(attn_out)
        ref = h_ref + block.mlp(block.post_attention_layernorm(h_ref).unsqueeze(0)).squeeze(0)
    assert torch.allclose(ref, got, atol=1e-5)


def test_laguna_moe_split_preserves_attention_gate_and_routed_scale():
    """Laguna combines two model-specific factors at this seam: a softplus per-head attention
    gate before ``o_proj`` and a 2.5 multiplier on the routed (but not shared) expert term."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.laguna.modeling_laguna import LagunaDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper, moe_block_parts

    cfg = _tiny_laguna_config(transformers)
    torch.manual_seed(0)
    block = LagunaDecoderLayer(cfg, layer_idx=1).eval()
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    _, post_attn, expert = build_moe_split_wrapper(block)
    gate, experts = moe_block_parts(block.mlp)

    residual = torch.randn(5, cfg.hidden_size)
    attn_out = torch.randn(5, cfg.num_attention_heads * cfg.head_dim)
    with torch.no_grad():
        h, xn = post_attn(attn_out, residual)
        got = h + _combine(gate, experts, expert, xn)

        normalized = block.input_layernorm(residual)
        attn_gate = torch.nn.functional.softplus(block.self_attn.g_proj(normalized).float()).to(attn_out.dtype)
        gated = (attn_out.view(5, cfg.num_attention_heads, cfg.head_dim) * attn_gate.unsqueeze(-1)).view(5, -1)
        h_ref = residual + block.self_attn.o_proj(gated)
        ref = h_ref + block.mlp(block.post_attention_layernorm(h_ref).unsqueeze(0)).squeeze(0)

    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_exl3_laguna_routed_scale_matches_reference_architecture():
    """Laguna EXL3 stores routed up projections with the reference runtime's 1/128 scale."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.trace.huggingface import _apply_exl3_laguna_routed_scale, build_moe_split_wrapper, moe_block_parts
    from emmy.serving.gen_runner import combine_routed_experts

    cfg = _tiny_laguna_config(transformers)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).eval()

    dense = model.model.layers[0].mlp
    sparse = model.model.layers[1].mlp
    hidden = torch.randn(5, cfg.hidden_size)
    routed = sparse.gate(hidden)
    original_gate = sparse.gate
    _pre, _post, original_expert = build_moe_split_wrapper(model.model.layers[1], split_gate_up=True)
    _gate, experts = moe_block_parts(sparse)
    reference = combine_routed_experts(
        hidden,
        routed,
        per_expert(lambda e, rows: original_expert(rows, *experts.gate_up_proj[e].chunk(2, dim=0), experts.down_proj[e])),
        num_experts=experts.gate_up_proj.shape[0],
    )
    assert moe_block_parts(dense) is None
    assert sparse.routed_scaling_factor == 2.5

    _apply_exl3_laguna_routed_scale(model, exl3=False)
    assert sparse.gate is original_gate
    _apply_exl3_laguna_routed_scale(model, exl3=True)

    assert moe_block_parts(dense) is None
    assert sparse.routed_scaling_factor == 2.5
    scaled_gate = sparse.gate
    assert scaled_gate._emmy_routed_accumulate_float32 is True
    assert scaled_gate._emmy_routed_base_scale_folded is True
    assert scaled_gate._emmy_exl3_laguna_scale == 320.0
    scaled = scaled_gate(hidden)
    torch.testing.assert_close(scaled[-2], routed[-2] * 320.0, rtol=0, atol=0)
    torch.testing.assert_close(scaled[-1], routed[-1], rtol=0, atol=0)
    assert scaled[-2].dtype == routed[-2].dtype

    _pre, _post, expert = build_moe_split_wrapper(model.model.layers[1], split_gate_up=True)
    assert expert._emmy_output_float32 is True
    combined = combine_routed_experts(
        hidden,
        scaled_gate(hidden),
        per_expert(lambda e, rows: expert(rows, *experts.gate_up_proj[e].chunk(2, dim=0), experts.down_proj[e])),
        num_experts=experts.gate_up_proj.shape[0],
    )
    assert torch.isfinite(combined).all()
    torch.testing.assert_close(combined, reference * 128.0, rtol=1e-5, atol=1e-5)

    _apply_exl3_laguna_routed_scale(model, exl3=True)

    assert sparse.gate is scaled_gate
    assert sparse.gate.router is original_gate


def test_exl3_laguna_shared_expert_uses_marked_float32_cone():
    """The late-layer shared activation can overflow in fp16; the marked graph keeps only
    that checkpoint-provenanced cone in fp32 and returns the residual in model dtype."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.trace.huggingface import (
        _apply_exl3_laguna_routed_scale,
        build_moe_split_wrapper,
        promote_shared_expert_float32,
    )
    from emmy.serving.gen_runner import trace_split

    cfg = _tiny_laguna_config(transformers)
    model = AutoModelForCausalLM.from_config(cfg).half().eval()
    _apply_exl3_laguna_routed_scale(model, exl3=True)
    _pre, post, _expert = build_moe_split_wrapper(
        model.model.layers[1],
        split_gate_up=True,
        float32_residual=True,
    )
    assert post._emmy_shared_expert_float32 is True
    with torch.no_grad():
        post_outputs = post(
            torch.zeros(2, cfg.hidden_size, dtype=torch.float16),
            torch.zeros(2, cfg.hidden_size, dtype=torch.float32),
        )
    assert len(post_outputs) == 3

    args = [
        torch.zeros(2, cfg.hidden_size, dtype=torch.float16),
        torch.zeros(2, cfg.hidden_size, dtype=torch.float32),
    ]
    graph = trace_split(post, args, None)
    shared = {}
    for node in graph.nodes.values():
        source = getattr(node.op, "source_path", "") or ""
        if "shared_experts" not in source:
            continue
        kind = next(name for name in ("gate", "up", "down") if source.endswith(f".{name}_proj.weight"))
        users = [graph.nodes[uid] for uid in graph.consumers(node.id) if isinstance(graph.nodes[uid].op, LinearOp)]
        assert len(users) == 1
        shared[kind] = users[0]
    assert set(shared) == {"gate", "up", "down"}
    assert {node.output.dtype.name for node in shared.values()} == {"f16"}

    promote_shared_expert_float32(graph)

    assert {node.output.dtype.name for node in shared.values()} == {"f32"}
    cone = set()
    queue = [shared["gate"].id, shared["up"].id]
    while queue:
        nid = queue.pop()
        if nid in cone or nid == shared["down"].id:
            continue
        cone.add(nid)
        queue.extend(graph.consumers(nid))
    assert cone
    assert {graph.nodes[nid].output.dtype.name for nid in cone} == {"f32"}
    assert graph.nodes[graph.outputs[0]].output.dtype.name == "f32"
    assert graph.nodes[graph.outputs[1]].output.dtype.name == "f16"
    assert graph.nodes[graph.outputs[2]].output.dtype.name == "f32"
    non_shared = [node for node in graph.nodes.values() if isinstance(node.op, LinearOp) and node not in shared.values()]
    assert non_shared
    assert {node.output.dtype.name for node in non_shared} == {"f16"}

    gate = torch.full((1,), 300.0, dtype=torch.float16)
    up = torch.full((1,), 300.0, dtype=torch.float16)
    assert not torch.isfinite(torch.nn.functional.silu(gate) * up).all()
    assert torch.isfinite(torch.nn.functional.silu(gate.float()) * up.float()).all()


def test_exl3_laguna_routed_down_uses_marked_float32_output():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.trace.huggingface import (
        _apply_exl3_laguna_routed_scale,
        build_moe_split_wrapper,
        moe_block_parts,
        promote_expert_output_float32,
    )
    from emmy.serving.gen_runner import trace_split

    cfg = _tiny_laguna_config(transformers)
    model = AutoModelForCausalLM.from_config(cfg).half().eval()
    _apply_exl3_laguna_routed_scale(model, exl3=True)
    _pre, _post, expert = build_moe_split_wrapper(model.model.layers[1], split_gate_up=True)
    assert expert._emmy_output_float32 is True
    _gate, experts = moe_block_parts(model.model.layers[1].mlp)
    w_gate, w_up = experts.gate_up_proj[0].chunk(2, dim=0)
    args = [torch.zeros(2, cfg.hidden_size, dtype=torch.float16), w_gate, w_up, experts.down_proj[0]]
    graph = trace_split(expert, args, None)

    weight = graph.nodes["w_down"]
    down = [graph.nodes[uid] for uid in graph.consumers(weight.id) if isinstance(graph.nodes[uid].op, LinearOp)]
    assert len(down) == 1
    assert graph.outputs == [down[0].id]
    assert down[0].output.dtype.name == "f16"

    promote_expert_output_float32(graph)
    assert down[0].output.dtype.name == "f32"

    graph.inputs.remove("w_down")
    with pytest.raises(RuntimeError, match="w_down graph input"):
        promote_expert_output_float32(graph)


def test_exl3_laguna_dense_and_sparse_blocks_preserve_float32_residuals():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.ir.frontend.ir import LinearOp
    from emmy.compiler.trace.huggingface import (
        _apply_exl3_laguna_routed_scale,
        build_attention_split_wrapper,
        build_moe_split_wrapper,
        promote_laguna_exl3_post_float32,
        promote_shared_expert_float32,
    )
    from emmy.serving.gen_runner import _retarget_constants, trace_split

    cfg = _tiny_laguna_config(transformers)
    model = AutoModelForCausalLM.from_config(cfg).half().eval()
    _apply_exl3_laguna_routed_scale(model, exl3=True)
    id_to_key = {
        id(tensor): path
        for path, tensor in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    }

    def trace_block(layer, *, sparse):
        block = model.model.layers[layer]
        wrappers = (
            build_moe_split_wrapper(block, split_gate_up=True, float32_residual=True)
            if sparse
            else (*build_attention_split_wrapper(block, float32_residual=True), None)
        )
        pre, post = wrappers[:2]
        pre_graph = trace_split(pre, [torch.zeros(2, cfg.hidden_size, dtype=torch.float32)], None)
        assert pre_graph.nodes[pre_graph.inputs[0]].output.dtype.name == "f32"
        assert {pre_graph.nodes[nid].output.dtype.name for nid in pre_graph.outputs} == {"f16"}

        post_graph = trace_split(
            post,
            [
                torch.zeros(2, cfg.num_attention_heads * cfg.head_dim, dtype=torch.float16),
                torch.zeros(2, cfg.hidden_size, dtype=torch.float32),
            ],
            None,
        )
        _retarget_constants(post_graph, post, id_to_key)
        promote_laguna_exl3_post_float32(post_graph, "sparse" if sparse else "dense")
        if sparse:
            promote_shared_expert_float32(post_graph)
        return post_graph

    dense = trace_block(0, sparse=False)
    sparse = trace_block(1, sparse=True)

    def linear_dtype(graph, suffix):
        weight = next(node for node in graph.nodes.values() if (getattr(node.op, "source_path", "") or "").endswith(suffix))
        users = [graph.nodes[uid] for uid in graph.consumers(weight.id) if isinstance(graph.nodes[uid].op, LinearOp)]
        assert len(users) == 1
        return users[0].output.dtype.name

    assert linear_dtype(dense, ".self_attn.o_proj.weight") == "f32"
    assert linear_dtype(dense, ".mlp.down_proj.weight") == "f32"
    assert [dense.nodes[nid].output.dtype.name for nid in dense.outputs] == ["f32"]
    assert linear_dtype(sparse, ".self_attn.o_proj.weight") == "f32"
    assert linear_dtype(sparse, ".mlp.shared_experts.down_proj.weight") == "f32"
    assert [sparse.nodes[nid].output.dtype.name for nid in sparse.outputs] == ["f32", "f16", "f32"]


def test_float32_residual_final_norm_returns_activation_dtype():
    import numpy as np

    torch = pytest.importorskip("torch")

    from emmy.serving.gen_runner import EmmyGenRunner

    runner = object.__new__(EmmyGenRunner)
    runner._norm = torch.nn.Identity()
    runner._residual_float32 = True
    runner._activation_dtype = torch.float16
    assert runner.residual_dtype == torch.float32
    result = runner.final_norm(np.ones((2, 4), dtype=np.float32))
    assert result.dtype == np.float16


def test_marked_shared_expert_requires_exact_checkpoint_provenance():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.trace.huggingface import (
        _apply_exl3_laguna_routed_scale,
        build_moe_split_wrapper,
        promote_shared_expert_float32,
    )
    from emmy.serving.gen_runner import trace_split

    cfg = _tiny_laguna_config(transformers)
    model = AutoModelForCausalLM.from_config(cfg).half().eval()
    _apply_exl3_laguna_routed_scale(model, exl3=True)
    _pre, post, _expert = build_moe_split_wrapper(model.model.layers[1], split_gate_up=True)
    graph = trace_split(post, [torch.zeros(2, cfg.hidden_size, dtype=torch.float16)] * 2, None)
    down = next(
        node for node in graph.nodes.values() if (getattr(node.op, "source_path", "") or "").endswith("shared_experts.down_proj.weight")
    )
    down.op = replace(down.op, source_path="shared_experts.missing.weight")
    with pytest.raises(RuntimeError, match="gate/up/down checkpoint provenance"):
        promote_shared_expert_float32(graph)


def test_unmarked_shared_expert_retains_model_dtype():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper
    from emmy.serving.gen_runner import trace_split

    cfg = _tiny_laguna_config(transformers)
    model = AutoModelForCausalLM.from_config(cfg).half().eval()
    _pre, post, expert = build_moe_split_wrapper(model.model.layers[1], split_gate_up=True)
    assert post._emmy_shared_expert_float32 is False
    assert expert._emmy_output_float32 is False
    graph = trace_split(post, [torch.zeros(2, cfg.hidden_size, dtype=torch.float16)] * 2, None)
    shared_linears = [
        graph.nodes[uid]
        for node in graph.nodes.values()
        if "shared_experts" in (getattr(node.op, "source_path", "") or "")
        for uid in graph.consumers(node.id)
    ]
    assert len(shared_linears) == 3
    assert {node.output.dtype.name for node in shared_linears} == {"f16"}


def test_exl3_routed_scale_leaves_other_architectures_untouched():
    from types import SimpleNamespace

    from emmy.compiler.trace.huggingface import _apply_exl3_laguna_routed_scale

    model = SimpleNamespace(config=SimpleNamespace(model_type="glm4_moe"), marker=object())
    marker = model.marker
    _apply_exl3_laguna_routed_scale(model, exl3=True)
    assert model.marker is marker


def test_precision_contracts_invalidate_old_pack_key(tmp_path, monkeypatch):
    from emmy.compiler.backend import pack
    from emmy.serving.gen_runner import _generation_precision_contract

    monkeypatch.setattr(pack, "_environment", lambda: {})
    old_key = {"kind": "gen-split", "model": "laguna", "quant_sha": "same-checkpoint"}
    contract = _generation_precision_contract("laguna", {"fmt": "exl3"})
    assert contract == "laguna-exl3-precision-v4"
    assert pack.pack_path(tmp_path, old_key) != pack.pack_path(tmp_path, {**old_key, "precision_contract": contract})
    gpt_oss_contract = _generation_precision_contract("gpt_oss", {"fmt": "mxfp4"})
    assert gpt_oss_contract == "gpt-oss-mxfp4-fp32-residual-v1"
    assert pack.pack_path(tmp_path, old_key) != pack.pack_path(tmp_path, {**old_key, "precision_contract": gpt_oss_contract})
    assert _generation_precision_contract("laguna", {"fmt": "fp8"}) is None
    assert _generation_precision_contract("gpt_oss", {"fmt": "fp8"}) is None
    assert _generation_precision_contract("glm4_moe", {"fmt": "exl3"}) is None


def test_gpt_oss_float32_residual_contract_prevents_late_layer_add_overflow():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper
    from emmy.serving.gen_runner import _combine_moe_output

    block = GptOssDecoderLayer(_tiny_gpt_oss_config(transformers), layer_idx=0).half().eval()
    block.self_attn.o_proj.weight.data.zero_()
    block.self_attn.o_proj.bias.data.zero_()
    pre, post, _expert = build_moe_split_wrapper(block, float32_residual=True)

    residual = torch.full((2, 64), 65_000.0, dtype=torch.float32)
    attn_out = torch.zeros((2, 64), dtype=torch.float16)
    with torch.no_grad():
        q, k, v = pre(residual)
        h, xn = post(attn_out, residual)
        routed = torch.full_like(xn, 1_000.0)
        got = _combine_moe_output(h, routed)

    assert {q.dtype, k.dtype, v.dtype, xn.dtype} == {torch.float16}
    assert h.dtype == got.dtype == torch.float32
    assert torch.isfinite(got).all()
    assert not torch.isfinite(h.half() + routed).all()


def test_combine_casts_fp32_router_scores():
    """Mixtral-family routers return fp32 scores; the combine must cast them to the activation
    dtype or ``index_add_`` crashes under the forced-fp16 serving lane."""
    torch = pytest.importorskip("torch")

    from emmy.serving.gen_runner import combine_routed_experts

    torch.manual_seed(0)
    xn = torch.randn(5, 8, dtype=torch.float16)
    scores = torch.rand(5, 2, dtype=torch.float32)
    indices = torch.randint(0, 4, (5, 2))
    out = combine_routed_experts(xn, (None, scores, indices), per_expert(lambda e, rows: rows * (e + 1)), num_experts=4)
    assert out.dtype == torch.float16
    ref = torch.zeros_like(xn)
    for t in range(5):
        for j in range(2):
            ref[t] += (xn[t] * (indices[t, j].item() + 1)) * scores[t, j].to(torch.float16)
    assert torch.allclose(out, ref, atol=1e-2)


def test_a_softmax_topk_router_routes_through_the_engines_fused_topk():
    """A plain softmax top-k router hands its logits to the engine's fused top-k and picks what the router picks;
    the routed combine takes the fused top-k's int32 indices."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.serving.gen_runner import EmmyGenRunner, combine_routed_experts, serving_router

    def fused_topk(hidden, logits, k, renormalize):  # vLLM's fused_topk contract: float32 weights, int32 ids
        assert hidden.shape[0] == logits.shape[0]
        weights, ids = torch.topk(torch.softmax(logits.float(), dim=-1), k)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, ids.to(torch.int32), ids.to(torch.int32)

    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(hidden_size=16, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True)
    gate = Qwen3MoeTopKRouter(config)
    torch.nn.init.normal_(gate.weight)
    moe = {"gate": serving_router(gate, torch.float32), "softmax_topk": True}
    runner = EmmyGenRunner.__new__(EmmyGenRunner)
    runner._softmax_topk = fused_topk
    xn = torch.randn(5, 16)

    _, scores, indices = runner._route(moe, xn, None)
    _, want_scores, want_indices = gate(xn)
    assert indices.dtype == torch.int32
    torch.testing.assert_close(indices.long(), want_indices, rtol=0, atol=0)
    torch.testing.assert_close(scores, want_scores)
    out = combine_routed_experts(xn, (None, scores, indices), per_expert(lambda e, rows: rows * (e + 1)), num_experts=8)
    want = combine_routed_experts(xn, (None, want_scores, want_indices), per_expert(lambda e, rows: rows * (e + 1)), num_experts=8)
    torch.testing.assert_close(out, want)


def test_marked_moe_contributions_preserve_the_float32_residual():
    """Large routed and shared terms remain finite in Laguna's float32 residual stream."""
    torch = pytest.importorskip("torch")

    from emmy.serving.gen_runner import _combine_moe_output, _combine_slot_partials, combine_routed_experts

    xn = torch.zeros(1, 1, dtype=torch.float16)
    scores = torch.tensor([[128.0, 128.0]], dtype=torch.float32)
    indices = torch.tensor([[0, 1]])
    partials = torch.tensor([[1024.0], [-1024.0]], dtype=torch.float16)
    gated = (None, scores, indices)

    def run_expert(expert, rows):
        return partials[expert].expand_as(rows)

    # The model-dtype lane weighs and sums in float32 and rounds once: products past the fp16 range still cancel.
    plain = combine_routed_experts(xn, gated, per_expert(run_expert), num_experts=2)
    torch.testing.assert_close(plain, torch.zeros_like(xn), rtol=0, atol=0)
    routed = combine_routed_experts(xn, gated, per_expert(run_expert), num_experts=2, accumulate_float32=True)
    slots = _combine_slot_partials(scores, partials, xn.dtype, accumulate_float32=True)

    torch.testing.assert_close(routed, torch.zeros_like(xn, dtype=torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(slots, torch.zeros_like(xn, dtype=torch.float32), rtol=0, atol=0)

    h = torch.tensor([[1000.0]], dtype=torch.float32)
    shared = torch.tensor([[73000.0]], dtype=torch.float32)
    routed = torch.tensor([[-1000.0]], dtype=torch.float32)
    result = _combine_moe_output(h, routed, shared)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, torch.tensor([[73000.0]], dtype=torch.float32), rtol=0, atol=0)


def test_routing_histogram_counts_persistent_input_slice_selections():
    torch = pytest.importorskip("torch")

    from emmy.serving.gen_runner import EmmyGenRunner

    runner = EmmyGenRunner.__new__(EmmyGenRunner)
    runner._routing_histogram_counts = torch.zeros(2, 4, dtype=torch.int64)
    runner._routing_histogram_interval = 0
    runner._routing_histogram_calls = 0
    runner._moe = [
        {"local_layer": 0, "layer": 10, "num_experts": 4, "top_k": 2},
        {"local_layer": 1, "layer": 11, "num_experts": 3, "top_k": 2},
    ]

    runner._record_routing(runner._moe[0], torch.tensor([[1, 3], [1, 2]]))
    runner._record_routing(runner._moe[1], torch.tensor([[0, 2]]))

    assert runner.routing_histogram() == {
        "event": "emmy_routing_histogram",
        "layers": [
            {"layer": 10, "num_experts": 4, "top_k": 2, "total_selections": 4, "selections": [0, 2, 1, 1]},
            {"layer": 11, "num_experts": 3, "top_k": 2, "total_selections": 2, "selections": [1, 0, 1]},
        ],
    }
    runner.routing_histogram(reset=True)
    assert runner._routing_histogram_counts.count_nonzero() == 0


def test_moe_block_parts_rejects_dense_mlp():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import moe_block_parts

    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config).eval()
    assert moe_block_parts(model.model.layers[0].mlp) is None


def test_flat_qk_norm_pre_matches_eager_projection():
    """OLMoE normalizes the FLAT q/k projections BEFORE the head reshape (norm width == the
    projection width, not head_dim) — the pre carve must reproduce that placement."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper

    torch.manual_seed(0)
    cfg = _tiny_olmoe_config(transformers)
    block = OlmoeDecoderLayer(cfg, layer_idx=0).eval()
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.2)
    pre, _, _ = build_moe_split_wrapper(block)

    t, hd = 5, block.self_attn.head_dim
    nh = block.self_attn.q_proj.out_features // hd
    hidden = torch.randn(t, cfg.hidden_size)
    with torch.no_grad():
        q2, k2, _ = pre(hidden)
        hn = block.input_layernorm(hidden)
        q_ref = block.self_attn.q_norm(block.self_attn.q_proj(hn))
        k_ref = block.self_attn.k_norm(block.self_attn.k_proj(hn))
    assert torch.allclose(q2, q_ref, atol=1e-6)
    assert torch.allclose(k2, k_ref, atol=1e-6)
    assert q2.shape == (t, nh * hd)


# ===================================================================
# EXL3 (trellis-coded) experts: the checkpoint's per-expert MODULES, gate/up kept SEPARATE
# (each coded linear carries its own input-side channel vector), and the E-stacked store the
# expert programs feed from.
# ===================================================================


def test_expert_slot_maps_both_expert_layouts():
    """The v5 E-stacked params and the per-expert-module (EXL3) lineage land on the same input
    names; a shared expert is NOT a routed expert tensor."""
    from emmy.compiler.trace.huggingface import _expert_slot

    assert _expert_slot("model.layers.3.mlp.experts.gate_up_proj") == (3, "w_gate_up", None)
    assert _expert_slot("model.layers.3.mlp.experts.gate_up_proj_blocks") == (3, "w_gate_up", None)
    assert _expert_slot("model.layers.3.mlp.experts.down_proj_scales") == (3, "w_down_scale", None)
    assert _expert_slot("model.layers.3.mlp.experts.7.gate_proj.trellis") == (3, "w_gate", 7)
    assert _expert_slot("model.layers.3.mlp.experts.7.up_proj.suh") == (3, "w_up_suh", 7)
    assert _expert_slot("model.layers.3.mlp.experts.7.down_proj.svh") == (3, "w_down_svh", 7)
    assert _expert_slot("model.layers.3.mlp.shared_experts.gate_proj.trellis") is None
    assert _expert_slot("model.layers.3.self_attn.q_proj.trellis") is None


def test_laguna_checkpoint_names_map_to_builtin_transformers_modules():
    from emmy.compiler.trace.huggingface import _checkpoint_to_model_key

    assert _checkpoint_to_model_key("model.layers.3.mlp.shared_expert.gate_proj.weight") == (
        "model.layers.3.mlp.shared_experts.gate_proj.weight"
    )
    assert _checkpoint_to_model_key("model.layers.3.mlp.experts.e_score_correction_bias") == (
        "model.layers.3.mlp.gate.e_score_correction_bias"
    )


@pytest.mark.parametrize("rows", [2, 4, 8, 16])
def test_every_offered_row_of_a_slot_program_binds(rows):
    """What the schedule offers the one kernel of a slot program, the binder builds, on every split of its reduction
    the cut offers: no refusal, and no name the kernel reads unbound. A program the binder fails is a width the
    runner boots without."""
    from importlib import import_module

    import torch

    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
    from emmy.compiler.pipeline.fork import iter_leaves
    from emmy.compiler.pipeline.passes.tile._split import split_forks
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from emmy.compiler.trace.huggingface import build_moe_slots_wrapper, build_moe_split_wrapper
    from emmy.serving.gen_runner import trace_split
    from tests.compiler.helpers import binder_refusal, tile_shapes
    from tests.serving.helpers import olmoe_model

    classic_forks = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").classic_forks
    ctx = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")
    layer = olmoe_model(1).model.layers[0]
    experts = layer.mlp.experts
    example = (torch.zeros(rows, 64), torch.zeros(rows, 2, dtype=torch.int64), experts.gate_up_proj.detach(), experts.down_proj.detach())
    graph = trace_split(build_moe_slots_wrapper(build_moe_split_wrapper(layer)[2]), example, None)

    def kernels(*cut):
        lowered = Pipeline.build([*LOOP_PASSES, "tile/lift", *cut]).run(graph, ctx=ctx)
        return [node for node in lowered.nodes.values() if isinstance(node.op, TileOp)]

    (fused,) = kernels()
    splits = [fork.knobs for fork in split_forks(None, fused)]
    assert len(splits) > 1
    refused = []
    for split in splits:
        with pinned_knobs({"PLACE": "fuse", **split}):
            for root in kernels("tile/cut"):
                kernel, seen = root.op, set()
                for leaf in iter_leaves(classic_forks(kernel, kernel.knobs, ctx, node=root.id)):
                    shapes = tile_shapes(leaf, sorted(kernel.family_sites["TILE"]))
                    row = (shapes, *((key, str(value)) for key, value in leaf.knobs.items() if not key.startswith("TILE")))
                    if row not in seen:
                        seen.add(row)
                        refused += [(split, refusal)] if (refusal := binder_refusal(leaf, root)) is not None else []
                assert seen
    assert refused == []


def test_split_gate_up_expert_wrapper_matches_the_merged_form():
    """``split_gate_up`` takes gate and up as separate forward args — the EXL3 shape, where the
    merged weight has no single activation-side basis. Same math as the chunk-half form."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeDecoderLayer

    from emmy.compiler.trace.huggingface import build_moe_split_wrapper, moe_block_parts

    torch.manual_seed(0)
    cfg = _tiny_glm4_moe_config(transformers)
    block = Glm4MoeDecoderLayer(cfg, layer_idx=1).eval()
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.2)
    _, _, merged = build_moe_split_wrapper(block)
    _, _, split = build_moe_split_wrapper(block, split_gate_up=True)
    _gate, experts = moe_block_parts(block.mlp)

    x = torch.randn(5, cfg.hidden_size)
    w_gate_up, w_down = experts.gate_up_proj[0], experts.down_proj[0]
    w_gate, w_up = w_gate_up.chunk(2, dim=0)
    with torch.no_grad():
        torch.testing.assert_close(split(x, w_gate, w_up, w_down), merged(x, w_gate_up, w_down))


def _exl3_moe_checkpoint(dirpath, cfg, *, routing_bias=None, omit_routing_bias=False, expert_rates=None):
    """A tiny GLM-MoE EXL3 checkpoint: every layer linear trellis-coded (the routed experts as
    per-expert modules, the way the real checkpoint stores them), norms / router / embeddings
    fp16. ``expert_rates`` gives each expert its gate, up and down rates, under the ``mul1`` codebook; without it every
    expert is stored at 2 bits. Returns the decoded reference state dict, keyed as the checkpoint stores it."""
    import json

    import numpy as np
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_config(cfg).to(torch.float16).eval()
    if routing_bias is not None:
        # Make expert choice depend only on the nonzero correction bias.  This gives the loader
        # test below a deterministic routing-parity assertion, not merely a tensor-presence pin.
        model.model.layers[1].mlp.gate.weight.data.zero_()
        model.model.layers[1].mlp.gate.e_score_correction_bias.copy_(routing_bias)
    tensors: dict = {}
    ref: dict = {}
    for name, t in model.state_dict().items():
        t = t.detach().cpu()
        if name.endswith(".weight") and t.ndim == 2 and ".layers." in name and "mlp.gate.weight" not in name:
            n, k = t.shape
            coded, dec = exl3_linear_tensors(name[: -len(".weight")], n, k)
            tensors.update(coded)
            ref[name] = torch.from_numpy(np.ascontiguousarray(dec))
        else:
            checkpoint_name = name
            if name.endswith(".mlp.gate.e_score_correction_bias"):
                checkpoint_name = name.replace(".mlp.gate.", ".mlp.experts.")
                if omit_routing_bias:
                    ref[name] = t
                    continue
            tensors[checkpoint_name] = t
            ref[name] = t
    # The v5 3-D expert params never appear in an EXL3 checkpoint — it stores per-expert modules.
    per_expert = {}
    for key in [k for k in tensors if ".experts." in k and k.split(".")[-2].endswith("_proj")]:
        per_expert[key] = tensors.pop(key)
    for key in [k for k in list(tensors) + list(ref) if ".experts." in k and k.endswith(("gate_up_proj", "down_proj"))]:
        tensors.pop(key, None)
        ref.pop(key, None)
    for e in range(cfg.n_routed_experts):
        for layer in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
            for i, (proj, (n, k)) in enumerate(
                (
                    ("gate_proj", (cfg.moe_intermediate_size, cfg.hidden_size)),
                    ("up_proj", (cfg.moe_intermediate_size, cfg.hidden_size)),
                    ("down_proj", (cfg.hidden_size, cfg.moe_intermediate_size)),
                )
            ):
                base = f"model.layers.{layer}.mlp.experts.{e}.{proj}"
                rate = {"K": expert_rates[e][i], "cb": 2} if expert_rates else {}
                coded, dec = exl3_linear_tensors(base, n, k, **rate)
                tensors.update(coded)
                ref[base + ".weight"] = torch.from_numpy(np.ascontiguousarray(dec))
    save_file({k: v.clone() for k, v in tensors.items()}, str(dirpath / "model.safetensors"))
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {"quant_method": "exl3", "version": "0.0.5", "bits": 2.0}
    (dirpath / "config.json").write_text(json.dumps(cfg_dict))
    return ref


def _mxfp4_gpt_oss_checkpoint(dirpath, cfg):
    """A tiny native-MXFP4 checkpoint plus its decoded architecture-twin expert values."""
    import json

    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    from emmy.compiler.loader.quant import decode_mxfp4

    model = AutoModelForCausalLM.from_config(cfg).to(torch.float16).eval()
    tensors = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    decoded = {}
    for layer in range(cfg.num_hidden_layers):
        base = f"model.layers.{layer}.mlp.experts."
        for leaf in ("gate_up_proj", "down_proj"):
            logical = tensors.pop(base + leaf)
            experts, in_features, out_features = logical.shape
            codes = (
                (
                    torch.arange(experts * out_features * in_features, dtype=torch.int64).reshape(experts, out_features, in_features)
                    + layer * 3
                )
                .remainder(16)
                .to(torch.uint8)
            )
            pairs = codes.reshape(experts, out_features, in_features // 32, 16, 2)
            blocks = pairs[..., 0] | (pairs[..., 1] << 4)
            scales = torch.full((experts, out_features, in_features // 32), 127, dtype=torch.uint8)
            tensors[base + leaf + "_blocks"] = blocks
            tensors[base + leaf + "_scales"] = scales
            decoded[base + leaf] = torch.from_numpy(decode_mxfp4(blocks.numpy(), scales.numpy())).to(torch.float16)
        for leaf in ("gate_up_proj_bias", "down_proj_bias"):
            bias = tensors[base + leaf]
            bias.copy_(torch.arange(bias.numel(), dtype=torch.float32).reshape(bias.shape).mul_(0.125).to(bias.dtype))
            decoded[base + leaf] = bias.clone()

    save_file(tensors, str(dirpath / "model.safetensors"))
    config = cfg.to_dict()
    config["quantization_config"] = {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}
    (dirpath / "config.json").write_text(json.dumps(config))
    return decoded


def test_load_quantized_twin_decodes_native_mxfp4_experts(tmp_path):
    """Whole-model eager/reference loading must not leave random logical expert weights."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import load_quantized_twin

    cfg = _tiny_gpt_oss_config(transformers)
    expected = _mxfp4_gpt_oss_checkpoint(tmp_path, cfg)
    model = load_quantized_twin(tmp_path, torch.float16)
    state = model.state_dict()

    for name, value in expected.items():
        assert not state[name].is_meta
        torch.testing.assert_close(state[name], value, rtol=0, atol=0)


def test_load_quantized_layer_twin_materializes_native_mxfp4_experts(tmp_path):
    """A shard-streamed selected-layer eager reference must attach decoded expert values."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import load_quantized_layer_twin

    cfg = _tiny_gpt_oss_config(transformers)
    expected = _mxfp4_gpt_oss_checkpoint(tmp_path, cfg)
    layer = 1
    model = load_quantized_layer_twin(tmp_path, torch.float16, layer)
    state = model.state_dict()

    prefix = f"model.layers.{layer}.mlp.experts."
    for leaf in ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias"):
        name = prefix + leaf
        assert not state[name].is_meta
        assert state[name].is_contiguous()
        torch.testing.assert_close(state[name], expected[name], rtol=0, atol=0)


def test_load_quantized_split_preserves_nonzero_laguna_router_bias(tmp_path):
    """The real EXL3 source spelling aliases onto the built-in router without losing routing."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter

    from emmy.compiler.trace.huggingface import load_quantized_split

    cfg = _tiny_glm4_moe_config(transformers)
    correction = torch.tensor([-0.25, 0.75, 0.125, 0.5], dtype=torch.float32)
    ref = _exl3_moe_checkpoint(tmp_path, cfg, routing_bias=correction)
    model, _store = load_quantized_split(tmp_path, torch.float16, compress_trunk=True)
    loaded = model.model.layers[1].mlp.gate

    reference = Glm4MoeTopkRouter(cfg).eval()
    reference.weight.data.copy_(ref["model.layers.1.mlp.gate.weight"])
    reference.e_score_correction_bias.copy_(ref["model.layers.1.mlp.gate.e_score_correction_bias"])
    hidden = torch.randn(6, cfg.hidden_size, dtype=torch.float16)
    with torch.no_grad():
        expected = reference(hidden)
        actual = loaded(hidden)

    torch.testing.assert_close(loaded.e_score_correction_bias, correction, rtol=0, atol=0)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def test_the_serving_router_keeps_its_selection_bias_float32():
    """Transformers keeps a router's correction bias float32 whatever the model dtype. A float16 copy
    rounds 9.003 and 9.001 both to 9.0 — enough to change which experts make the top-k."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter

    from emmy.serving.gen_runner import serving_router

    gate = Glm4MoeTopkRouter(_tiny_glm4_moe_config(transformers)).eval()
    gate.e_score_correction_bias.copy_(torch.tensor([9.0, 9.003, 9.001, 0.0]))  # zero weight: the bias alone picks
    router = serving_router(gate, torch.float16)

    assert router.weight.dtype == torch.float16
    torch.testing.assert_close(router.e_score_correction_bias, gate.e_score_correction_bias, rtol=0, atol=0)
    with torch.no_grad():
        _logits, _weights, indices = router(torch.randn(3, gate.hidden_dim, dtype=torch.float16))
    assert all(sorted(row) == [1, 2] for row in indices.tolist())


def test_load_quantized_split_rejects_missing_laguna_router_bias(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import load_quantized_split

    cfg = _tiny_glm4_moe_config(transformers)
    correction = torch.tensor([-0.25, 0.75, 0.125, 0.5], dtype=torch.float32)
    _exl3_moe_checkpoint(tmp_path, cfg, routing_bias=correction, omit_routing_bias=True)
    with pytest.raises(ValueError, match="missing routing correction bias"):
        load_quantized_split(tmp_path, torch.float16, compress_trunk=True)


def test_load_quantized_split_keeps_exl3_experts_coded(tmp_path):
    """The serving load: the dense trunk DECODES to values on the twin (it binds off the module,
    which has no checkpoint path), while each routed expert keeps its packed codes — stacked
    E-leading, with full padded channel vectors matching the generic speller's inputs."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import load_quantized_split

    cfg = _tiny_glm4_moe_config(transformers)
    torch.manual_seed(0)
    ref = _exl3_moe_checkpoint(tmp_path, cfg)
    model, store = load_quantized_split(tmp_path, torch.float16)

    assert store["fmt"] == "exl3"
    assert store["codebooks"] == {1: {"w_gate": 0, "w_up": 0, "w_down": 0}}
    layer = store["layers"][1]
    e = cfg.n_routed_experts
    # Both extents are under one Hadamard block here, so the codes sit at the 128-padded shape.
    assert tuple(layer["w_gate"].shape) == (e, 8, 8, 32) and layer["w_gate"].dtype == torch.int16
    assert tuple(layer["w_gate_suh"].shape) == (e, 128)
    assert tuple(layer["w_gate_svh"].shape) == (e, 128)
    assert tuple(layer["w_down"].shape) == (e, 8, 8, 32)
    assert tuple(layer["w_down_svh"].shape) == (e, 128)
    assert model.model.layers[1].mlp.experts.gate_up_proj.is_meta  # experts never load onto the twin

    sd = model.state_dict()
    for key in ("model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.shared_experts.gate_proj.weight"):
        assert not sd[key].is_meta
        torch.testing.assert_close(sd[key], ref[key], rtol=0, atol=0)


#: Gate, up and down rates of the tiny checkpoint's four experts: two rate profiles hold two experts and one, a third
#: spends the first one's rates on other projections.
_MIXED_RATES = [(2, 2, 2.5), (2.5, 2.5, 2), (2, 2, 2.5), (3, 3, 2.5)]


def _host_runner(monkeypatch, model, store):
    """The generative runner over a split load, its programs traced and spelled as serving compiles them and run on
    the NumPy backend in place of the card."""
    import torch

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.graph import Graph
    from emmy.compiler.loader.binder import bind_constants
    from emmy.compiler.loader.quant import spell_trellis_inputs
    from emmy.serving import gen_runner, roofline

    class Program:
        def __init__(self, graph):
            self.graph = graph
            self.input_names, self.output_names = graph.inputs, graph.outputs
            self.program = SimpleNamespace(plan=SimpleNamespace(launches=[]), alias_buffer=lambda *_: None, executor=self)

        def __call__(self, inputs):
            feed = bind_constants(self.graph, {}) | {name: tensor.numpy() for name, tensor in inputs.items()}
            result, _ = NumpyBackend().run(self.graph, input_data=feed)
            return torch.from_numpy(np.array(result.outputs[self.graph.outputs[0]]))

    def spelled(wrapper, example_args, argnames, dtype, *, trellis_specs=None, paged_inputs=None, plan=None, **_):
        if plan is not None:
            return Program(plan), plan
        graph = gen_runner.trace_split(wrapper, tuple(example_args), None) if trellis_specs else Graph()
        if trellis_specs:
            spell_trellis_inputs(graph, trellis_specs)
            graph.paged = {name: (0, 1, slots) for name, slots in paged_inputs or ()}
        return Program(graph), graph

    monkeypatch.setattr(gen_runner, "_compile_split", spelled)
    monkeypatch.setattr(roofline, "audit_boot_programs", lambda *args, **kwargs: {})
    runner = gen_runner.EmmyGenRunner.from_model(model, expert_store=store, decode_bucket=0)
    runner._dev_ready = True  # what ``_ensure_device`` places on the card stays on the host here
    runner._program = Program

    def launch(stack, xn, take, counts):
        one, rows = runner._expert_tiers[stack["group"]]["one"], iter(xn[take])
        outputs = [
            one({"x": next(rows)[None], **{n: t[e] for n, t in stack["inputs"].items()}})
            for e, count in enumerate(counts)
            for _ in range(count)
        ]
        return torch.cat(outputs), torch.arange(len(outputs))

    def run_slots(slots, xn, scores, shared):
        inputs = {"x": xn, "sel": runner._slot_sel}
        if "scores" in slots.graph.inputs:
            return slots(slots.stacks | inputs | {"scores": scores, "shared": shared})
        runner._slot_partials.copy_(slots(slots.stacks | inputs))

    monkeypatch.setattr(runner, "_launch_experts", launch)
    monkeypatch.setattr(runner, "_run_slots", run_slots)
    return runner


def _mixed_rate_runner(tmp_path, monkeypatch, rates=_MIXED_RATES, stream=False):
    """The host runner over a checkpoint whose experts differ in rate inside one layer, one expert per entry of
    ``rates``. With ``stream`` the load holds the experts' shapes alone, as under an expert budget. Returns it with the
    split load's store and the decoded reference weights."""
    from functools import partial

    import torch
    import transformers

    from emmy.compiler.trace.huggingface import load_quantized_split

    cfg = _tiny_glm4_moe_config(transformers)
    cfg.n_routed_experts = len(rates)
    torch.manual_seed(0)
    ref = _exl3_moe_checkpoint(tmp_path, cfg, expert_rates=rates)
    model, store = load_quantized_split(tmp_path, torch.float16, experts="meta" if stream else True)
    if stream:
        store["read"] = partial(load_quantized_split, tmp_path, torch.float16, trunk=False)
    return _host_runner(monkeypatch, model, store), store, ref, cfg


def _lend_slot_stacks(runner, moe, num_experts, top_k, hidden):
    """Give a layer its fixed-slot programs over its own stacks, as ``_ensure_device`` does on the card."""
    import torch

    from emmy.serving.gen_runner import _expert_stacks

    def at_every_expert(stack):
        """A profile's stack at the every-expert length its program was compiled for, the channel vectors past the
        profile's own experts NaN: a pick that read one would show."""
        rest = torch.full((num_experts - len(stack), *stack.shape[1:]), float("nan") if stack.is_floating_point() else 0)
        return torch.cat([stack, rest.to(stack.dtype)])

    for stack in _expert_stacks(moe):
        slots = runner._expert_tiers[stack["group"]]["slots"]["plan"]
        assert slots.nodes["w_down"].output.shape[0].as_static() == num_experts
        stack["slots"] = runner._program(slots)
        stack["slots"].stacks = {n: at_every_expert(t) for n, t in stack["inputs"].items()}
    runner._slot_sel = torch.zeros(top_k, dtype=torch.int64)
    runner._slot_partials = torch.empty(top_k, hidden, dtype=torch.float16)


def _assert_both_dispatches_serve(runner, moe, ref, cfg, pairs, monkeypatch):
    """The routed dispatch and the fixed-slot decode each combine a row per pair of picks as the experts on their
    decoded weights do."""
    import torch

    assert cfg.num_experts_per_tok == 2
    indices = torch.tensor(pairs)
    scores = torch.rand(len(pairs), 2, dtype=torch.float16)
    xn = torch.randn(len(pairs), cfg.hidden_size, dtype=torch.float16)

    def expert(e, x):
        gate, up, down = (ref[f"model.layers.1.mlp.experts.{e}.{proj}_proj.weight"].float() for proj in ("gate", "up", "down"))
        return down @ (torch.nn.functional.silu(gate @ x) * (up @ x)) * cfg.routed_scaling_factor

    expected = torch.stack(
        [
            sum(w * expert(e, x) for w, e in zip(row, picks, strict=True))
            for row, picks, x in zip(scores.float(), pairs, xn.float(), strict=True)
        ]
    )
    tolerance = {"rtol": 1e-2, "atol": 1e-2 * float(expected.abs().max())}

    monkeypatch.setattr(runner, "_route", lambda moe, x, token_ids: (scores[: len(x)], indices[: len(x)]))
    routed = runner._moe_combine(moe, xn)
    torch.testing.assert_close(routed.float(), expected, **tolerance)

    for row in range(len(pairs)):
        monkeypatch.setattr(runner, "_route", lambda moe, x, token_ids, row=row: (scores[row : row + 1], indices[row : row + 1]))
        slot = runner._moe_combine_slots(moe, xn[row : row + 1])
        torch.testing.assert_close(slot.float(), expected[row : row + 1], **tolerance)


def test_a_layer_whose_experts_differ_in_rate_serves_each_expert_at_its_own(tmp_path, monkeypatch):
    """Experts at different rates share no code shape, so the loader stacks one tensor set per rate profile and the
    runner compiles one program set per profile. Both the routed dispatch and the fixed-slot decode combine every row's
    picks as the experts on their decoded weights do, whichever profile holds each pick."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    runner, store, ref, cfg = _mixed_rate_runner(tmp_path, monkeypatch)
    assert 1 not in store["layers"]
    assert [experts for experts, _ in store["profiles"][1]] == [[0, 2], [1], [3]]
    assert [tuple(inputs[n].shape[-1] for n in ("w_gate", "w_up", "w_down")) for _, inputs in store["profiles"][1]] == [
        (32, 32, 40),
        (40, 40, 32),
        (48, 48, 40),
    ]
    (moe,) = (m for m in runner._moe if m is not None)
    assert moe["num_experts"] == cfg.n_routed_experts and [p["group"] for p in moe["profiles"]] == [0, 1, 2]

    # Every pair of experts in both orders, so a row's picks fall in one profile or in two.
    pairs = [(a, b) for a in range(4) for b in range(4) if a != b]
    _lend_slot_stacks(runner, moe, cfg.n_routed_experts, 2, cfg.hidden_size)
    _assert_both_dispatches_serve(runner, moe, ref, cfg, pairs, monkeypatch)


def _mixed_qwen4_exp_runner(tmp_path, monkeypatch):
    """The host runner over a two-layer Qwen4Exp checkpoint, its first layer at one rate and its second mixed. Returns
    it with the decoded reference weights and the tiny text config."""
    import json

    import torch
    import transformers
    from safetensors.torch import save_file

    from emmy.compiler.trace.huggingface import load_quantized_split
    from tests.serving.helpers import QWEN4_EXP_TINY

    torch.manual_seed(0)
    text = QWEN4_EXP_TINY | {"num_hidden_layers": 2, "layer_types": ["linear_attention"] * 2, "ple_layer_ids": []}
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    cfg = transformers.Qwen4ExpConfig(text_config=text, vision_config=vision)
    model = transformers.Qwen4ExpForConditionalGeneration(cfg).half()
    tensors = {n: t.clone() for n, t in model.state_dict().items() if ".experts." not in n}
    h, inter = text["hidden_size"], text["moe_intermediate_size"]
    ref = {}
    for layer, rates in enumerate(([_MIXED_RATES[0]] * 4, _MIXED_RATES)):
        for e, expert_rates in enumerate(rates):
            for proj, shape, rate in zip(("gate", "up", "down"), ((inter, h), (inter, h), (h, inter)), expert_rates, strict=True):
                base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}_proj"
                coded, decoded = exl3_linear_tensors(base, *shape, K=rate, cb=2)
                tensors |= coded
                ref[layer, e, proj] = torch.from_numpy(np.array(decoded)).float()
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict() | {"quantization_config": {"quant_method": "exl3"}}, default=str))

    runner = _host_runner(monkeypatch, *load_quantized_split(tmp_path, torch.float16, hosted_by_engine=True))
    return runner, ref, text


def test_a_mixed_rate_layer_combines_its_own_partials_where_a_uniform_one_sums_its_picks(tmp_path, monkeypatch):
    """A Qwen4Exp layer of one rate runs the slot program that sums its own picks. A rate profile holds only some of a
    row's picks, so its program returns their partials, also where another layer holds the profile's rates throughout."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen4_exp")

    runner, ref, text = _mixed_qwen4_exp_runner(tmp_path, monkeypatch)
    h = text["hidden_size"]
    uniform, mixed = runner._moe
    assert "profiles" not in uniform and [p["experts"] for p in mixed["profiles"]] == [[0, 2], [1], [3]]

    def sums(stack):
        return "scores" in runner._expert_tiers[stack["group"]]["slots"]["plan"].inputs

    assert sums(uniform) and not any(sums(p) for p in mixed["profiles"])

    def expert(layer, e, x):
        gate, up, down = (ref[layer, e, proj] for proj in ("gate", "up", "down"))
        return down @ (torch.nn.functional.silu(gate @ x) * (up @ x))

    pairs = [(a, b) for a in range(4) for b in range(4) if a != b]
    xn, shared = (torch.randn(len(pairs), h, dtype=torch.float16) for _ in range(2))
    scores = torch.rand(len(pairs), 2, dtype=torch.float16)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(runner, "_route", lambda moe, x, token_ids: (scores, torch.tensor(pairs)))
    for layer, moe in enumerate(runner._moe):
        _lend_slot_stacks(runner, moe, 4, 2, h)
        rows = zip(scores.float(), pairs, xn.float(), shared.float(), strict=True)
        expected = torch.stack([s + sum(w * expert(layer, e, x) for w, e in zip(row, picks, strict=True)) for row, picks, x, s in rows])
        routed = runner._moe_combine_slots(moe, xn, shared=shared)
        torch.testing.assert_close(routed.float(), expected, rtol=1e-2, atol=1e-2 * float(expected.abs().max()))


@pytest.mark.parametrize("qwen4_exp", [False, True])
def test_the_expert_twins_are_the_programs_a_mixed_rate_layer_compiles(tmp_path, monkeypatch, qwen4_exp):
    """A golden's rows reach serving only where a twin is the program serving compiles, so the twins captured from the
    config and the allocation file alone are the runner's own expert programs, one set per rate profile. On a Qwen4Exp
    checkpoint a profile of the mixed layer has the slot twin that returns partials, and only the layer of one rate has
    the one that sums its picks."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen4_exp")
    import json

    from safetensors.torch import load_file

    from emmy.compiler.pipeline.search.golden.format import program_text
    from emmy.serving.twins import capture_twin_graphs

    runner = (_mixed_qwen4_exp_runner if qwen4_exp else _mixed_rate_runner)(tmp_path, monkeypatch)[0]
    storage = {}
    for key, tensor in load_file(str(tmp_path / "model.safetensors")).items():
        base, leaf = key.rsplit(".", 1)
        if leaf in ("trellis", "suh", "svh", "mul1"):
            entry = storage.setdefault(base, {"quant_format": "exl3", "stored_tensors": {}})
            entry["stored_tensors"][key] = {"shape": list(tensor.shape)}
            if leaf == "trellis":
                rate = tensor.shape[-1] / 16
                entry["bits_per_weight"] = int(rate) if rate.is_integer() else rate
    (tmp_path / "quantization_config.json").write_text(json.dumps({"tensor_storage": storage}))

    graphs = capture_twin_graphs(str(tmp_path), decode_bucket=1, prefill_bucket=0)
    profiles = {"2-2-2.5", "2.5-2.5-2", "3-3-2.5"}
    slots = {name for name in graphs if name.startswith("expert-slots")}
    if qwen4_exp:
        assert slots == {"expert-slots@b2-2-2.5"} | {f"expert-slots-partials@b{rates}" for rates in profiles}
    else:
        assert slots == {f"expert-slots-sparse-homogeneous@b{rates}" for rates in profiles}

    def programs(*families):
        return {program_text(graph) for name, graph in graphs.items() if name.startswith(families)}

    tiers = runner._expert_tiers
    assert programs("expert1", "expert256") == {program_text(tier[width].graph) for tier in tiers for width in ("one", "m256")}
    assert programs("expert-slots") == {program_text(tier["slots"]["plan"]) for tier in tiers}


def test_a_slots_plan_asks_for_the_memory_of_the_stack_it_reads():
    """A rate profile's stack is shorter than the one its slot program was compiled for: the runtime's layout then asks
    for that stack's bytes and leaves every other buffer as it was."""
    import json

    from emmy import emmy_runtime
    from emmy.compiler.backend.plan import plan_from_graph, plan_to_dict
    from emmy.compiler.context import Context
    from emmy.compiler.graph import Graph, Tensor
    from emmy.compiler.ir.base import InputOp
    from emmy.compiler.ir.tensor.ir import GatherOp
    from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
    from emmy.serving.gen_runner import _slots_plan_over

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("sel", (2,), "i64"), node_id="sel")
    graph.add_node(InputOp(), [], Tensor("w", (8, 16), "f16"), node_id="w")
    graph.add_node(GatherOp(axis=0), ["w", "sel"], Tensor("picked", (2, 16), "f16"), node_id="picked")
    graph.inputs, graph.outputs = ["sel", "w"], ["picked"]
    plan = plan_from_graph(Pipeline.build(CUDA_PASSES).run(graph, ctx=Context(compute_capability=(12, 0))))

    def regions(plan):
        return emmy_runtime.Program(json.dumps(plan_to_dict(plan))).layout({})["regions"]

    whole, short = regions(plan), regions(_slots_plan_over(plan, {"w"}, 3))
    changed = {name: (whole[name], short[name]) for name in whole if whole[name] != short[name]}
    assert changed == {"input:w": (8 * 32, 3 * 32)}


def _place_on_the_host(runner, monkeypatch):
    """Run the runner's ``_ensure_device`` with host memory in place of the card's and of its driver's, and give the
    dispatches stand-ins that read an expert where the card would: the routed one at the expert's home, a slot program
    at its picks alone, each through the page table the pager was declared. Returns each declared geometry."""
    import ctypes

    import torch
    from torch.overrides import TorchFunctionMode

    from emmy import emmy_runtime
    from emmy.compiler.backend.cuda import device, program
    from emmy.serving.gen_runner import _expert_stacks

    class Host(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.cuda:
                return args[0].clone()
            on_cpu = [a if isinstance(a, torch.Tensor) or str(a) != "cuda" else "cpu" for a in args]
            return func(*on_cpu, **{n: "cpu" if n == "device" else a for n, a in (kwargs or {}).items()})

    declared = []

    class Pager:
        """``pager.rs``'s page table of a buffer nothing has touched: every page at its home."""

        def __init__(self):
            self.tables = {}

        def declare(self, _device, name, homes, geometry):
            pages, page_bytes, _, resident = geometry
            declared.append(geometry)
            self.tables[name] = [
                homes[0] + e * page_bytes if e < resident else homes[1] + (e - resident) * page_bytes for e in range(pages)
            ]

        def bind(self, executor, name):
            vars(executor).setdefault("tables", {})[name] = self.tables[name]

    driver = SimpleNamespace(cudaHostRegister=lambda *_: 0, cudaHostUnregister=lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: driver)
    monkeypatch.setattr(torch.cuda, "check_error", lambda _: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 0))
    monkeypatch.setattr(program, "device_view", lambda raw: raw)
    monkeypatch.setattr(device, "device", lambda: None)
    monkeypatch.setattr(emmy_runtime, "Pager", Pager)
    runner._dev_ready = False
    with Host():
        runner._ensure_device()

    def at(address, like):
        """One expert's page of a stack shaped and typed as ``like``."""
        page = (ctypes.c_char * (like.shape[1:].numel() * like.element_size())).from_address(address)
        return torch.frombuffer(page, dtype=like.dtype).view(like.shape[1:])

    def launch(stack, xn, take, counts):
        one, rows = runner._expert_tiers[stack["group"]]["one"], iter(xn[take])
        outputs = [
            one({"x": next(rows)[None], **{n: at(address, stack["inputs"][n][0]) for n, address, _ in stack["slices"][e]}})
            for e, count in enumerate(counts)
            for _ in range(count)
        ]
        return torch.cat(outputs), torch.arange(len(outputs))

    def run_slots(slots, xn, scores, shared):
        (stack,) = (s for moe in runner._moe if moe is not None for s in _expert_stacks(moe) if s["slots"] is slots)
        weights = {}
        for name, table in slots.tables.items():
            like = stack["inputs"][name][0]
            assert slots.graph.nodes[name].output.shape[0].as_static() == len(table)
            # Every page the picks do not name is NaN: a pick that read one would show.
            weights[name] = torch.full((len(table), *like.shape[1:]), float("nan") if like.is_floating_point() else 0, dtype=like.dtype)
            for e in runner._slot_sel.tolist():
                assert table[e] == stack["addrs"][name][e]
                weights[name][e] = at(table[e], like)
        runner._slot_partials.copy_(slots(weights | {"x": xn, "sel": runner._slot_sel}))

    monkeypatch.setattr(runner, "_launch_experts", launch)
    monkeypatch.setattr(runner, "_run_slots", run_slots)
    return declared


_NARROW, _MIDDLE, _WIDE = (2, 2, 2.5), (2.5, 2.5, 2), (3, 3, 2.5)


@pytest.mark.parametrize(
    "rates, budget, placed",
    [
        # Three profiles take two slots each of the budget's eight, and the layer's first two experts are resident: the
        # only expert of the first profile, one of the second's four, none of the third's five.
        (
            [_NARROW, _MIDDLE, _WIDE, _WIDE, _MIDDLE, _MIDDLE, _WIDE, _WIDE, _MIDDLE, _WIDE],
            8,
            [([0], (2, 1)), ([1, 4, 5, 8], (2, 1)), ([2, 3, 6, 7, 9], (2, 0))],
        ),
        # The slots alone pass the budget: none is resident.
        (_MIXED_RATES, 3, [([0, 2], (2, 0)), ([1], (2, 0)), ([3], (2, 0))]),
        # One rate, one stack: the budget past a token's picks is resident.
        ([_NARROW] * 4, 3, [([0, 1, 2, 3], (2, 1))]),
    ],
    ids=["mixed", "mixed-slots-past-the-budget", "one-rate"],
)
def test_a_paged_layer_serves_each_expert_at_its_own_rate(tmp_path, monkeypatch, rates, budget, placed):
    """Below the expert count a layer's rate profiles page their stacks apart: each takes the slots of a token's picks,
    since all of them can land in it, and the rest of the layer's budget holds the layer's first experts, whichever
    profile each is in. Both dispatches read every expert where it was placed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from emmy.serving.gen_runner import _expert_stacks

    monkeypatch.setenv("EMMY_GEN_EXPERTS_GPU", str(budget))
    runner, _, ref, cfg = _mixed_rate_runner(tmp_path, monkeypatch, rates, stream=True)
    declared = _place_on_the_host(runner, monkeypatch)

    (moe,) = (m for m in runner._moe if m is not None)
    stacks = _expert_stacks(moe)
    assert [(s.get("experts", list(range(s["num_experts"]))), s["paging"]) for s in stacks] == placed
    # A slot program is compiled for a page per expert of the layer, and its pager is declared as many.
    assert {(pages, slots) for pages, _, slots, _ in declared} == {(len(rates), 2)}
    for stack, (experts, (_, resident)) in zip(stacks, placed, strict=True):
        for name, (on_device, raw, _) in stack["inputs"].items():
            assert (on_device.shape[0], raw.numel() // stack["bytes"][name]) == (resident, len(experts) - resident)

    last = len(rates) - 1
    pairs = [(0, 1), (1, 0), (2, 3), (last, 2), (0, last), (last - 1, 1)]
    _assert_both_dispatches_serve(runner, moe, ref, cfg, pairs, monkeypatch)


def test_load_quantized_split_compress_trunk_leaves_the_trunk_coded(tmp_path):
    """``compress_trunk=True`` is the serving lane: no trunk linear decodes, the twin carries
    placeholders at the declared shapes (so the trace still works), and the store says which
    lane produced it plus where the checkpoint lives — the two things the runner needs to
    re-source those constants from the shards."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.trace.huggingface import load_quantized_split

    cfg = _tiny_glm4_moe_config(transformers)
    torch.manual_seed(0)
    ref = _exl3_moe_checkpoint(tmp_path, cfg)
    model, store = load_quantized_split(tmp_path, torch.float16, compress_trunk=True)

    assert store["trunk"] == "codes" and store["dir"] == str(tmp_path)
    sd = model.state_dict()
    for key in ("model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.shared_experts.gate_proj.weight"):
        assert not sd[key].is_meta and sd[key].shape == ref[key].shape  # shaped, but NOT decoded
    # The unquantized trunk tensors still load their real values.
    torch.testing.assert_close(sd["model.embed_tokens.weight"], ref["model.embed_tokens.weight"], rtol=0, atol=0)
    _, values_store = load_quantized_split(tmp_path, torch.float16)
    assert values_store["trunk"] == "values"


def test_load_quantized_split_reads_only_pipeline_stage_ownership(tmp_path, monkeypatch):
    """A PP stage reads only its absolute layer interval and boundary tensors.

    In particular, the runner never reads or materializes the output head: vLLM owns that
    tensor on the last stage. This is the memory invariant that makes the mixed-bit Laguna
    checkpoint fit on 8x16GB without a decoded full-model duplicate.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors import safe_open as real_safe_open

    from emmy.compiler.trace import huggingface

    cfg = _tiny_glm4_moe_config(transformers)
    torch.manual_seed(0)
    _exl3_moe_checkpoint(tmp_path, cfg)
    reads = []

    class _RecordingHandle:
        def __init__(self, inner):
            self._inner = inner

        def get_tensor(self, key):
            reads.append(key)
            return self._inner.get_tensor(key)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _RecordingContext:
        def __init__(self, *args, **kwargs):
            self._inner = real_safe_open(*args, **kwargs)

        def __enter__(self):
            return _RecordingHandle(self._inner.__enter__())

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    monkeypatch.setattr("safetensors.safe_open", _RecordingContext)
    model, store = huggingface.load_quantized_split(
        tmp_path,
        torch.float16,
        compress_trunk=True,
        layer_range=(1, 2),
        include_embed=False,
        include_norm=True,
    )

    assert set(store["layers"]) == {1}
    assert reads
    assert all(".layers.0." not in key for key in reads)
    assert all(not key.startswith("lm_head.") for key in reads)
    assert all(".embed_tokens." not in key for key in reads)
    state = model.state_dict()
    assert state["model.layers.0.self_attn.q_proj.weight"].is_meta
    assert not state["model.layers.1.self_attn.q_proj.weight"].is_meta
    assert state["model.embed_tokens.weight"].is_meta
    assert not state["model.norm.weight"].is_meta

    reads.clear()
    first, store = huggingface.load_quantized_split(
        tmp_path,
        torch.float16,
        compress_trunk=True,
        layer_range=(0, 1),
        include_embed=True,
        include_norm=False,
    )
    assert store["layers"] == {}
    assert all(".layers.1." not in key for key in reads)
    assert all(not key.startswith("lm_head.") for key in reads)
    first_state = first.state_dict()
    assert not first_state["model.layers.0.self_attn.q_proj.weight"].is_meta
    assert first_state["model.layers.1.self_attn.q_proj.weight"].is_meta
    assert not first_state["model.embed_tokens.weight"].is_meta
    assert first_state["model.norm.weight"].is_meta


def test_serving_trunk_constants_retarget_to_checkpoint_keys(tmp_path):
    """The fit blocker, at its root: a split wrapper's traced constants carry WRAPPER-relative
    parameter paths (``q_proj.weight``), which never reach the checkpoint index, so the trellis
    speller cannot fire and the trunk binds decoded values. ``_retarget_constants`` re-addresses
    them by tensor identity; only then does the speller rewrite the linear into the compressed
    chain, and every remaining constant names a real checkpoint key."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from emmy.compiler.loader.quant import spell_trellis_constants
    from emmy.compiler.loader.safetensors import _build_index, _candidate_keys
    from emmy.compiler.trace.huggingface import build_attention_split_wrapper, load_quantized_split
    from emmy.serving.gen_runner import _retarget_constants, trace_split

    cfg = _tiny_glm4_moe_config(transformers)
    torch.manual_seed(0)
    _exl3_moe_checkpoint(tmp_path, cfg)
    model, store = load_quantized_split(tmp_path, torch.float16, compress_trunk=True)
    block = model.model.layers[0]
    pre_w, _post_w = build_attention_split_wrapper(block)
    example = [torch.zeros(4, cfg.hidden_size, dtype=torch.float16)]

    bare = trace_split(pre_w, example, None)
    assert spell_trellis_constants(bare, str(tmp_path)) == 0, "wrapper-relative paths must reach nothing"

    graph = trace_split(pre_w, example, None)
    id_to_key = {
        id(t): path for path, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    }
    _retarget_constants(graph, pre_w, id_to_key)
    assert spell_trellis_constants(graph, str(tmp_path)) == 3  # q/k/v
    assert sum(op.source_path is not None and op.source_path.endswith(".trellis") for _nid, op in graph.loadable_constants()) == 3
    index = _build_index(tmp_path)
    for nid, op in graph.loadable_constants():
        if op.source_path is None:
            continue
        assert any(c in index for c in _candidate_keys(op.source_path)), f"{nid}: {op.source_path} is not a checkpoint key"
