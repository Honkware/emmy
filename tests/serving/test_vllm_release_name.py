"""vLLM's own config loading once the plugin is registered, for an architecture published under a release name that
neither Transformers nor vLLM knows (``qwen4_moe``, the released ``qwen4_exp``). CPU; needs vllm."""

import json

import pytest

pytest.importorskip("vllm")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen4_exp")


@pytest.fixture
def checkpoint(tmp_path):
    """A ``qwen4_moe`` config that leaves the fields with a release default out."""
    from tests.serving.helpers import QWEN4_EXP_TINY

    text = {key: value for key, value in QWEN4_EXP_TINY.items() if not key.startswith("indexer_")}
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"model_type": "qwen4_moe_text", **text, "head_dim": 256},
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 1},
        "quantization_config": {"quant_method": "exl3", "bits": 2.5},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def _engine_config(path):
    from vllm.plugins import load_general_plugins
    from vllm.transformers_utils.config import get_config

    from emmy.serving import register

    load_general_plugins()
    register()
    overrides = {"architectures": ["EmmyGenHybridModel"], "quantization_config": None}
    return get_config(path, trust_remote_code=False, hf_overrides_kw=overrides)


def _assert_release_defaults(config):
    assert (config.model_type, config.text_config.model_type) == ("qwen4_exp", "qwen4_exp_text")
    text = config.text_config
    assert (text.hidden_size, text.indexer_n_heads, text.indexer_head_dim, text.indexer_budget) == (32, 4, 256, 2048)
    assert config.vision_config.out_hidden_size == 2048


def test_vllm_loads_a_release_name_as_the_class_it_has_for_the_architecture(checkpoint):
    config = _engine_config(checkpoint)
    assert type(config) is transformers.Qwen4ExpConfig
    _assert_release_defaults(config)
    assert config.architectures == ["EmmyGenHybridModel"] and config.quantization_config is None


def test_a_class_vllm_registers_for_the_architecture_serves_its_release_name(checkpoint, monkeypatch):
    """The 1Cat fork registers a ``qwen4_exp`` class of its own, and its modules read properties only that class has. A
    release name resolves to it too, while Emmy's loader still gets Transformers' class, as for ``qwen4_exp``."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.transformers_utils import config as vllm_config

    from emmy.compiler.trace.huggingface import _auto_config_from_pretrained

    class Qwen4ExpConfig(transformers.PreTrainedConfig):
        """A class of the same name that keeps its sub-configs by its own rules, as the fork's does."""

        model_type = "qwen4_exp"
        sub_configs = {"text_config": transformers.Qwen4ExpTextConfig, "vision_config": transformers.Qwen4ExpVisionConfig}

        def __init__(self, text_config=None, vision_config=None, **kwargs):
            self.text_config = transformers.Qwen4ExpTextConfig(**(text_config or {}))
            self.vision_config = transformers.Qwen4ExpVisionConfig(**(vision_config or {}))
            super().__init__(**kwargs)

    monkeypatch.setitem(vllm_config._CONFIG_REGISTRY, "qwen4_exp", Qwen4ExpConfig)
    try:
        config = _engine_config(checkpoint)
        loaded = _auto_config_from_pretrained(checkpoint)
    finally:
        CONFIG_MAPPING._extra_content.pop("qwen4_exp", None)
    assert type(config) is Qwen4ExpConfig
    _assert_release_defaults(config)
    assert type(loaded) is transformers.Qwen4ExpConfig
    _assert_release_defaults(loaded)
