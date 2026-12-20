# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Meta's fractional_q4 checkpoints (Muse Glimmer 1.5 INT4), checked against
the formulas in the checkpoint's `packed_quant_config.json`.

- The GEMMs run on the stored codes: A16 is BF16 math on the reference
  weight, A8 Meta's per-token INT8 recipe (activation codes bit-exact).
- The checkpoint decides each layer's method, also for a drafter: its layers
  are renumbered after the target's and its config does not learn the fused
  layers' shards.
- A merged vision layer mixes int4 affine (q, k) and int8 (v) shards and
  dequantizes to Meta's BF16 weights bit for bit; so do embedding rows.
- Layers rebuild from their processed tensors, as `vllm preload` serves them."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4EmbeddingMethod,
    FractionalQ4LinearMethod,
    FractionalQ4VisionLinearMethod,
)
from vllm.model_executor.layers.quantization.utils import fractional_q4_kernels as ops
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.utils import _register_processed_tensors
from vllm.model_executor.utils import weights_already_processed

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="fractional_q4 kernels need a GPU"
    ),
    pytest.mark.skip_global_cleanup,
]

_DEVICE = torch.device("cuda")


def _codes(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    """Random uint4 codes as checkpoint bytes, low nibble = even column."""
    q = torch.randint(0, 16, (rows, cols), generator=gen, dtype=torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4)


def _unpack(packed: torch.Tensor, group: int) -> torch.Tensor:
    q = torch.stack([packed & 0xF, packed >> 4], dim=-1)
    return q.reshape(packed.shape[0], -1, group)


def _fractional(rows: int, cols: int, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    groups = (rows, cols // 256)
    return {
        "weight_packed": _codes(rows, cols, gen),
        "weight_scale": (torch.rand(groups, generator=gen) * 1e-2 + 1e-3).half(),
        "weight_offset": (-15 * torch.rand(groups, generator=gen)).half(),
    }


def _fractional_weight(
    t: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Meta's (q + offset) * scale; in fp32, as the reference BF16 weight is
    computed before its one rounding."""
    q = _unpack(t["weight_packed"], 256).to(dtype)
    offset = t["weight_offset"].to(dtype)[..., None]
    return ((q + offset) * t["weight_scale"].to(dtype)[..., None]).flatten(1)


def _vision(rows: int, cols: int, seed: int, int8: bool) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    scale = (torch.rand(rows, cols // 32, generator=gen) * 1e-2).half()
    if int8:
        weight = torch.randint(-127, 128, (rows, cols), generator=gen)
        return {"weight": weight.to(torch.int8), "weight_scale": scale}
    w_min = (-0.1 * torch.rand(rows, cols // 32, generator=gen)).half()
    return {
        "weight_packed": _codes(rows, cols, gen),
        "weight_scale": scale,
        "weight_min": w_min,
    }


def _vision_weight(t: dict[str, torch.Tensor]) -> torch.Tensor:
    """Meta's int4 affine q * scale + min, or int8 w * scale, in BF16."""
    scale = t["weight_scale"].float()[..., None]
    if "weight_min" in t:
        q = _unpack(t["weight_packed"], 32).float()
        w = q * scale + t["weight_min"].float()[..., None]
    else:
        w = t["weight"].float().reshape(scale.shape[0], -1, 32) * scale
    return w.flatten(1).to(torch.bfloat16)


def _act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.float().abs().amax(-1) / 127).clamp(min=2**-24).half().float()
    q = torch.round(x.float() / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def _a8_reference(x: torch.Tensor, t: dict[str, torch.Tensor]) -> torch.Tensor:
    q, scale = _act_quant(x)
    weight = _fractional_weight(t, torch.float64)
    out = q.double() @ weight.t() * scale.double()[:, None]
    return out.to(torch.bfloat16)


def _module(ckpt: dict[str, torch.Tensor], stem: str) -> dict[str, torch.Tensor]:
    return {
        name.removeprefix(f"{stem}."): tensor.to(_DEVICE)
        for name, tensor in ckpt.items()
        if name.rsplit(".", 1)[0] == stem
    }


@pytest.mark.parametrize("m", [1, 24, 100, 300])
def test_gemm_a16_runs_the_reference_weight(m: int):
    t = {n: v.to(_DEVICE) for n, v in _fractional(384, 768, seed=m).items()}
    x = torch.randn(m, 768, device=_DEVICE, dtype=torch.bfloat16)
    weight = _fractional_weight(t).to(torch.bfloat16)
    expected = (x.float() @ weight.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(ops.gemm_a16(x, *ops.repack(**t)), expected)


def test_act_quant_is_metas_int8_recipe():
    x = torch.randn(9, 2304, device=_DEVICE, dtype=torch.bfloat16)
    x[0] = 0  # the 2^-24 scale floor
    q, scale, asum = ops.act_quant(x)
    expected_q, expected_scale = _act_quant(x)
    assert torch.equal(q, expected_q)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(asum, expected_q.int().reshape(9, -1, 256).sum(-1))


@pytest.mark.parametrize("m", [1, 24, 300])
def test_gemm_a8_is_metas_int8_recipe(m: int):
    t = {n: v.to(_DEVICE) for n, v in _fractional(384, 768, seed=m).items()}
    x = torch.randn(m, 768, device=_DEVICE, dtype=torch.bfloat16)
    # fp32 group sums vs the fp64 reference: one BF16 ulp (2^-7) apart, or fp32
    # rounding where the terms cancel to near zero
    torch.testing.assert_close(
        ops.gemm_a8(x, *ops.repack(**t)), _a8_reference(x, t), rtol=2**-7, atol=2**-20
    )


_QKV_ROWS = {"q_proj": 256, "k_proj": 128, "v_proj": 128}


@pytest.fixture
@override_parallel_groups(SingleRankGroup())
def quant_config(tmp_path):
    """A config read from a checkpoint like Meta's: quantized text layers and
    embeddings, a mixed int4/int8 vision layer, an unquantized projection."""
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config

    ckpt = {}
    for i, (shard, rows) in enumerate(_QKV_ROWS.items()):
        for name, t in _fractional(rows, 512, seed=i).items():
            ckpt[f"layers.0.self_attn.{shard}.{name}"] = t
        for name, t in _vision(64, 64, seed=i, int8=shard == "v_proj").items():
            ckpt[f"vision.0.attn.{shard}.{name}"] = t
    for name, t in _fractional(64, 256, seed=3).items():
        ckpt[f"embed_tokens.{name}"] = t
    ckpt["layers.0.conv.kernel_projection.weight"] = torch.zeros(
        8, 512, dtype=torch.bfloat16
    )
    save_file(ckpt, tmp_path / "model.safetensors", metadata={"format": "pt"})
    spec = {"activations": {"format": "int8"}}
    (tmp_path / "qat_quantization_spec.json").write_text(json.dumps(spec))

    config = FractionalQ4Config.from_config({"bits": 4, "group_size": 256})
    config.maybe_update_config(str(tmp_path))
    model_config = ModelConfig(
        "facebook/opt-125m", dtype="bfloat16", skip_tokenizer_init=True
    )
    with set_current_vllm_config(VllmConfig(model_config=model_config)):
        yield config, ckpt


def _load(layer: torch.nn.Module, ckpt: dict[str, torch.Tensor], stem: str):
    """Each checkpoint tensor through its parameter's loader, shard by shard."""
    for shard in ("q", "k", "v") if isinstance(layer, QKVParallelLinear) else (None,):
        shard_stem = stem if shard is None else f"{stem}.{shard}_proj"
        for name, tensor in _module(ckpt, shard_stem).items():
            param = getattr(layer, name)
            param.weight_loader(param, tensor, *([shard] if shard else []))
    layer.quant_method.process_weights_after_loading(layer)


def test_drafter_layers_run_int8_by_checkpoint(quant_config):
    config, ckpt = quant_config
    prefix = "model.layers.52"  # a drafter's layer 0, after a 52-layer target
    with _DEVICE:
        qkv = QKVParallelLinear(
            512,
            128,
            2,
            1,
            bias=False,
            quant_config=config,
            prefix=f"{prefix}.self_attn.qkv_proj",
        )
        projection = ReplicatedLinear(
            512, 8, quant_config=config, prefix=f"{prefix}.conv.kernel_projection"
        )
    assert config.int8_activations
    assert isinstance(qkv.quant_method, FractionalQ4LinearMethod)
    assert isinstance(projection.quant_method, UnquantizedLinearMethod)

    _load(qkv, ckpt, "layers.0.self_attn")
    x = torch.randn(5, 512, device=_DEVICE, dtype=torch.bfloat16)
    expected = torch.cat(
        [
            _a8_reference(x, _module(ckpt, f"layers.0.self_attn.{shard}_proj"))
            for shard in "qkv"
        ],
        dim=1,
    )
    torch.testing.assert_close(qkv(x)[0], expected, rtol=2**-7, atol=2**-20)


def test_qkv_gate_layer_matches_separate_projections(quant_config):
    """Muse Glimmer's q, k, v and output gate in one GEMM: each output column
    is computed exactly as by its own projection."""
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerQKVGateLinear

    config, ckpt = quant_config
    gate = {k: v.to(_DEVICE) for k, v in _fractional(256, 512, seed=7).items()}
    with _DEVICE:
        fused = MuseGlimmerQKVGateLinear(
            512, 128, 2, 1, quant_config=config, prefix="layers.0.self_attn.qkv_proj"
        )
        qkv = QKVParallelLinear(
            512, 128, 2, 1, bias=False, quant_config=config, prefix="qkv_proj"
        )
        output_gate = ColumnParallelLinear(
            512, 256, bias=False, quant_config=config, prefix="output_gate_proj"
        )
    for shard in "qkv":
        for name, tensor in _module(ckpt, f"layers.0.self_attn.{shard}_proj").items():
            param = getattr(fused, name)
            param.weight_loader(param, tensor, shard)
    for name, tensor in gate.items():
        param = getattr(fused, name)
        param.weight_loader(param, tensor, "gate")
    assert not fused.pop_missing_shards()
    fused.quant_method.process_weights_after_loading(fused)
    _load(qkv, ckpt, "layers.0.self_attn")
    for name, tensor in gate.items():
        param = getattr(output_gate, name)
        param.weight_loader(param, tensor)
    output_gate.quant_method.process_weights_after_loading(output_gate)

    for m in (1, 16, 100):
        x = torch.randn(m, 512, device=_DEVICE, dtype=torch.bfloat16)
        expected = torch.cat([qkv(x)[0], output_gate(x)[0]], dim=1)
        assert torch.equal(fused(x)[0], expected)


def test_merged_vision_layer_dequantizes_each_shard_exactly(quant_config):
    config, ckpt = quant_config
    config.packed_modules_mapping = {"qkv_proj": list(_QKV_ROWS)}  # as the target's
    with _DEVICE:
        qkv = QKVParallelLinear(
            64, 32, 2, quant_config=config, prefix="vision.0.attn.qkv_proj"
        )
    assert isinstance(qkv.quant_method, FractionalQ4VisionLinearMethod)

    _load(qkv, ckpt, "vision.0.attn")
    expected = torch.cat(
        [_vision_weight(_module(ckpt, f"vision.0.attn.{s}_proj")) for s in "qkv"]
    )
    assert torch.equal(qkv.weight, expected)


def test_embedding_rows_dequantize_exactly(quant_config):
    config, ckpt = quant_config
    with _DEVICE:
        embed = VocabParallelEmbedding(
            64, 256, quant_config=config, prefix="model.embed_tokens"
        )
    assert isinstance(embed.quant_method, FractionalQ4EmbeddingMethod)

    _load(embed, ckpt, "embed_tokens")
    ids = torch.tensor([3, 0, 63, 3], device=_DEVICE)
    weight = _fractional_weight(_module(ckpt, "embed_tokens")).to(torch.bfloat16)
    assert torch.equal(embed(ids), weight[ids])


@pytest.mark.parametrize(
    "stem, hidden, head, kv_heads",
    [("layers.0.self_attn", 512, 128, 1), ("vision.0.attn", 64, 32, 2)],
)
def test_layer_rebuilds_from_processed_weights(
    quant_config, stem, hidden, head, kv_heads
):
    """As the weight cache loader rebuilds a layer on meta from the tensors the
    `vllm preload` daemon processed: it keeps no checkpoint tensor and computes
    exactly what the layer that loaded the checkpoint does."""
    config, ckpt = quant_config
    config.packed_modules_mapping = {"qkv_proj": list(_QKV_ROWS)}

    def build() -> QKVParallelLinear:
        return QKVParallelLinear(
            hidden,
            head,
            2,
            kv_heads,
            bias=False,
            quant_config=config,
            prefix=f"{stem}.qkv_proj",
        )

    with _DEVICE:
        loaded = build()
    _load(loaded, ckpt, stem)
    with torch.device("meta"):
        rebuilt = build()
    tensors = dict(loaded.named_parameters())
    manifest = {"tensors": {name: {"is_param": True} for name in tensors}}
    _register_processed_tensors(rebuilt, tensors, manifest, aliases={})
    with weights_already_processed():
        rebuilt.quant_method.process_weights_after_loading(rebuilt)

    assert rebuilt.state_dict().keys() == loaded.state_dict().keys()
    x = torch.randn(5, hidden, device=_DEVICE, dtype=torch.bfloat16)
    assert torch.equal(rebuilt(x)[0], loaded(x)[0])
