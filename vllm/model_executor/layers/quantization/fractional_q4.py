# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from glimmer_q4 (Copyright 2026 Tech2wild, Apache-2.0),
# https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090
"""Meta's fractional_q4 checkpoints (Muse Glimmer 1.5 INT4 and its DFlash-2
drafter), served from the stored codes.

Language-model linears, `lm_head` and `embed_tokens` hold uint4 codes with an
fp16 scale and an fp16 fractional zero point per 256 weights,
W = (q + offset) * scale. A model whose `qat_quantization_spec.json` was
trained with per-token INT8 activations runs them on the INT8 tensor cores;
otherwise (the drafter) activations stay BF16. Vision linears were quantized
after training (int4 affine and int8 symmetric, group 32) and are dequantized
to BF16 at load.
"""

from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Parameter
from transformers import PreTrainedConfig

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils import fractional_q4_kernels as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import is_weights_pre_processed, set_weight_attrs
from vllm.transformers_utils.config import get_safetensors_params_metadata
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

GROUP_SIZE = ops.GROUP_SIZE
VISION_GROUP_SIZE = 32


def _fractional_q4_linear(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    wo: torch.Tensor,
    amax: torch.Tensor | None,
    int8_activations: bool,
) -> torch.Tensor:
    if int8_activations:
        return ops.gemm_a8(x, qw, ws, wo, amax)
    return ops.gemm_a16(x, qw, ws, wo)


def _fractional_q4_linear_fake(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    wo: torch.Tensor,
    amax: torch.Tensor | None,
    int8_activations: bool,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], qw.shape[0]))


direct_register_custom_op(
    op_name="fractional_q4_linear",
    op_func=_fractional_q4_linear,
    fake_impl=_fractional_q4_linear_fake,
)


class FractionalQ4Config(QuantizationConfig):
    def __init__(self, int8_activations: bool | None = None) -> None:
        super().__init__()
        # None: read from the checkpoint in maybe_update_config
        self.int8_activations = int8_activations
        self.float_modules: list[str] = []
        self.vision_modules: list[str] = []

    def __repr__(self) -> str:
        return f"FractionalQ4Config(int8_activations={self.int8_activations})"

    def get_name(self) -> QuantizationMethods:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        if config.get("bits", 4) != 4 or config.get("group_size") != GROUP_SIZE:
            raise ValueError(f"fractional_q4 supports 4 bits, group {GROUP_SIZE}")
        activations = config.get("activations")  # "int8" or "bf16" overrides
        return cls(None if activations is None else activations == "int8")

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: PreTrainedConfig | None = None,
        revision: str | None = None,
    ):
        metadata = get_safetensors_params_metadata(model_name, revision=revision)
        for name, info in metadata.items():
            module, _, tensor = name.rpartition(".")  # also "__metadata__"
            if tensor == "weight_min" or (tensor, info.get("dtype")) == (
                "weight",
                "I8",
            ):
                self.vision_modules.append(module)
            elif tensor == "weight":
                self.float_modules.append(module)
        if self.int8_activations is None:
            spec = get_hf_file_to_dict(
                "qat_quantization_spec.json", model_name, revision
            )
            activations = (spec or {}).get("activations", {})
            self.int8_activations = activations.get("format") == "int8"

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        self.float_modules = hf_to_vllm_mapper.apply_list(self.float_modules)
        self.vision_modules = hf_to_vllm_mapper.apply_list(self.vision_modules)

    def _is_quantized(self, prefix: str) -> bool:
        """Every layer but those the checkpoint stores in floating point. By
        leaf name: a drafter's layers are renumbered after the target's, and
        its config does not learn the fused layers' shards."""
        float_leaves = {m.rsplit(".", 1)[-1] for m in self.float_modules}
        leaf = prefix.rsplit(".", 1)[-1]
        return not all(
            shard in float_leaves
            for shard in self.packed_modules_mapping.get(leaf, [leaf])
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.vision_modules,
                self.packed_modules_mapping,
                match_mode="suffix",
            ):
                return FractionalQ4VisionLinearMethod()
            if self._is_quantized(prefix):
                return FractionalQ4LinearMethod(self)
            return UnquantizedLinearMethod()
        if isinstance(layer, VocabParallelEmbedding) and self._is_quantized(prefix):
            if isinstance(layer, ParallelLMHead):
                return FractionalQ4LinearMethod(self)
            return FractionalQ4EmbeddingMethod()
        return None


def _create_vocab_weights(
    layer: torch.nn.Module, rows: int, cols: int, extra_weight_attrs: dict
) -> None:
    """Checkpoint tensors of a vocab-parallel layer, loaded by its own
    (row-sharding) weight loader."""
    if cols % GROUP_SIZE:
        raise ValueError(f"fractional_q4: {cols=} is not a multiple of {GROUP_SIZE}")
    for name, shape, dtype in (
        ("weight_packed", (rows, cols // 2), torch.uint8),
        ("weight_scale", (rows, cols // GROUP_SIZE), torch.float16),
        ("weight_offset", (rows, cols // GROUP_SIZE), torch.float16),
    ):
        param = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        set_weight_attrs(param, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(param, extra_weight_attrs)
        layer.register_parameter(name, param)


@register_weight_loader_v2_supported_method
class FractionalQ4LinearMethod(LinearMethodBase):
    supports_pre_processed_weights = True

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n, k = sum(output_partition_sizes), input_size_per_partition
        if isinstance(layer, ParallelLMHead):
            _create_vocab_weights(layer, n, k, extra_weight_attrs)
            return
        if k % GROUP_SIZE:
            raise ValueError(f"fractional_q4: {k=} is not a multiple of {GROUP_SIZE}")
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter(
            "weight_packed",
            PackedvLLMParameter(
                data=torch.empty(n, k // 2, dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=2,
                weight_loader=weight_loader,
            ),
        )
        for name in ("weight_scale", "weight_offset"):
            layer.register_parameter(
                name,
                GroupQuantScaleParameter(
                    data=torch.empty(n, k // GROUP_SIZE, dtype=torch.float16),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                ),
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        names = ("weight_packed", "weight_scale", "weight_offset")
        if not is_weights_pre_processed():
            tensors = ops.repack(*(getattr(layer, name).data for name in names))
            for name, tensor in zip(("qw", "ws", "wo"), tensors):
                layer.register_parameter(name, Parameter(tensor, requires_grad=False))
        for name in names:
            delattr(layer, name)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        amax = None
        int8_activations = self.quant_config.int8_activations
        if (
            int8_activations
            and isinstance(layer, RowParallelLinear)
            and layer.tp_size > 1
        ):
            # the INT8 scale is trained on the full row, not on this K shard
            amax = x2d.abs().amax(dim=-1).float().unsqueeze(0)
            amax = tensor_model_parallel_all_gather(amax, dim=0).amax(dim=0)
        out = torch.ops.vllm.fractional_q4_linear(
            x2d, layer.qw, layer.ws, layer.wo, amax, bool(int8_activations)
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Gathers the checkpoint's rows and dequantizes them exactly."""

    supports_pre_processed_weights = True

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        _create_vocab_weights(
            layer,
            sum(output_partition_sizes),
            input_size_per_partition,
            extra_weight_attrs,
        )

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        packed = layer.weight_packed[input_]
        q = torch.stack([packed & 0xF, packed >> 4], dim=-1)
        q = q.reshape(*input_.shape, -1, GROUP_SIZE).float()
        offset = layer.weight_offset[input_].float().unsqueeze(-1)
        scale = layer.weight_scale[input_].float().unsqueeze(-1)
        return ((q + offset) * scale).flatten(-2).to(torch.bfloat16)


@register_weight_loader_v2_supported_method
class FractionalQ4VisionLinearMethod(LinearMethodBase):
    """Vision linears quantized after training: int4 affine
    (q * scale + min) or int8 symmetric (w * scale), group 32, dequantized to
    BF16 at load. A merged layer may mix the two by shard (q, k int4 and v
    int8), so every tensor starts at zero and each shard loads only its own:
    W = q * scale + min + w * scale."""

    supports_pre_processed_weights = True

    def __init__(self) -> None:
        self.unquantized = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n, k = sum(output_partition_sizes), input_size_per_partition
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter(
            "weight_packed",
            PackedvLLMParameter(
                data=torch.zeros(n, k // 2, dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=2,
                weight_loader=weight_loader,
            ),
        )
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.zeros(n, k, dtype=torch.int8),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
        for name in ("weight_scale", "weight_min"):
            layer.register_parameter(
                name,
                GroupQuantScaleParameter(
                    data=torch.zeros(n, k // VISION_GROUP_SIZE, dtype=torch.float16),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                ),
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not is_weights_pre_processed():
            packed = layer.weight_packed.data
            q = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).float()
            scale = layer.weight_scale.data.float()
            scale = scale.repeat_interleave(VISION_GROUP_SIZE, 1)
            w_min = layer.weight_min.data.float()
            w_min = w_min.repeat_interleave(VISION_GROUP_SIZE, 1)
            w = (q * scale + w_min) + layer.weight.data.float() * scale
            delattr(layer, "weight")
            layer.register_parameter(
                "weight", Parameter(w.to(torch.bfloat16), requires_grad=False)
            )
        for name in ("weight_packed", "weight_scale", "weight_min"):
            delattr(layer, name)
        self.unquantized.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.unquantized.apply(layer, x, bias)
