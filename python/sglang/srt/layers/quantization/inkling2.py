from typing import Any, List

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizationConfig


class Inkling2QuantConfig(QuantizationConfig):
    """Quantization config for ThinkingMachines Inkling-2 (NVFP4 + MXFP8 experts on SM70+)."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.tensor_dtypes: dict[str, torch.dtype] = {}
        self.mxfp8_weights: set[str] = set()
        self.nvfp4_weights: set[str] = set()
        self.unembed_output_dtype = torch.float32
        model_cfg = config.get("model", config)
        for group in model_cfg.get("parameter_groups", []):
            compute = group["compute_dtype"]
            expected_dtype = {
                "mxfp8": "float8_e4m3fn",
                "nvfp4": "uint8",
            }.get(compute, compute)
            if "fwd_output_dtype" in group and group["tensors"] == ["model.llm.unembed.weight"]:
                self.unembed_output_dtype = getattr(torch, group["fwd_output_dtype"])
            auxiliary_dtypes = {}
            if compute == "mxfp8":
                auxiliary_dtypes = {"_scale": torch.uint8}
            elif compute == "nvfp4":
                auxiliary_dtypes = {
                    "_scale": torch.float8_e4m3fn,
                    "_amax": torch.float32,
                    "_outer_scale_denominator": torch.float32,
                }
            for name in group["tensors"]:
                self.tensor_dtypes[name] = getattr(torch, expected_dtype)
                if compute == "mxfp8":
                    self.mxfp8_weights.add(name)
                elif compute == "nvfp4":
                    self.nvfp4_weights.add(name)
                for suffix, dtype in auxiliary_dtypes.items():
                    self.tensor_dtypes[name + suffix] = dtype

    def quantizes_input(self, tensor_name: str) -> bool:
        return tensor_name in self.nvfp4_weights or tensor_name in self.mxfp8_weights

    @classmethod
    def get_name(cls) -> str:
        return "inkling2"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Inkling2QuantConfig":
        return cls(config)

    def get_quant_method(self, layer: nn.Module, prefix: str):
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []
