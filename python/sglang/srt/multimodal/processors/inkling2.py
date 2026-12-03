from __future__ import annotations

import asyncio

import torch

from sglang.srt.managers.multimodal_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.inkling2 import (
    Inkling2ForConditionalGeneration,
    Inkling2LoopForConditionalGeneration,
)
from sglang.srt.multimodal.inkling2_mm import (
    IMAGE_TOKEN_ID_CHAT,
    IMAGE_TOKEN_ID_TML,
    Inkling2ImageProcessor,
)

_PLACEHOLDERS = {IMAGE_TOKEN_ID_CHAT}


def _assemble_inkling2_mm(
    image_processor: Inkling2ImageProcessor,
    image_token_id: int,
    input_ids: list[int],
    image_data=None,
) -> MultimodalProcessorOutput:
    images = list(image_data or [])
    count = sum(1 for t in input_ids if t in _PLACEHOLDERS)
    if count != len(images):
        raise ValueError(
            f"Image placeholder count {count} does not match image count {len(images)}"
        )
    if not images:
        return MultimodalProcessorOutput(
            input_ids=list(input_ids), mm_items=[], im_token_id=image_token_id
        )
    features = image_processor.preprocess(images)
    items = []
    output = []
    patch_offset = 0
    for tok in input_ids:
        if tok not in _PLACEHOLDERS:
            output.append(tok)
            continue
        idx = len(items)
        num_tokens = int(features["num_tokens"][idx])
        start = len(output)
        output.extend([image_token_id] * num_tokens)
        patches = features["vision_patches_bthwc"][patch_offset : patch_offset + num_tokens]
        grid = features["vision_grid_thw"][idx : idx + 1]
        orig = features["vision_original_thw"][idx : idx + 1]
        items.append(
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=patches,
                offsets=[(start, len(output) - 1)],
                model_specific_data={
                    "vision_grid_thw": grid,
                    "vision_original_thw": orig,
                },
            )
        )
        patch_offset += num_tokens
    return MultimodalProcessorOutput(
        input_ids=output, mm_items=items, im_token_id=image_token_id
    )


class Inkling2MultimodalProcessor(SGLangBaseProcessor):
    models = [Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration]
    gpu_image_decode = False
    prefer_tokenized_input = True

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_processor = getattr(_processor, "image_processor", None) or Inkling2ImageProcessor()
        self.IMAGE_TOKEN_ID = IMAGE_TOKEN_ID_CHAT

    async def process_mm_data_async(
        self,
        image_data=None,
        audio_data=None,
        video_data=None,
        input_text="",
        request_obj=None,
        **kwargs,
    ):
        if audio_data or video_data or getattr(request_obj, "video_data", None):
            raise ValueError("Inkling2 supports text and image inputs only")
        input_ids = getattr(request_obj, "input_ids", None)
        if input_ids is None:
            input_ids = (
                self._tokenizer.encode(input_text, add_special_tokens=False)
                if isinstance(input_text, str)
                else input_text
            )
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.flatten().tolist()
        else:
            input_ids = list(input_ids)
        if not image_data:
            return _assemble_inkling2_mm(
                self.image_processor, self.IMAGE_TOKEN_ID, input_ids, None
            )
        images = list(image_data) if isinstance(image_data, (list, tuple)) else [image_data]
        return await asyncio.get_running_loop().run_in_executor(
            self.cpu_executor,
            _assemble_inkling2_mm,
            self.image_processor,
            self.IMAGE_TOKEN_ID,
            input_ids,
            images,
        )
