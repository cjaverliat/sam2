# SPDX-License-Identifier: LicenseRef-SAM
"""A mask-only prompt on the SAM 2 video predictor is the output of its frame."""
import torch

from sam.build_sam import build_sam2_video_predictor
from sam.prompts import GeometryPrompt


def test_mask_prompt_is_the_output():
    torch.manual_seed(0)
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", device="cpu")
    session = predictor.start_session()
    frame = torch.rand(3, 90, 160)
    mask = torch.zeros(90, 160, dtype=torch.bool)
    mask[20:70, 40:44] = True

    session.process(frame, prompts=[GeometryPrompt.click(1, (80, 45))])
    out = session.process(frame, prompts=[GeometryPrompt.mask(2, mask)])

    assert set(out) == {1, 2}
    assert torch.equal(out[2].best_mask_logits[0, 0] > 0, mask)
