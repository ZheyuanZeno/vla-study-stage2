"""Stage 2 scoped policy hook supporting external/wrist masking, wrist ablation, and dynamic tracking."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from lerobot.policies.smolvla import modeling_smolvla as upstream

from stage2.masking.geometry import Square

WRIST_MODES = ('keep', 'ablate_pad', 'ablate_gray', 'mask')
GRAY_FLOAT = 128.0 / 255.0


def _expected_siglip_gray(ref_tensor):
    return torch.full_like(ref_tensor, GRAY_FLOAT) * 2.0 - 1.0


@dataclass(frozen=True)
class StepIntervention:
    external_square: Square | None = None
    wrist_mode: str = 'keep'
    wrist_square: Square | None = None
    telemetry: dict | None = None

    def __post_init__(self):
        if self.wrist_mode not in WRIST_MODES:
            raise ValueError(f'Unknown wrist_mode: {self.wrist_mode}')


@dataclass
class InterventionHandle:
    call_count: int = 0
    step_records: list[dict] = field(default_factory=list)


def _save_frame_pair(output_dir, prefix, original_tensor, masked_tensor):
    for label, tensor in [('original', original_tensor), ('masked', masked_tensor)]:
        arr = tensor[0].detach().float().cpu().permute(1, 2, 0).numpy()
        np.save(output_dir / f'{prefix}_{label}_rgb_float.npy', arr)
        Image.fromarray(np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
            output_dir / f'{prefix}_{label}.png'
        )


@contextmanager
def stage2_image_intervention(policy, step_provider, output_dir, save_every_n_steps=0):
    """Wrap policy.prepare_images synchronously without editing upstream LeRobot files."""
    original_prepare = policy.prepare_images
    original_resize = upstream.resize_with_pad
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if tuple(policy.config.resize_imgs_with_padding or ()) != (512, 512):
        raise ValueError('Stage 2 requires checkpoint 512x512 resize_imgs_with_padding')
    if policy.config.compile_model:
        raise ValueError('Scoped image hook requires uncompiled synchronous inference')

    handle = InterventionHandle()

    def prepare(batch):
        keys = [key for key in policy.config.image_features if key in batch]
        assert keys == ['observation.images.image', 'observation.images.image2'], keys
        step_idx = handle.call_count
        intervention = step_provider(step_idx)
        call_index = 0
        captured = {}

        def resize(image, *args, **kwargs):
            nonlocal call_index
            key = keys[call_index]
            call_index += 1
            resized = original_resize(image, *args, **kwargs)
            assert resized.shape == (1, 3, 512, 512)
            changed = resized.clone()

            if key == 'observation.images.image':
                sq = intervention.external_square
                if sq is not None:
                    sq.validate(512, 512)
                    x0, y0, x1, y1 = sq.bbox
                    changed[:, :, y0:y1, x0:x1] = GRAY_FLOAT
                captured['external'] = (resized, changed)
                return changed

            # Wrist camera: observation.images.image2
            wmode = intervention.wrist_mode
            if wmode == 'keep':
                pass
            elif wmode == 'ablate_gray':
                changed[:, :, :, :] = GRAY_FLOAT
            elif wmode == 'mask':
                wsq = intervention.wrist_square
                if wsq is not None:
                    wsq.validate(512, 512)
                    x0, y0, x1, y1 = wsq.bbox
                    changed[:, :, y0:y1, x0:x1] = GRAY_FLOAT
            elif wmode == 'ablate_pad':
                # Masked tensor will be replaced with -1.0 and mask=False after original_prepare.
                pass
            captured['wrist'] = (resized, changed)
            return changed

        with patch.object(upstream, 'resize_with_pad', resize):
            images, masks = original_prepare(batch)
        assert call_index == 2

        if intervention.wrist_mode == 'ablate_pad':
            images[1] = torch.full_like(images[1], -1.0)
            masks[1] = torch.zeros_like(masks[1], dtype=torch.bool)
            wrist_orig, _ = captured['wrist']
            wrist_masked_vis = torch.zeros_like(wrist_orig)
            captured['wrist'] = (wrist_orig, wrist_masked_vis)

        # Verify normalized tensors on EVERY call
        ext_sq = intervention.external_square
        if ext_sq is not None and ext_sq.area > 0:
            x0, y0, x1, y1 = ext_sq.bbox
            assert torch.allclose(
                images[0][:, :, y0:y1, x0:x1],
                _expected_siglip_gray(images[0][:, :, y0:y1, x0:x1]),
            )
        assert bool(masks[0].all().item()) is True

        wmode = intervention.wrist_mode
        if wmode == 'ablate_pad':
            assert bool(masks[1].any().item()) is False
            assert torch.all(images[1] == -1.0)
        elif wmode == 'ablate_gray':
            assert bool(masks[1].all().item()) is True
            assert torch.allclose(images[1], _expected_siglip_gray(images[1]))
        elif wmode == 'mask':
            assert bool(masks[1].all().item()) is True
            wsq = intervention.wrist_square
            if wsq is not None and wsq.area > 0:
                x0, y0, x1, y1 = wsq.bbox
                assert torch.allclose(
                    images[1][:, :, y0:y1, x0:x1],
                    _expected_siglip_gray(images[1][:, :, y0:y1, x0:x1]),
                )
        else:
            assert bool(masks[1].all().item()) is True

        should_save = step_idx == 0 or (save_every_n_steps > 0 and step_idx % save_every_n_steps == 0)
        if should_save:
            prefix = '' if step_idx == 0 else f'step_{step_idx:04d}_'
            ext_orig, ext_chg = captured['external']
            wr_orig, wr_chg = captured['wrist']
            _save_frame_pair(output_dir, f'{prefix}external', ext_orig, ext_chg)
            _save_frame_pair(output_dir, f'{prefix}wrist', wr_orig, wr_chg)
            if step_idx == 0:
                info = {
                    'external_square': None if ext_sq is None else ext_sq.to_dict(),
                    'wrist_mode': wmode,
                    'wrist_square': None if intervention.wrist_square is None else intervention.wrist_square.to_dict(),
                    'img_masks': [bool(masks[0].all().item()), bool(masks[1].all().item())],
                    'wrist_normalized_fill': -1.0 if wmode == 'ablate_pad' else None,
                }
                (output_dir / 'first_frame_intervention.json').write_text(json.dumps(info, indent=2))

        handle.step_records.append({
            'step_idx': step_idx,
            'external_square': None if ext_sq is None else ext_sq.to_dict(),
            'wrist_mode': wmode,
            'wrist_square': None if intervention.wrist_square is None else intervention.wrist_square.to_dict(),
            'telemetry': intervention.telemetry,
        })
        handle.call_count += 1
        return images, masks

    policy.prepare_images = prepare
    try:
        yield handle
    finally:
        policy.prepare_images = original_prepare
