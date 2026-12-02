"""Stage 2 scoped policy hook supporting external/wrist masking, wrist ablation, and dynamic tracking."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from lerobot.policies.smolvla import modeling_smolvla as upstream

from stage2.masking.geometry import Square

WRIST_MODES = ('keep', 'ablate_pad', 'ablate_gray', 'mask')
MASK_APPEARANCES = ('gray', 'table_fill', 'blur')
GRAY_FLOAT = 128.0 / 255.0


def _expected_siglip_gray(ref_tensor):
    return torch.full_like(ref_tensor, GRAY_FLOAT) * 2.0 - 1.0


def _expected_siglip_rgb(ref_tensor, rgb):
    expected = torch.empty_like(ref_tensor)
    for c in range(3):
        expected[:, c, :, :] = float(rgb[c])
    return expected * 2.0 - 1.0


def _apply_patch_tensor(changed, resized, square, appearance, fill_rgb):
    if square is None or square.side == 0:
        return
    square.validate(512, 512)
    x0, y0, x1, y1 = square.bbox
    side = square.side
    if appearance == 'gray':
        changed[:, :, y0:y1, x0:x1] = GRAY_FLOAT
    elif appearance == 'table_fill':
        rgb = fill_rgb if fill_rgb is not None else (GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)
        for c in range(3):
            changed[:, c, y0:y1, x0:x1] = float(rgb[c])
    elif appearance == 'blur':
        margin = min(64, max(16, side // 2))
        cx0 = max(0, x0 - margin)
        cy0 = max(0, y0 - margin)
        cx1 = min(512, x1 + margin)
        cy1 = min(512, y1 + margin)
        crop = resized[:, :, cy0:cy1, cx0:cx1]
        ksize = min(101, max(31, side | 1))
        sigma = max(12.0, side / 2.5)
        pad = ksize // 2
        padded = F.pad(crop, (pad, pad, pad, pad), mode='reflect')
        blurred = padded
        for _ in range(3):
            blurred = gaussian_blur(blurred, kernel_size=[ksize, ksize], sigma=[sigma, sigma])
        unpadded = blurred[:, :, pad : pad + (cy1 - cy0), pad : pad + (cx1 - cx0)]
        changed[:, :, y0:y1, x0:x1] = unpadded[:, :, y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0]
    else:
        raise ValueError(f'Unknown mask appearance: {appearance}')


@dataclass(frozen=True)
class StepIntervention:
    external_square: Square | None = None
    wrist_mode: str = 'keep'
    wrist_square: Square | None = None
    appearance: str = 'gray'
    ext_fill_rgb: tuple[float, float, float] | None = None
    wrist_fill_rgb: tuple[float, float, float] | None = None
    telemetry: dict | None = None
    external_squares: tuple[Square, ...] = ()
    wrist_squares: tuple[Square, ...] = ()

    def __post_init__(self):
        if self.wrist_mode not in WRIST_MODES:
            raise ValueError(f'Unknown wrist_mode: {self.wrist_mode}')
        if self.appearance not in MASK_APPEARANCES:
            raise ValueError(f'Unknown appearance: {self.appearance}')

    @property
    def all_external_squares(self) -> tuple[Square, ...]:
        if self.external_squares:
            return tuple(sq for sq in self.external_squares if sq is not None and sq.area > 0)
        if self.external_square is not None and self.external_square.area > 0:
            return (self.external_square,)
        return ()

    @property
    def all_wrist_squares(self) -> tuple[Square, ...]:
        if self.wrist_squares:
            return tuple(sq for sq in self.wrist_squares if sq is not None and sq.area > 0)
        if self.wrist_square is not None and self.wrist_square.area > 0:
            return (self.wrist_square,)
        return ()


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
                for sq in intervention.all_external_squares:
                    _apply_patch_tensor(
                        changed,
                        resized,
                        sq,
                        intervention.appearance,
                        intervention.ext_fill_rgb,
                    )
                captured['external'] = (resized, changed)
                return changed

            # Wrist camera: observation.images.image2
            wmode = intervention.wrist_mode
            if wmode == 'keep':
                pass
            elif wmode == 'ablate_gray':
                changed[:, :, :, :] = GRAY_FLOAT
            elif wmode == 'mask':
                for sq in intervention.all_wrist_squares:
                    _apply_patch_tensor(
                        changed,
                        resized,
                        sq,
                        intervention.appearance,
                        intervention.wrist_fill_rgb,
                    )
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
        assert torch.isfinite(images[0]).all() and torch.isfinite(images[1]).all()
        assert float(images[0].min()) >= -1.001 and float(images[0].max()) <= 1.001
        assert float(images[1].min()) >= -1.001 and float(images[1].max()) <= 1.001

        ext_sqs = intervention.all_external_squares
        ext_sq = (
            intervention.external_square
            if intervention.external_square is not None
            else (ext_sqs[0] if ext_sqs else None)
        )
        app = intervention.appearance
        if ext_sqs:
            ext_orig, ext_chg = captured['external']
            outside = torch.ones((512, 512), dtype=torch.bool)
            for sq in ext_sqs:
                x0, y0, x1, y1 = sq.bbox
                outside[y0:y1, x0:x1] = False
                if app == 'gray':
                    assert torch.allclose(
                        images[0][:, :, y0:y1, x0:x1],
                        _expected_siglip_gray(images[0][:, :, y0:y1, x0:x1]),
                    )
                elif app == 'table_fill':
                    rgb = intervention.ext_fill_rgb or (GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)
                    assert torch.allclose(
                        images[0][:, :, y0:y1, x0:x1],
                        _expected_siglip_rgb(images[0][:, :, y0:y1, x0:x1], rgb),
                    )
            assert torch.equal(ext_chg[:, :, outside], ext_orig[:, :, outside])
        assert bool(masks[0].all().item()) is True

        wmode = intervention.wrist_mode
        wr_sqs = intervention.all_wrist_squares
        wr_sq = (
            intervention.wrist_square
            if intervention.wrist_square is not None
            else (wr_sqs[0] if wr_sqs else None)
        )
        if wmode == 'ablate_pad':
            assert bool(masks[1].any().item()) is False
            assert torch.all(images[1] == -1.0)
        elif wmode == 'ablate_gray':
            assert bool(masks[1].all().item()) is True
            assert torch.allclose(images[1], _expected_siglip_gray(images[1]))
        elif wmode == 'mask':
            assert bool(masks[1].all().item()) is True
            if wr_sqs:
                wr_orig, wr_chg = captured['wrist']
                outside = torch.ones((512, 512), dtype=torch.bool)
                for sq in wr_sqs:
                    x0, y0, x1, y1 = sq.bbox
                    outside[y0:y1, x0:x1] = False
                    if app == 'gray':
                        assert torch.allclose(
                            images[1][:, :, y0:y1, x0:x1],
                            _expected_siglip_gray(images[1][:, :, y0:y1, x0:x1]),
                        )
                    elif app == 'table_fill':
                        rgb = intervention.wrist_fill_rgb or (GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)
                        assert torch.allclose(
                            images[1][:, :, y0:y1, x0:x1],
                            _expected_siglip_rgb(images[1][:, :, y0:y1, x0:x1], rgb),
                        )
                assert torch.equal(wr_chg[:, :, outside], wr_orig[:, :, outside])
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
                    'appearance': app,
                    'ext_fill_rgb': list(intervention.ext_fill_rgb) if intervention.ext_fill_rgb is not None else None,
                    'wrist_fill_rgb': list(intervention.wrist_fill_rgb) if intervention.wrist_fill_rgb is not None else None,
                    'external_square': None if ext_sq is None else ext_sq.to_dict(),
                    'external_squares': [sq.to_dict() for sq in ext_sqs],
                    'wrist_mode': wmode,
                    'wrist_square': None if wr_sq is None else wr_sq.to_dict(),
                    'wrist_squares': [sq.to_dict() for sq in wr_sqs],
                    'img_masks': [bool(masks[0].all().item()), bool(masks[1].all().item())],
                    'wrist_normalized_fill': -1.0 if wmode == 'ablate_pad' else None,
                }
                (output_dir / 'first_frame_intervention.json').write_text(json.dumps(info, indent=2))

        handle.step_records.append({
            'step_idx': step_idx,
            'external_square': None if ext_sq is None else ext_sq.to_dict(),
            'external_squares': [sq.to_dict() for sq in ext_sqs],
            'wrist_mode': wmode,
            'wrist_square': None if wr_sq is None else wr_sq.to_dict(),
            'wrist_squares': [sq.to_dict() for sq in wr_sqs],
            'telemetry': intervention.telemetry,
        })
        handle.call_count += 1
        return images, masks

    policy.prepare_images = prepare
    try:
        yield handle
    finally:
        policy.prepare_images = original_prepare
