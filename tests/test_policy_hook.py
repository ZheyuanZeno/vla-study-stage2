import json
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from stage2.masking.geometry import Square
from stage2.masking.policy_hook import StepIntervention, stage2_image_intervention


def _dummy_policy():
    cfg = SimpleNamespace(
        image_features={'observation.images.image': None, 'observation.images.image2': None},
        resize_imgs_with_padding=(512, 512),
        compile_model=False,
        empty_cameras=0,
    )
    policy = SimpleNamespace(config=cfg)
    policy.prepare_images = lambda b: SmolVLAPolicy.prepare_images(policy, b)
    return policy


def test_hook_supports_all_wrist_modes_and_dynamic_squares(tmp_path):
    policy = _dummy_policy()
    batch = {k: torch.rand((1, 3, 256, 256)) for k in policy.config.image_features}
    base_imgs, base_masks = policy.prepare_images(batch)
    expected_gray = torch.full((1, 3, 1, 1), 128.0 / 255.0) * 2.0 - 1.0

    # 1. Dynamic external + wrist mask across 2 steps
    ext_sqs = [Square(10, 20, 30), Square(50, 60, 40)]
    wr_sqs = [Square(100, 100, 20), Square(120, 120, 25)]
    out_dyn = tmp_path / 'dyn'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(external_square=ext_sqs[idx], wrist_mode='mask', wrist_square=wr_sqs[idx]),
        out_dyn,
        save_every_n_steps=1,
    ) as h:
        for i in range(2):
            imgs, msks = policy.prepare_images(batch)
            assert bool(msks[0].all()) and bool(msks[1].all())
            ex, ey, ex1, ey1 = ext_sqs[i].bbox
            wx, wy, wx1, wy1 = wr_sqs[i].bbox
            assert torch.allclose(imgs[0][:, :, ey:ey1, ex:ex1], expected_gray.expand_as(imgs[0][:, :, ey:ey1, ex:ex1]))
            assert torch.allclose(imgs[1][:, :, wy:wy1, wx:wx1], expected_gray.expand_as(imgs[1][:, :, wy:wy1, wx:wx1]))
        assert h.call_count == 2
    assert (out_dyn / 'external_masked_rgb_float.npy').exists()
    assert (out_dyn / 'step_0001_wrist_masked_rgb_float.npy').exists()

    # 2. Wrist ablate_pad sets images[1] = -1.0 and masks[1] = False
    out_pad = tmp_path / 'pad'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(external_square=None, wrist_mode='ablate_pad'),
        out_pad,
    ):
        imgs, msks = policy.prepare_images(batch)
        assert torch.equal(imgs[0], base_imgs[0])
        assert bool(msks[0].all()) is True
        assert bool(msks[1].any()) is False
        assert torch.all(imgs[1] == -1.0)
    ffi = json.loads((out_pad / 'first_frame_intervention.json').read_text())
    assert ffi['img_masks'] == [True, False]
    assert np.all(np.load(out_pad / 'wrist_masked_rgb_float.npy') == 0.0)

    # 3. Wrist ablate_gray fills entire wrist tensor with gray
    out_gray = tmp_path / 'gray'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(external_square=None, wrist_mode='ablate_gray'),
        out_gray,
    ):
        imgs, msks = policy.prepare_images(batch)
        assert bool(msks[1].all()) is True
        assert torch.allclose(imgs[1], expected_gray.expand_as(imgs[1]))
    assert np.all(np.load(out_gray / 'wrist_masked_rgb_float.npy') == np.float32(128.0 / 255.0))

    # 4. table_fill & blur appearances preserve outside pixels and transform inside pixels cleanly
    fill_rgb = (0.35, 0.45, 0.25)
    out_tf = tmp_path / 'table_fill'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(
            external_square=Square(40, 50, 60),
            wrist_mode='mask',
            wrist_square=Square(80, 90, 40),
            appearance='table_fill',
            ext_fill_rgb=fill_rgb,
            wrist_fill_rgb=fill_rgb,
        ),
        out_tf,
    ):
        imgs, _ = policy.prepare_images(batch)
        outside = torch.ones((512, 512), dtype=torch.bool)
        outside[50:110, 40:100] = False
        assert torch.equal(imgs[0][:, :, outside], base_imgs[0][:, :, outside])
        for c in range(3):
            expected_c = torch.full_like(imgs[0][:, c, 50:110, 40:100], fill_rgb[c]) * 2.0 - 1.0
            assert torch.allclose(imgs[0][:, c, 50:110, 40:100], expected_c)

    out_blur = tmp_path / 'blur'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(
            external_square=Square(40, 50, 60),
            wrist_mode='mask',
            wrist_square=Square(80, 90, 40),
            appearance='blur',
        ),
        out_blur,
    ):
        imgs, _ = policy.prepare_images(batch)
        outside = torch.ones((512, 512), dtype=torch.bool)
        outside[50:110, 40:100] = False
        assert torch.equal(imgs[0][:, :, outside], base_imgs[0][:, :, outside])
        assert not torch.equal(imgs[0][:, :, 50:110, 40:100], base_imgs[0][:, :, 50:110, 40:100])
        assert torch.isfinite(imgs[0]).all() and torch.isfinite(imgs[1]).all()


def test_hook_multi_square_table_fill(tmp_path):
    policy = _dummy_policy()
    batch = {k: torch.rand((1, 3, 256, 256)) for k in policy.config.image_features}
    base_imgs, _ = policy.prepare_images(batch)
    ext_rgb = (0.32, 0.42, 0.22)
    wr_rgb = (0.28, 0.38, 0.18)
    ext_sqs = (Square(20, 30, 40), Square(200, 210, 60))
    wr_sqs = (Square(50, 60, 30), Square(300, 310, 50))
    out = tmp_path / 'multi_tf'
    with stage2_image_intervention(
        policy,
        lambda idx: StepIntervention(
            external_squares=ext_sqs,
            wrist_mode='mask',
            wrist_squares=wr_sqs,
            appearance='table_fill',
            ext_fill_rgb=ext_rgb,
            wrist_fill_rgb=wr_rgb,
        ),
        out,
    ):
        imgs, msks = policy.prepare_images(batch)
        assert bool(msks[0].all()) and bool(msks[1].all())
        outside_ext = torch.ones((512, 512), dtype=torch.bool)
        for sq in ext_sqs:
            x0, y0, x1, y1 = sq.bbox
            outside_ext[y0:y1, x0:x1] = False
            for c in range(3):
                assert torch.allclose(imgs[0][:, c, y0:y1, x0:x1], torch.full_like(imgs[0][:, c, y0:y1, x0:x1], ext_rgb[c] * 2.0 - 1.0))
        assert torch.equal(imgs[0][:, :, outside_ext], base_imgs[0][:, :, outside_ext])
    ffi = json.loads((out / 'first_frame_intervention.json').read_text())
    assert len(ffi['external_squares']) == 2 and len(ffi['wrist_squares']) == 2
