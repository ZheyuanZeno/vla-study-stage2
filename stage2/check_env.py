"""Stage 2 end-to-end environment, cache, state-pool, Stage-1-immutability, and simulator verifier."""
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

from stage2.config import stage2_code_hash
from stage2.io.state_pool import load_state_pool
from stage2.io.storage import atomic_json
from stage2.masking.geometry import Square
from stage2.masking.policy_hook import StepIntervention, stage2_image_intervention
from stage2.masking.segmentation import (
    extract_semantic_masks,
    policy_segmentation,
    render_segmentation,
    resolve_task_objects,
)
from stage2.metrics.grasp import GraspTracker


def main():
    report = {'status': 'failed', 'checks': {}}

    # 1. Dependency versions & code hashes
    expected_deps = {
        'torch': '2.7.1+cu126',
        'torchvision': '0.22.1+cu126',
        'transformers': '4.57.1',
        'lerobot': '0.4.4',
        'hf-libero': '0.1.3',
        'mujoco': '3.3.7',
        'robosuite': '1.4.0',
        'numpy': '2.2.6',
    }
    deps = {pkg: importlib.metadata.version(pkg) for pkg in expected_deps}
    deps_match = (deps == expected_deps)
    report['checks']['stage2_code_hash'] = stage2_code_hash()
    report['checks']['dependencies_match'] = deps_match
    report['checks']['dependency_versions'] = deps

    stage1_root = Path(os.environ.get('VLA_STAGE1_ROOT', '/home/zy/vla_study'))
    stage1_intact = True
    if (stage1_root / 'configs/formal_fresh100_protocol.json').exists():
        import hashlib
        proto = json.loads((stage1_root / 'configs/formal_fresh100_protocol.json').read_text())
        src_paths = sorted((stage1_root / 'src').rglob('*.py')) + [
            stage1_root / 'requirements-lock.txt',
            stage1_root / 'configs/source_versions.json',
            stage1_root / 'scripts/formal_protocol.py',
        ]
        s1_hash = hashlib.sha256(
            b''.join(str(p.relative_to(stage1_root)).encode() + b'\0' + p.read_bytes() for p in src_paths)
        ).hexdigest()
        stage1_intact = (s1_hash == proto['execution_code_hash'])
        report['checks']['stage1_code_hash_intact'] = stage1_intact
        report['checks']['stage1_code_hash'] = s1_hash
    else:
        report['checks']['stage1_code_hash_intact'] = None

    # 2. CUDA check
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        x = torch.randn((8, 8), device='cuda')
        _ = (x @ x.T).sum().item()
    report['checks']['cuda'] = {
        'available': cuda_ok,
        'device': torch.cuda.get_device_name(0) if cuda_ok else None,
        'runtime': torch.version.cuda,
    }

    # 3. Offline HF cache check
    source = json.loads(Path('configs/source_versions.json').read_text())
    ckpt = source['checkpoint']
    snap = snapshot_download(ckpt['repo_id'], revision=ckpt['revision'], local_files_only=True)
    vlm_ref = Path(os.environ['HF_HOME']) / 'hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct/refs/main'
    vlm_ok = vlm_ref.exists() and vlm_ref.read_text().strip() == source['vision_language_base']['revision']
    report['checks']['offline_cache'] = {
        'checkpoint_snapshot': snap,
        'vlm_revision_matches': vlm_ok,
    }

    # 4. Validated LIBERO-Spatial 0-3 state pools
    pool_ok = {}
    for tid in range(4):
        p = load_state_pool(
            f'artifacts/generated_states_v1/libero_spatial_{tid}/states.npz',
            f'artifacts/generated_states_v1/libero_spatial_{tid}/pool.json',
        )
        pool_ok[str(tid)] = {'n_states': len(p.states), 'sha256': p.sha256}
    report['checks']['state_pools'] = pool_ok

    # 5. Live simulator dual-camera alignment, BDDL semantics, segmentation, and GraspTracker
    suite = _get_suite('libero_spatial')
    env = LiberoEnv(suite, 0, 'libero_spatial', obs_type='pixels_agent_pos', init_states=True, episode_length=280)
    try:
        obs, _ = env.reset(seed=42)
        semantics = resolve_task_objects(env, suite.get_task(0))
        conv = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        sim = env._env.sim
        rgb_ext = sim.render(width=256, height=256, camera_name='agentview')[::conv]
        rgb_wr = sim.render(width=256, height=256, camera_name='robot0_eye_in_hand')[::conv]
        ext_mae = float(np.abs(rgb_ext.astype(float) - obs['pixels']['image'].astype(float)).mean())
        wr_mae = float(np.abs(rgb_wr.astype(float) - obs['pixels']['image2'].astype(float)).mean())

        seg_ext = policy_segmentation(render_segmentation(env, 'agentview'))
        seg_wr = policy_segmentation(render_segmentation(env, 'robot0_eye_in_hand'))
        masks_ext = extract_semantic_masks(seg_ext, semantics)
        masks_wr = extract_semantic_masks(seg_wr, semantics)

        tracker = GraspTracker(env, semantics.manipulated_object, semantics.placement_destination)
        obs2, _, _, _, _ = env.step(np.zeros(7, dtype=np.float32))
        grasp_step = tracker.update(env, obs2, 1)

        report['checks']['simulator'] = {
            'manipulated_object': semantics.manipulated_object,
            'placement_destination': semantics.placement_destination,
            'ext_rgb_mae': ext_mae,
            'wrist_rgb_mae': wr_mae,
            'ext_bowl_pixels': int(masks_ext['manipulated_object'].sum()),
            'ext_plate_pixels': int(masks_ext['placement_destination'].sum()),
            'wrist_bowl_pixels': int(masks_wr['manipulated_object'].sum()),
            'wrist_plate_pixels': int(masks_wr['placement_destination'].sum()),
            'grasp_contact_checked': isinstance(grasp_step['gripper_contact_target'], bool),
        }
    finally:
        env.close()

    # 6. Hook check against upstream SmolVLAPolicy.prepare_images
    tmp_dir = Path('artifacts/stage2/_check_hook_tmp')
    cfg = SimpleNamespace(
        image_features={'observation.images.image': None, 'observation.images.image2': None},
        resize_imgs_with_padding=(512, 512),
        compile_model=False,
        empty_cameras=0,
    )
    dummy = SimpleNamespace(config=cfg)
    dummy.prepare_images = lambda b: SmolVLAPolicy.prepare_images(dummy, b)
    batch = {k: torch.rand((1, 3, 256, 256)) for k in cfg.image_features}
    with stage2_image_intervention(
        dummy,
        lambda idx: StepIntervention(external_square=Square(10, 10, 20), wrist_mode='ablate_pad'),
        tmp_dir,
    ) as h:
        imgs, msks = dummy.prepare_images(batch)
        assert h.call_count == 1
        assert bool(msks[0].all().item()) is True and bool(msks[1].any().item()) is False
        assert torch.all(imgs[1] == -1.0)
    for f in tmp_dir.glob('*'):
        f.unlink()
    tmp_dir.rmdir()
    report['checks']['policy_hook_verified'] = True

    all_ok = (
        stage1_intact
        and deps_match
        and cuda_ok
        and vlm_ok
        and ext_mae < 0.1
        and wr_mae < 0.1
        and report['checks']['simulator']['ext_bowl_pixels'] > 0
        and report['checks']['simulator']['wrist_bowl_pixels'] > 0
    )
    report['status'] = 'passed' if all_ok else 'failed'
    out_path = Path('artifacts/stage2/environment_check.json')
    atomic_json(out_path, report)
    print(json.dumps(report, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
