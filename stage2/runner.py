"""Stage 2 experiment runner: dual-camera masking, wrist ablation, dynamic tracking, and grasp telemetry."""
import os
# Freeze offline Hugging Face Hub resolution before importing transformers/lerobot.
os.environ['HF_HUB_OFFLINE'] = '1'

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
import traceback

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.libero import _get_suite
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, resize_with_pad
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed

from stage2.io.state_pool import (
    load_state_pool,
    object_geometry,
    sha256_file,
    static_layout,
    validate_pool_for_env,
)
from stage2.io.storage import atomic_json, rebuild_index, recover_interrupted
from stage2.config import build_execution_order, load_and_validate_config, stage2_code_hash
from stage2.masking.geometry import (
    best_wrist_background_square,
    compute_target_square,
    coverage,
    mask_diagnostics,
    matched_background_square,
)
from stage2.masking.policy_hook import StepIntervention, stage2_image_intervention
from stage2.masking.segmentation import (
    extract_semantic_masks,
    policy_segmentation,
    render_segmentation,
    resolve_task_objects,
)
from stage2.metrics.grasp import GraspTracker


VALID_STATUSES = {'success', 'valid_task_failure', 'task_timeout'}


def bind_stage2_pool(vec, config):
    path = config.get('initial_state_pool')
    if not path:
        return None
    pool = load_state_pool(path, config.get('initial_state_pool_manifest'))
    manifest = pool.manifest
    if int(config['seed']) != int(manifest['policy_seed']):
        raise ValueError('Policy seed differs from pool protocol')
    ids = config['state_ids']
    if any(not 0 <= i < len(pool.states) for i in ids):
        raise ValueError('State index outside pool')
    if config['study_phase'] in ('smoke', 'pilot'):
        if ids != [manifest['pilot_state_id']]:
            raise ValueError('Smoke/pilot runs must use only the reserved pilot state')
    elif config['study_phase'] == 'formal':
        if not set(ids) <= set(manifest['formal_state_ids']):
            raise ValueError('Formal runs cannot include the reserved pilot state')

    env = vec.envs[0]
    validate_pool_for_env(pool, env)
    if env.num_steps_wait != manifest['num_steps_wait']:
        raise ValueError('Settling duration differs from state validation')
    if config.get('regions_file'):
        if sha256_file(config['regions_file']) != manifest['generation_manifest']['regions_sha256']:
            raise ValueError('regions_file differs from the state-pool geometry audit')
    env._init_states = pool.states
    env.init_states = True
    return pool


def record_initial_state_evidence(env, pool, state_id, source_state, output):
    layout = static_layout(env)
    names, positions, matrices = object_geometry(env)
    np.save(output / 'static_layout.npy', layout)
    np.save(output / 'object_positions.npy', positions)
    np.save(output / 'object_matrices.npy', matrices)
    (output / 'object_names.json').write_text(json.dumps(names))
    result = {
        'static_layout_sha256': hashlib.sha256(layout.tobytes()).hexdigest(),
        'initial_state_bundle_id': hashlib.sha256(
            np.asarray(source_state).tobytes() + layout.tobytes()
        ).hexdigest(),
    }
    if pool is not None:
        settled = np.asarray(env._env.get_sim_state())
        deltas = {
            'state': float(np.abs(settled - pool.settled_states[state_id]).max()),
            'static_layout': float(np.abs(layout - pool.static_layouts[state_id]).max()),
            'object_positions': float(np.abs(positions - pool.object_positions[state_id]).max()),
            'object_matrices': float(np.abs(matrices - pool.object_matrices[state_id]).max()),
        }
        tol = pool.manifest['state_replay_atol']
        static_tol = pool.manifest['static_layout_replay_atol']
        if (
            deltas['state'] > tol
            or deltas['static_layout'] > static_tol
            or deltas['object_positions'] > tol
            or deltas['object_matrices'] > tol
        ):
            raise RuntimeError(f'Generated state bundle replay differs: {deltas}')
        if env._env.check_success():
            raise RuntimeError('Initial state already satisfies the goal')
        result['generated_state_replay_deltas'] = deltas
    return result


def _camera_to_wrist_mode(camera_mode):
    return {
        'external_only': 'keep',
        'wrist_ablate_pad': 'ablate_pad',
        'wrist_ablate_gray': 'ablate_gray',
        'dual_camera_mask': 'mask',
    }[camera_mode]


def _other_masks_for_role(masks, semantics, role):
    if role == 'manipulated_object':
        other_task = masks['placement_destination']
        self_names = {semantics.manipulated_object}
    elif role == 'placement_destination':
        other_task = masks['manipulated_object']
        self_names = {semantics.placement_destination}
    elif role == 'both':
        other_task = np.zeros_like(masks['manipulated_object'])
        self_names = {semantics.manipulated_object, semantics.placement_destination}
    else:
        raise ValueError(f'Unknown target_role: {role}')

    other_named = np.zeros_like(masks['manipulated_object'])
    all_named = np.zeros_like(masks['manipulated_object'])
    for name, m in masks['per_object'].items():
        all_named |= m
        if name not in self_names:
            other_named |= m
    return other_task, other_named, all_named


def _compute_view_squares(masks, semantics, cond):
    kind = cond['kind']
    if kind == 'baseline':
        return None, None, None

    role = cond['target_role']
    target = masks[role]
    if not target.any():
        return None, None, {'target_visible': False}

    other_task, other_named, all_named = _other_masks_for_role(masks, semantics, role)
    target_sq = compute_target_square(
        target,
        cond['coverage'],
        placement=cond['mask_placement'],
        priority_penalties=(other_task, other_named, masks['robot']),
        side_slack=cond['side_slack'],
    )
    target_diag = mask_diagnostics(target_sq, masks, role)

    if kind == 'target':
        return target_sq, None, {'target_visible': True, 'target': target_diag}

    # kind == 'background'
    if cond['background_policy'] == 'strict_tabletop':
        forbidden = (~masks['tabletop']) | masks['task_involved'] | masks['robot'] | all_named
        allowed = masks['tabletop']
    else:
        forbidden = masks['task_involved'] | masks['robot']
        allowed = None
    bg_sq = matched_background_square(
        target_sq.side,
        cond['background_anchor'],
        forbidden_mask=forbidden,
        allowed_mask=allowed,
    )
    bg_diag = mask_diagnostics(bg_sq, masks, role)
    return bg_sq, target_sq, {'target_visible': True, 'target_reference': target_diag, 'background': bg_diag}


def _compute_wrist_square(wmasks, semantics, cond):
    if cond['camera_mode'] != 'dual_camera_mask' or cond['kind'] == 'baseline':
        return None, None
    role = cond['target_role']
    wtarget = wmasks[role]
    if not wtarget.any():
        return None, {'wrist_target_visible': False}

    other_task, other_named, all_named = _other_masks_for_role(wmasks, semantics, role)
    try:
        wtarget_sq = compute_target_square(
            wtarget,
            cond['coverage'],
            placement=cond['mask_placement'],
            priority_penalties=(other_task, other_named, wmasks['robot']),
            side_slack=cond['side_slack'],
        )
    except ValueError:
        return None, {'wrist_target_visible': True, 'wrist_square_unavailable': True}

    if cond['kind'] == 'target':
        return wtarget_sq, {'wrist_target_visible': True, 'wrist_target': mask_diagnostics(wtarget_sq, wmasks, role)}

    # Background in wrist view
    wmode = cond['wrist_bg_mode']
    if wmode == 'none':
        return None, {'wrist_target_visible': True, 'wrist_bg_mode': 'none'}
    if wmode == 'matched_tabletop':
        forbidden = (~wmasks['tabletop']) | wmasks['task_involved'] | wmasks['robot'] | all_named
        preferred = wmasks['tabletop']
    else:
        forbidden = wmasks['task_involved'] | wmasks['robot']
        preferred = wmasks['tabletop']
    wbg_sq, strict_clean = best_wrist_background_square(
        wtarget_sq.side, forbidden_mask=forbidden, preferred_mask=preferred
    )
    diag = mask_diagnostics(wbg_sq, wmasks, role)
    diag['wrist_strict_clean'] = strict_clean
    return wbg_sq, {'wrist_target_visible': True, 'wrist_background': diag}


def _save_overlay(rgb_raw, target_mask, path):
    flipped = np.flip(rgb_raw, axis=(0, 1)).copy()
    tensor = torch.from_numpy(flipped).permute(2, 0, 1)[None].float() / 255.0
    resized = resize_with_pad(tensor, 512, 512, pad_value=0)[0].permute(1, 2, 0).numpy()
    overlay = np.rint(resized * 255.0).astype(np.uint8)
    overlay[target_mask] = [255, 0, 0]
    Image.fromarray(overlay).save(path)


class EpisodeMaskController:
    """Computes reset and per-step external/wrist squares and temporal coverage telemetry."""

    def __init__(self, env, semantics, cond, output_dir):
        self.env = env
        self.semantics = semantics
        self.cond = cond
        self.output_dir = Path(output_dir)
        self.wrist_mode = _camera_to_wrist_mode(cond['camera_mode'])

        self.init_ext_sq = None
        self.init_ext_target_sq = None
        self.init_wrist_sq = None
        self.init_geom = None
        self.last_ext_sq = None
        self.last_wrist_sq = None

    def on_reset(self, obs):
        seg_ext = policy_segmentation(render_segmentation(self.env, camera='agentview'))
        np.save(self.output_dir / 'segmentation_external.npy', seg_ext)
        masks_ext = extract_semantic_masks(seg_ext, self.semantics)

        if self.cond['kind'] != 'baseline':
            _save_overlay(obs['pixels']['image'], masks_ext[self.cond['target_role']], self.output_dir / 'target_overlay_external.png')

        ext_sq, ext_ref_sq, ext_diag = _compute_view_squares(masks_ext, self.semantics, self.cond)
        if self.cond['kind'] != 'baseline' and ext_sq is None:
            raise ValueError(f'Target role {self.cond["target_role"]} not visible at reset')

        wrist_sq = None
        wrist_diag = None
        if self.cond['camera_mode'] == 'dual_camera_mask':
            seg_wr = policy_segmentation(render_segmentation(self.env, camera='robot0_eye_in_hand'))
            np.save(self.output_dir / 'segmentation_wrist.npy', seg_wr)
            masks_wr = extract_semantic_masks(seg_wr, self.semantics)
            if self.cond['kind'] != 'baseline':
                _save_overlay(obs['pixels']['image2'], masks_wr[self.cond['target_role']], self.output_dir / 'target_overlay_wrist.png')
            wrist_sq, wrist_diag = _compute_wrist_square(masks_wr, self.semantics, self.cond)

        self.init_ext_sq = ext_sq
        self.init_ext_target_sq = ext_ref_sq if self.cond['kind'] == 'background' else ext_sq
        self.init_wrist_sq = wrist_sq
        self.last_ext_sq = ext_sq
        self.last_wrist_sq = wrist_sq

        self.init_geom = {
            'kind': self.cond['kind'],
            'target_role': self.cond['target_role'],
            'requested_coverage': self.cond['coverage'],
            'mask_placement': self.cond['mask_placement'],
            'background_anchor_id': self.cond.get('background_anchor_id'),
            'background_anchor': self.cond.get('background_anchor'),
            'camera_mode': self.cond['camera_mode'],
            'temporal_mode': self.cond['temporal_mode'],
            'external': ext_diag,
            'wrist': wrist_diag,
            'external_square': None if ext_sq is None else ext_sq.to_dict(),
            'wrist_square': None if wrist_sq is None else wrist_sq.to_dict(),
        }
        atomic_json(self.output_dir / 'reset_geometry.json', self.init_geom)

    def step_provider(self, step_idx):
        cond = self.cond
        if step_idx == 0:
            telem = self._step_telemetry(
                step_idx, self.init_ext_sq, self.init_wrist_sq,
                self.init_geom['external'], self.init_geom['wrist'],
            )
            return StepIntervention(
                external_square=self.init_ext_sq,
                wrist_mode=self.wrist_mode,
                wrist_square=self.init_wrist_sq,
                telemetry=telem,
            )

        need_ext_live = (
            cond['kind'] != 'baseline'
            and (
                (cond['temporal_mode'] == 'dynamic_tracking' and step_idx % cond['track_every_n_steps'] == 0)
                or (cond['temporal_mode'] == 'static_initial' and cond['audit_live_coverage'])
            )
        )
        need_wr_live = (
            cond['camera_mode'] == 'dual_camera_mask'
            and cond['kind'] != 'baseline'
            and cond['temporal_mode'] == 'dynamic_tracking'
            and step_idx % cond['track_every_n_steps'] == 0
        )

        ext_sq = self.last_ext_sq
        ext_diag = None
        if need_ext_live:
            seg_ext = policy_segmentation(render_segmentation(self.env, camera='agentview'))
            masks_ext = extract_semantic_masks(seg_ext, self.semantics)
            role = cond['target_role']
            if cond['temporal_mode'] == 'static_initial':
                ext_sq = self.init_ext_sq
                ext_diag = mask_diagnostics(ext_sq, masks_ext, role)
            else:
                # dynamic_tracking
                if cond['kind'] == 'target':
                    if masks_ext[role].any():
                        try:
                            new_sq, _, ext_diag = _compute_view_squares(masks_ext, self.semantics, cond)
                            ext_sq = new_sq
                            self.last_ext_sq = new_sq
                        except ValueError:
                            ext_sq = self.last_ext_sq if cond['occluded_fallback'] == 'last_valid' else None
                            ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'cannot_fit'}
                    else:
                        ext_sq = self.last_ext_sq if cond['occluded_fallback'] == 'last_valid' else None
                        ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'target_not_visible'}
                else:
                    # dynamic background tracking
                    if cond['bg_area_mode'] == 'initial_target_size':
                        ext_sq = self.init_ext_sq
                        ext_diag = mask_diagnostics(ext_sq, masks_ext, role)
                    else:
                        try:
                            new_sq, _, ext_diag = _compute_view_squares(masks_ext, self.semantics, cond)
                            if new_sq is not None:
                                ext_sq = new_sq
                                self.last_ext_sq = new_sq
                            else:
                                ext_sq = self.last_ext_sq if cond['occluded_fallback'] == 'last_valid' else None
                        except ValueError:
                            ext_sq = self.last_ext_sq if cond['occluded_fallback'] == 'last_valid' else None
                            ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'bg_overlap_fallback'}

        wr_sq = self.last_wrist_sq
        wr_diag = None
        if need_wr_live:
            seg_wr = policy_segmentation(render_segmentation(self.env, camera='robot0_eye_in_hand'))
            masks_wr = extract_semantic_masks(seg_wr, self.semantics)
            wr_sq, wr_diag = _compute_wrist_square(masks_wr, self.semantics, cond)
            self.last_wrist_sq = wr_sq

        telem = self._step_telemetry(step_idx, ext_sq, wr_sq, ext_diag, wr_diag)
        return StepIntervention(
            external_square=ext_sq,
            wrist_mode=self.wrist_mode,
            wrist_square=wr_sq,
            telemetry=telem,
        )

    def _step_telemetry(self, step_idx, ext_sq, wr_sq, ext_diag, wr_diag):
        cov = None
        other_px = None
        if isinstance(ext_diag, dict):
            if 'target' in ext_diag and isinstance(ext_diag['target'], dict):
                cov = ext_diag['target'].get('target_coverage')
                other_px = ext_diag['target'].get('other_named_object_pixels')
            elif 'background' in ext_diag and isinstance(ext_diag['background'], dict):
                cov = ext_diag['background'].get('target_coverage')
                other_px = ext_diag['background'].get('other_named_object_pixels')
            elif 'target_coverage' in ext_diag:
                cov = ext_diag.get('target_coverage')
                other_px = ext_diag.get('other_named_object_pixels')
        return {
            'step_idx': step_idx,
            'external_bbox': None if ext_sq is None else list(ext_sq.bbox),
            'wrist_bbox': None if wr_sq is None else list(wr_sq.bbox),
            'live_target_coverage': cov,
            'live_other_named_object_pixels': other_px,
            'wrist_diag': wr_diag,
        }


def execute_episode(vec, policy, processors, config, semantics, state_id, cond, output, pool=None):
    output.mkdir(parents=True, exist_ok=True)
    env = vec.envs[0]
    original_reset, original_step = env.reset, env.step
    controller = EpisodeMaskController(env, semantics, cond, output)
    context = {'ready': False, 'tracker': None}
    steps = []
    frames_ext = []
    frames_wrist = []

    state = np.asarray(env._init_states[state_id])
    environment_seed = int(config['seed']) if pool is None else int(pool.reset_seeds[state_id])

    def reset(*args, **kwargs):
        if pool is not None:
            env.init_state_id = state_id
            kwargs['seed'] = environment_seed
        obs, info = original_reset(*args, **kwargs)
        if not context['ready']:
            controller.on_reset(obs)
            context['tracker'] = GraspTracker(
                env,
                semantics.manipulated_object,
                semantics.placement_destination,
                lift_threshold_m=config['lift_threshold_m'],
                min_consecutive_steps=config['min_consecutive_grasp_steps'],
            )
            context['initial_evidence'] = record_initial_state_evidence(env, pool, state_id, state, output)
            context['policy_cuda_rng_sha256'] = hashlib.sha256(
                torch.cuda.get_rng_state().cpu().numpy().tobytes()
            ).hexdigest()
            context['ready'] = True
            np.save(output / 'initial_state.npy', state)
            settled = np.asarray(env._env.get_sim_state())
            np.save(output / 'settled_state.npy', settled)
            context['settled_state_sha256'] = hashlib.sha256(settled.tobytes()).hexdigest()
            for key, rgb in obs['pixels'].items():
                Image.fromarray(rgb).save(output / f'raw_{key}.png')
            if config['record_video']:
                frames_ext.append(np.flip(obs['pixels']['image'], axis=(0, 1)).copy())
                if config['record_wrist_video']:
                    frames_wrist.append(np.flip(obs['pixels']['image2'], axis=(0, 1)).copy())
        return obs, info

    def step(action):
        assert action.shape == (7,) and np.isfinite(action).all()
        obs, reward, terminated, truncated, info = original_step(action)
        env_step = len(steps) + 1
        grasp_info = context['tracker'].update(env, obs, env_step)
        steps.append({
            'env_step': env_step,
            'action': action.tolist(),
            'eef_pos': obs['robot_state']['eef']['pos'].tolist(),
            'success': bool(info['is_success']),
            'reward': float(reward),
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            **grasp_info,
        })
        if config['record_video']:
            frames_ext.append(np.flip(obs['pixels']['image'], axis=(0, 1)).copy())
            if config['record_wrist_video']:
                frames_wrist.append(np.flip(obs['pixels']['image2'], axis=(0, 1)).copy())
        return obs, reward, terminated, truncated, info

    env.reset, env.step = reset, step
    env.init_state_id = state_id
    for processor in processors:
        processor.reset()
    policy.reset()
    set_seed(config['seed'])
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    result = {
        'success': None,
        'grasp_success': None,
        'grasp_summary': None,
        'error_type': None,
        'status': 'infrastructure_failure',
        'condition': cond['name'],
        'condition_kind': cond['kind'],
        'target_role': cond['target_role'],
        'requested_coverage': cond['coverage'],
        'is_diagnostic': cond['is_diagnostic'],
        'camera_mode': cond['camera_mode'],
        'wrist_mode': controller.wrist_mode,
        'temporal_mode': cond['temporal_mode'],
        'mask_placement': cond['mask_placement'],
        'background_policy': cond['background_policy'],
        'background_anchor_id': cond.get('background_anchor_id'),
        'background_anchor': cond.get('background_anchor'),
        'mask_geometry': None,
        'target_coverage': None,
        'temporal_coverage_summary': None,
        'state_sha256': hashlib.sha256(state.tobytes()).hexdigest(),
        'policy_seed': int(config['seed']),
        'environment_reset_seed': environment_seed,
        'initial_state_origin': 'native_benchmark' if pool is None else 'generated_seeded_reset',
        'initial_state_pool_file': None if pool is None else str(pool.path),
        'initial_state_pool_manifest_file': None if pool is None else str(pool.path.with_name('pool.json')),
        'initial_state_pool_sha256': None if pool is None else pool.sha256,
        'initial_state_pool_manifest_sha256': None if pool is None else pool.manifest_sha256,
    }
    step_records = []
    try:
        with stage2_image_intervention(
            policy,
            controller.step_provider,
            output,
            save_every_n_steps=config['save_every_n_steps'],
        ) as handle:
            with torch.no_grad():
                data = rollout(vec, policy, *processors[:2], *processors[2:], seeds=[environment_seed])
            result['inference_calls'] = handle.call_count
            step_records = handle.step_records

        assert len(steps) > 0 and result['inference_calls'] == len(steps)
        success = bool(data['success'].any().item())
        assert success == any(s['success'] for s in steps), 'Success predicate mismatch'
        if success:
            status = 'success'
        elif any(s['terminated'] for s in steps):
            status = 'valid_task_failure'
        else:
            assert len(steps) == env._max_episode_steps
            status = 'task_timeout'

        grasp_summary = context['tracker'].summary(task_success=success)
        result.update(
            success=success,
            status=status,
            grasp_success=grasp_summary['grasp_success'],
            grasp_summary=grasp_summary,
        )
    except Exception as exc:
        result.update(error_type=type(exc).__name__, traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        env.reset, env.step = original_reset, original_step
        result.update(
            env_steps=len(steps),
            elapsed_time=time.monotonic() - started,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        result.update(context.get('initial_evidence', {}))
        result['policy_cuda_rng_sha256'] = context.get('policy_cuda_rng_sha256')
        result['settled_state_sha256'] = context.get('settled_state_sha256')
        result['mask_geometry'] = controller.init_geom

        if controller.init_geom and controller.init_geom.get('external'):
            ext_meta = controller.init_geom['external']
            if 'target' in ext_meta and isinstance(ext_meta['target'], dict):
                result['target_coverage'] = ext_meta['target'].get('target_coverage')
            elif 'background' in ext_meta and isinstance(ext_meta['background'], dict):
                result['target_coverage'] = ext_meta['background'].get('target_coverage')

        # Merge per-step mask telemetry into steps.jsonl
        cov_values = []
        for idx, step_row in enumerate(steps):
            if idx < len(step_records):
                telem = step_records[idx].get('telemetry') or {}
                step_row['mask_telemetry'] = telem
                if telem.get('live_target_coverage') is not None:
                    cov_values.append(float(telem['live_target_coverage']))
        if cov_values:
            result['temporal_coverage_summary'] = {
                'n_measured_steps': len(cov_values),
                'min_coverage': float(min(cov_values)),
                'mean_coverage': float(np.mean(cov_values)),
                'max_coverage': float(max(cov_values)),
            }

        (output / 'steps.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in steps))
        if frames_ext:
            try:
                imageio.mimsave(output / 'rollout_external.mp4', frames_ext, fps=30, macro_block_size=1)
                if frames_wrist:
                    imageio.mimsave(output / 'rollout_wrist.mp4', frames_wrist, fps=30, macro_block_size=1)
            except Exception as exc:
                result.update(
                    success=None,
                    status='infrastructure_failure',
                    error_type='VideoWriteError',
                    traceback=str(exc),
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stop-after', type=int, default=None)
    args = parser.parse_args()

    if args.stop_after is not None and args.stop_after < 1:
        raise ValueError('--stop-after must be positive')

    config = load_and_validate_config(args.config)
    code_hash = stage2_code_hash()
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        commit = 'uncommitted'
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    root = Path(config['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'stage': 'stage2',
        'config_hash': digest,
        'code_hash': code_hash,
        'git_commit': commit,
        'config': config,
    }
    if (root / 'manifest.json').exists():
        previous = json.loads((root / 'manifest.json').read_text())
        if previous['config_hash'] != digest:
            raise ValueError('Resume config differs from the frozen Stage 2 run; use a new output directory')
        if previous.get('code_hash') != code_hash:
            recover_interrupted(root)
            historical = rebuild_index(root)
            keys = [(r['state_id'], r['condition']) for r in historical if r['status'] != 'infrastructure_failure']
            expected = {(s, c['name']) for s in config['state_ids'] for c in config['conditions']}
            if len(keys) == len(set(keys)) and set(keys) == expected:
                print('All Stage 2 episodes completed under recorded code version; no inference run.')
                return
            raise ValueError('Partial Stage 2 run code differs; cannot resume with modified code')
    else:
        atomic_json(root / 'manifest.json', manifest)

    recover_interrupted(root)
    rows = rebuild_index(root)
    done = {(r['state_id'], r['condition']) for r in rows if r['status'] != 'infrastructure_failure'}

    cond_by_name = {c['name']: c for c in config['conditions']}
    order = build_execution_order(
        config['state_ids'],
        [c['name'] for c in config['conditions']],
        config['order_seed'],
        scope=config['randomization_scope'],
        shuffle_layouts=config['shuffle_layouts'],
    )
    order_record = {
        'order_seed': config['order_seed'],
        'randomization_scope': config['randomization_scope'],
        'shuffle_layouts': config['shuffle_layouts'],
        'full_order': [list(pair) for pair in order],
    }
    if (root / 'execution_order.json').exists():
        saved = json.loads((root / 'execution_order.json').read_text())
        if saved != order_record:
            raise ValueError('Saved Stage 2 execution order does not match configuration')
    else:
        atomic_json(root / 'execution_order.json', order_record)

    pending = [pair for pair in order if pair not in done]
    if not pending:
        print('All configured Stage 2 episodes already completed; no inference run.')
        return

    source = json.loads(Path('configs/source_versions.json').read_text())
    assert config['checkpoint'] == source['checkpoint']['repo_id']
    revision = source['checkpoint']['revision']

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    snapshot = snapshot_download(config['checkpoint'], revision=revision, local_files_only=True)
    base_ref = Path(os.environ['HF_HOME']) / 'hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct/refs/main'
    assert base_ref.read_text().strip() == source['vision_language_base']['revision']

    cfg = PreTrainedConfig.from_pretrained(snapshot)
    cfg.device = 'cuda'
    cfg.pretrained_path = Path(snapshot)
    env_cfg = LiberoConfig(
        task=config['suite'], task_ids=[config['task_id']], episode_length=config['horizon']
    )
    vec = make_env(env_cfg, n_envs=1, use_async_envs=False)[config['suite']][config['task_id']]
    try:
        pool = bind_stage2_pool(vec, config)
        suite = _get_suite(config['suite'])
        semantics = resolve_task_objects(vec.envs[0], suite.get_task(config['task_id']))

        policy = SmolVLAPolicy.from_pretrained(snapshot, config=cfg, strict=True)
        policy.eval()
        assert next(policy.parameters()).device.type == 'cuda'

        pre, post = make_pre_post_processors(
            cfg,
            pretrained_path=snapshot,
            preprocessor_overrides={
                'device_processor': {'device': 'cuda'},
                'rename_observations_processor': {'rename_map': {}},
            },
        )
        env_pre, env_post = make_env_pre_post_processors(env_cfg, cfg)
        processors = (env_pre, env_post, pre, post)
        runtime_flags = {
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'use_amp': cfg.use_amp,
            'parameter_dtypes': sorted({str(p.dtype) for p in policy.parameters()}),
        }
        atomic_json(root / 'inference_settings.json', {'policy': asdict(cfg), 'runtime': runtime_flags})

        new_count = 0
        for state_id, cond_name in pending:
            if not 0 <= state_id < len(vec.envs[0]._init_states):
                raise ValueError('State index out of range')
            cond = cond_by_name[cond_name]
            episode = root / 'episodes' / f'state{state_id:03d}_{cond_name}'
            attempt = episode / f'attempt{len(list(episode.glob("attempt*"))) + 1:03d}'
            metadata = {
                'stage': 'stage2',
                'suite': config['suite'],
                'task_id': config['task_id'],
                'state_id': state_id,
                'condition': cond_name,
                'seed': config['seed'],
                'order_seed': config['order_seed'],
                'randomization_scope': config['randomization_scope'],
                'checkpoint_revision': revision,
                'git_commit': commit,
                'code_hash': code_hash,
                'config_hash': digest,
                'study_phase': config['study_phase'],
                'data_origin': 'real_rollout',
                'attempt_dir': str(attempt),
                'runtime_flags': runtime_flags,
                'machine_id': config.get('machine_id', socket.gethostname()),
                'config_version': config.get('config_version', 'stage2-v1'),
            }
            atomic_json(attempt / 'attempt_manifest.json', metadata)
            result = execute_episode(
                vec, policy, processors, config, semantics, state_id, cond, attempt, pool=pool
            )
            result.update(metadata)
            result.update(
                task_instruction=vec.envs[0].task_description,
                manipulated_object=semantics.manipulated_object,
                placement_destination=semantics.placement_destination,
                control_mode=vec.envs[0].control_mode,
                horizon=config['horizon'],
                action_execution_horizon=cfg.n_action_steps,
            )
            atomic_json(attempt / 'result.json', result)
            rows = rebuild_index(root)
            print(json.dumps({
                'state_id': state_id,
                'condition': cond_name,
                'status': result['status'],
                'success': result['success'],
                'grasp_success': result['grasp_success'],
                'env_steps': result['env_steps'],
                'elapsed_s': round(result['elapsed_time'], 2),
            }, ensure_ascii=False), flush=True)
            if result['status'] == 'infrastructure_failure':
                raise RuntimeError(f'Technical failure; see {attempt}')
            new_count += 1
            if args.stop_after is not None and new_count >= args.stop_after:
                break

        expected_conds = {c['name'] for c in config['conditions']}
        complete = {
            s: sorted(r['condition'] for r in rows if r['state_id'] == s and r['status'] != 'infrastructure_failure')
            for s in config['state_ids']
        }
        atomic_json(
            root / 'completeness.json',
            {
                'conditions': complete,
                'complete_blocks': {s: set(cs) == expected_conds for s, cs in complete.items()},
            },
        )
    finally:
        vec.close()


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        error_dir = Path('artifacts/stage2/runner_errors')
        error_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            error_dir / f'{time.time_ns()}.json',
            {
                'status': 'infrastructure_failure',
                'success': None,
                'error_type': type(exc).__name__,
                'traceback': traceback.format_exc(),
                'argv': __import__('sys').argv,
            },
        )
        raise
