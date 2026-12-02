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
    cap_square_side,
    compute_target_square,
    coverage,
    expand_and_shift_square,
    mask_diagnostics,
    matched_background_square_flexible,
    matched_background_square_min_leakage,
)
from stage2.masking.policy_hook import GRAY_FLOAT, StepIntervention, stage2_image_intervention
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


def _role_union_key(role):
    return 'both' if role == 'both_separate' else role


def _other_masks_for_role(masks, semantics, role):
    if role == 'manipulated_object':
        other_task = masks['placement_destination']
        self_names = {semantics.manipulated_object}
    elif role == 'placement_destination':
        other_task = masks['manipulated_object']
        self_names = {semantics.placement_destination}
    elif role in ('both', 'both_separate'):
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


def _union_box_mask(squares, shape):
    mask = np.zeros(shape, dtype=bool)
    for sq in squares:
        x0, y0, x1, y1 = sq.bbox
        mask[y0:y1, x0:x1] = True
    return mask


def _compute_single_square(masks, semantics, cond, role, *, is_wrist=False):
    target = masks[role]
    if not target.any():
        return None
    other_task, other_named, _ = _other_masks_for_role(masks, semantics, role)
    sq = compute_target_square(
        target,
        cond['coverage'],
        placement=cond['mask_placement'],
        priority_penalties=(other_task, other_named, masks['robot']),
        side_slack=cond['side_slack'],
    )
    scale = cond['wrist_side_scale'] if is_wrist else cond['side_scale']
    off = cond['offcenter_frac'] if cond['kind'] == 'target' else [0.0, 0.0]
    if scale != 1.0 or off != [0.0, 0.0]:
        sq = expand_and_shift_square(
            sq,
            side_scale=scale,
            offcenter_frac=off,
            must_cover_mask=(target if cond['coverage'] >= 1.0 - 1e-9 else None),
        )
    if is_wrist:
        sq = cap_square_side(sq, cond['max_wrist_side'], target_mask=target)
    return sq


def _compute_view_squares_list(masks, semantics, cond):
    kind = cond['kind']
    if kind == 'baseline':
        return [], [], None

    role = cond['target_role']
    subroles = ['manipulated_object', 'placement_destination'] if role == 'both_separate' else [role]
    target_sqs = []
    target_diags = []
    for sr in subroles:
        tsq = _compute_single_square(masks, semantics, cond, sr, is_wrist=False)
        if tsq is None:
            return [], [], {'target_visible': False, 'missing_role': sr}
        target_sqs.append(tsq)
        target_diags.append(mask_diagnostics(tsq, masks, sr))

    union_role = _role_union_key(role)
    if len(target_sqs) == 1:
        summary_target_diag = target_diags[0]
    else:
        union_target_mask = masks[union_role]
        union_box = _union_box_mask(target_sqs, union_target_mask.shape)
        union_cov = float((union_box & union_target_mask).sum() / max(1, int(union_target_mask.sum())))
        summary_target_diag = {
            **target_diags[0],
            'target_coverage': union_cov,
            'pixel_area': int(sum(sq.area for sq in target_sqs)),
            'squares': [sq.to_dict() for sq in target_sqs],
            'per_role': {sr: d for sr, d in zip(subroles, target_diags)},
        }

    if kind == 'target':
        return target_sqs, [], {'target_visible': True, 'target': summary_target_diag}

    # kind == 'background'
    _, _, all_named = _other_masks_for_role(masks, semantics, union_role)
    policy = cond['background_policy']
    anchors = cond.get('background_anchors') or [cond['background_anchor']]
    bg_sqs = []
    bg_diags = []

    if policy == 'strict_tabletop_preferred':
        hard_forb = (masks['task_involved'] | masks['robot']).copy()
        soft_forb = (~masks['tabletop']) | all_named
        for tsq, anchor, sr in zip(target_sqs, anchors, subroles):
            bg_sq, shifted, soft_leak = matched_background_square_min_leakage(
                tsq.side,
                anchor,
                hard_forbidden=hard_forb,
                soft_forbidden=soft_forb,
            )
            x0, y0, x1, y1 = bg_sq.bbox
            hard_forb[y0:y1, x0:x1] = True
            bdiag = mask_diagnostics(bg_sq, masks, sr)
            bdiag['anchor_shifted'] = shifted
            bdiag['soft_leakage_pixels'] = int(soft_leak)
            bg_sqs.append(bg_sq)
            bg_diags.append(bdiag)
    else:
        if policy == 'strict_tabletop':
            forbidden = ((~masks['tabletop']) | masks['task_involved'] | masks['robot'] | all_named).copy()
            allowed = masks['tabletop']
        else:
            forbidden = (masks['task_involved'] | masks['robot']).copy()
            allowed = None

        for tsq, anchor, sr in zip(target_sqs, anchors, subroles):
            bg_sq, shifted = matched_background_square_flexible(
                tsq.side,
                anchor,
                forbidden_mask=forbidden,
                allowed_mask=allowed,
                allow_shift=cond['allow_bg_shift_if_needed'],
            )
            x0, y0, x1, y1 = bg_sq.bbox
            forbidden[y0:y1, x0:x1] = True
            bdiag = mask_diagnostics(bg_sq, masks, sr)
            bdiag['anchor_shifted'] = shifted
            bg_sqs.append(bg_sq)
            bg_diags.append(bdiag)

    if len(bg_sqs) == 1:
        summary_bg_diag = bg_diags[0]
    else:
        summary_bg_diag = {
            **bg_diags[0],
            'pixel_area': int(sum(sq.area for sq in bg_sqs)),
            'squares': [sq.to_dict() for sq in bg_sqs],
            'per_role': {sr: d for sr, d in zip(subroles, bg_diags)},
            'anchor_shifted': any(d['anchor_shifted'] for d in bg_diags),
            'soft_leakage_pixels': int(sum(d.get('soft_leakage_pixels', 0) for d in bg_diags)),
        }
    return bg_sqs, target_sqs, {
        'target_visible': True,
        'target_reference': summary_target_diag,
        'background': summary_bg_diag,
    }


def _compute_wrist_squares_list(wmasks, semantics, cond):
    if cond['camera_mode'] != 'dual_camera_mask' or cond['kind'] == 'baseline':
        return [], None
    role = cond['target_role']
    subroles = ['manipulated_object', 'placement_destination'] if role == 'both_separate' else [role]
    wtarget_sqs = []
    wtarget_roles = []
    for sr in subroles:
        if not wmasks[sr].any():
            continue
        try:
            wsq = _compute_single_square(wmasks, semantics, cond, sr, is_wrist=True)
        except ValueError:
            return [], {'wrist_target_visible': True, 'wrist_square_unavailable': True, 'role': sr}
        if wsq is not None and wsq.area > 0:
            wtarget_sqs.append(wsq)
            wtarget_roles.append(sr)

    if not wtarget_sqs:
        return [], {'wrist_target_visible': False}

    if cond['kind'] == 'target':
        diags = [mask_diagnostics(sq, wmasks, sr) for sq, sr in zip(wtarget_sqs, wtarget_roles)]
        diag = diags[0] if len(diags) == 1 else {
            **diags[0],
            'squares': [sq.to_dict() for sq in wtarget_sqs],
            'per_role': {sr: d for sr, d in zip(wtarget_roles, diags)},
        }
        return wtarget_sqs, {'wrist_target_visible': True, 'wrist_target': diag}

    # Background in wrist view
    wmode = cond['wrist_bg_mode']
    if wmode == 'none':
        return [], {'wrist_target_visible': True, 'wrist_bg_mode': 'none'}
    _, _, all_named = _other_masks_for_role(wmasks, semantics, _role_union_key(role))
    if wmode == 'matched_tabletop':
        forbidden = ((~wmasks['tabletop']) | wmasks['task_involved'] | wmasks['robot'] | all_named).copy()
        preferred = wmasks['tabletop']
    else:
        forbidden = (wmasks['task_involved'] | wmasks['robot']).copy()
        preferred = wmasks['tabletop']

    wbg_sqs = []
    wbg_diags = []
    for wtsq, sr in zip(wtarget_sqs, wtarget_roles):
        wbg_sq, strict_clean = best_wrist_background_square(
            wtsq.side,
            forbidden_mask=forbidden,
            preferred_mask=preferred,
            prefer_position=cond['wrist_bg_prefer'],
        )
        x0, y0, x1, y1 = wbg_sq.bbox
        forbidden[y0:y1, x0:x1] = True
        d = mask_diagnostics(wbg_sq, wmasks, sr)
        d['wrist_strict_clean'] = strict_clean
        wbg_sqs.append(wbg_sq)
        wbg_diags.append(d)

    diag = wbg_diags[0] if len(wbg_diags) == 1 else {
        **wbg_diags[0],
        'squares': [sq.to_dict() for sq in wbg_sqs],
        'per_role': {sr: d for sr, d in zip(wtarget_roles, wbg_diags)},
        'wrist_strict_clean': all(d['wrist_strict_clean'] for d in wbg_diags),
    }
    return wbg_sqs, {'wrist_target_visible': True, 'wrist_background': diag}


def _policy_rgb_float(rgb_raw):
    flipped = np.flip(rgb_raw, axis=(0, 1)).copy()
    tensor = torch.from_numpy(flipped).permute(2, 0, 1)[None].float() / 255.0
    return resize_with_pad(tensor, 512, 512, pad_value=0)[0].permute(1, 2, 0).numpy()


def _median_table_rgb(rgb_raw, tabletop_mask, fallback=(GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)):
    if tabletop_mask is None or int(tabletop_mask.sum()) < 20:
        return tuple(float(v) for v in fallback)
    resized = _policy_rgb_float(rgb_raw)
    med = np.median(resized[tabletop_mask], axis=0)
    return tuple(float(v) for v in med)


def _save_overlay(rgb_raw, target_mask, path):
    resized = _policy_rgb_float(rgb_raw)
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

        self.init_ext_sqs = []
        self.init_ext_target_sqs = []
        self.init_wrist_sqs = []
        self.init_geom = None
        self.last_ext_sqs = []
        self.last_wrist_sqs = []
        self.ext_fill_rgb = (GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)
        self.wrist_fill_rgb = (GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT)

    def _make_intervention(self, step_idx, ext_sqs, wr_sqs, ext_diag, wr_diag):
        telem = self._step_telemetry(step_idx, ext_sqs, wr_sqs, ext_diag, wr_diag)
        return StepIntervention(
            external_square=(ext_sqs[0] if ext_sqs else None),
            external_squares=tuple(ext_sqs),
            wrist_mode=self.wrist_mode,
            wrist_square=(wr_sqs[0] if wr_sqs else None),
            wrist_squares=tuple(wr_sqs),
            appearance=self.cond['mask_appearance'],
            ext_fill_rgb=self.ext_fill_rgb,
            wrist_fill_rgb=self.wrist_fill_rgb,
            telemetry=telem,
        )

    def _union_coverage(self, sqs, masks, role):
        if not sqs:
            return {'target_coverage': 0.0, 'other_named_object_pixels': 0}
        union_role = _role_union_key(role)
        target_mask = masks[union_role]
        union_box = _union_box_mask(sqs, target_mask.shape)
        cov = float((union_box & target_mask).sum() / max(1, int(target_mask.sum())))
        _, other_named, _ = _other_masks_for_role(masks, self.semantics, union_role)
        return {
            'target_coverage': cov,
            'other_named_object_pixels': int((union_box & other_named).sum()),
        }

    def on_reset(self, obs):
        seg_ext = policy_segmentation(render_segmentation(self.env, camera='agentview'))
        np.save(self.output_dir / 'segmentation_external.npy', seg_ext)
        masks_ext = extract_semantic_masks(seg_ext, self.semantics)
        self.ext_fill_rgb = _median_table_rgb(obs['pixels']['image'], masks_ext['tabletop'])
        self.wrist_fill_rgb = self.ext_fill_rgb

        if self.cond['kind'] != 'baseline':
            union_role = _role_union_key(self.cond['target_role'])
            _save_overlay(obs['pixels']['image'], masks_ext[union_role], self.output_dir / 'target_overlay_external.png')

        ext_sqs, ext_ref_sqs, ext_diag = _compute_view_squares_list(masks_ext, self.semantics, self.cond)
        if self.cond['kind'] != 'baseline' and not ext_sqs:
            raise ValueError(f'Target role {self.cond["target_role"]} not visible at reset')

        wrist_sqs = []
        wrist_diag = None
        if self.cond['camera_mode'] == 'dual_camera_mask':
            seg_wr = policy_segmentation(render_segmentation(self.env, camera='robot0_eye_in_hand'))
            np.save(self.output_dir / 'segmentation_wrist.npy', seg_wr)
            masks_wr = extract_semantic_masks(seg_wr, self.semantics)
            self.wrist_fill_rgb = _median_table_rgb(
                obs['pixels']['image2'], masks_wr['tabletop'], fallback=self.ext_fill_rgb
            )
            if self.cond['kind'] != 'baseline':
                union_role = _role_union_key(self.cond['target_role'])
                _save_overlay(obs['pixels']['image2'], masks_wr[union_role], self.output_dir / 'target_overlay_wrist.png')
            wrist_sqs, wrist_diag = _compute_wrist_squares_list(masks_wr, self.semantics, self.cond)

        self.init_ext_sqs = ext_sqs
        self.init_ext_target_sqs = ext_ref_sqs if self.cond['kind'] == 'background' else ext_sqs
        self.init_wrist_sqs = wrist_sqs
        self.last_ext_sqs = ext_sqs
        self.last_wrist_sqs = wrist_sqs

        self.init_geom = {
            'kind': self.cond['kind'],
            'target_role': self.cond['target_role'],
            'requested_coverage': self.cond['coverage'],
            'side_scale': self.cond['side_scale'],
            'wrist_side_scale': self.cond['wrist_side_scale'],
            'max_wrist_side': self.cond['max_wrist_side'],
            'wrist_bg_prefer': self.cond['wrist_bg_prefer'],
            'offcenter_frac': self.cond['offcenter_frac'],
            'mask_placement': self.cond['mask_placement'],
            'mask_appearance': self.cond['mask_appearance'],
            'background_anchor_id': self.cond.get('background_anchor_id'),
            'background_anchor': self.cond.get('background_anchor'),
            'background_anchor_ids': self.cond.get('background_anchor_ids', []),
            'background_anchors': self.cond.get('background_anchors', []),
            'camera_mode': self.cond['camera_mode'],
            'temporal_mode': self.cond['temporal_mode'],
            'wrist_tracking': self.cond['wrist_tracking'],
            'external': ext_diag,
            'wrist': wrist_diag,
            'external_square': None if not ext_sqs else ext_sqs[0].to_dict(),
            'external_squares': [sq.to_dict() for sq in ext_sqs],
            'external_target_squares': [sq.to_dict() for sq in self.init_ext_target_sqs],
            'wrist_square': None if not wrist_sqs else wrist_sqs[0].to_dict(),
            'wrist_squares': [sq.to_dict() for sq in wrist_sqs],
        }
        atomic_json(self.output_dir / 'reset_geometry.json', self.init_geom)

    def step_provider(self, step_idx):
        cond = self.cond
        if step_idx == 0:
            return self._make_intervention(
                step_idx, self.init_ext_sqs, self.init_wrist_sqs,
                self.init_geom['external'], self.init_geom['wrist'],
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
            and cond['wrist_tracking']
            and step_idx % cond['track_every_n_steps'] == 0
        )

        ext_sqs = self.last_ext_sqs
        ext_diag = None
        if need_ext_live:
            seg_ext = policy_segmentation(render_segmentation(self.env, camera='agentview'))
            masks_ext = extract_semantic_masks(seg_ext, self.semantics)
            role = cond['target_role']
            if cond['temporal_mode'] == 'static_initial':
                ext_sqs = self.init_ext_sqs
                ext_diag = self._union_coverage(ext_sqs, masks_ext, role)
            else:
                # dynamic_tracking
                if cond['kind'] == 'target':
                    if masks_ext[_role_union_key(role)].any():
                        try:
                            new_sqs, _, ext_diag = _compute_view_squares_list(masks_ext, self.semantics, cond)
                            if new_sqs:
                                ext_sqs = new_sqs
                                self.last_ext_sqs = new_sqs
                            else:
                                ext_sqs = self.last_ext_sqs if cond['occluded_fallback'] == 'last_valid' else []
                                ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'subrole_not_visible'}
                        except ValueError:
                            ext_sqs = self.last_ext_sqs if cond['occluded_fallback'] == 'last_valid' else []
                            ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'cannot_fit'}
                    else:
                        ext_sqs = self.last_ext_sqs if cond['occluded_fallback'] == 'last_valid' else []
                        ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'target_not_visible'}
                else:
                    # dynamic background tracking
                    if cond['bg_area_mode'] == 'initial_target_size':
                        ext_sqs = self.init_ext_sqs
                        ext_diag = self._union_coverage(ext_sqs, masks_ext, role)
                    else:
                        try:
                            new_sqs, _, ext_diag = _compute_view_squares_list(masks_ext, self.semantics, cond)
                            if new_sqs:
                                ext_sqs = new_sqs
                                self.last_ext_sqs = new_sqs
                            else:
                                ext_sqs = self.last_ext_sqs if cond['occluded_fallback'] == 'last_valid' else []
                        except ValueError:
                            ext_sqs = self.last_ext_sqs if cond['occluded_fallback'] == 'last_valid' else []
                            ext_diag = {'fallback': cond['occluded_fallback'], 'reason': 'bg_overlap_fallback'}

        wr_sqs = self.last_wrist_sqs
        wr_diag = None
        if need_wr_live:
            seg_wr = policy_segmentation(render_segmentation(self.env, camera='robot0_eye_in_hand'))
            masks_wr = extract_semantic_masks(seg_wr, self.semantics)
            wr_sqs, wr_diag = _compute_wrist_squares_list(masks_wr, self.semantics, cond)
            self.last_wrist_sqs = wr_sqs

        return self._make_intervention(step_idx, ext_sqs, wr_sqs, ext_diag, wr_diag)

    def _step_telemetry(self, step_idx, ext_sqs, wr_sqs, ext_diag, wr_diag):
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
            'external_bbox': None if not ext_sqs else list(ext_sqs[0].bbox),
            'external_bboxes': [list(sq.bbox) for sq in ext_sqs],
            'wrist_bbox': None if not wr_sqs else list(wr_sqs[0].bbox),
            'wrist_bboxes': [list(sq.bbox) for sq in wr_sqs],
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
        'fingerpad_grasp_success': None,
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
        'mask_appearance': cond['mask_appearance'],
        'side_scale': cond['side_scale'],
        'wrist_side_scale': cond['wrist_side_scale'],
        'max_wrist_side': cond['max_wrist_side'],
        'wrist_bg_prefer': cond['wrist_bg_prefer'],
        'offcenter_frac': cond['offcenter_frac'],
        'wrist_tracking': cond['wrist_tracking'],
        'background_policy': cond['background_policy'],
        'wrong_object_grasp_success': None,
        'wrong_object_grasped_name': None,
        'background_anchor_id': cond.get('background_anchor_id'),
        'background_anchor': cond.get('background_anchor'),
        'background_anchor_ids': cond.get('background_anchor_ids', []),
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
            fingerpad_grasp_success=grasp_summary['fingerpad_grasp_success'],
            wrong_object_grasp_success=grasp_summary['wrong_object_grasp_success'],
            wrong_object_grasped_name=grasp_summary['wrong_object_grasped_name'],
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
