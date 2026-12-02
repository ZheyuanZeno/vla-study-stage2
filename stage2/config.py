"""Stage 2 configuration schema, within-layout order builder, and code fingerprint."""
import hashlib
import json
from pathlib import Path
import random

import yaml

STUDY_PHASES = {'smoke', 'pilot', 'formal'}
CONDITION_KINDS = {'baseline', 'target', 'background'}
TARGET_ROLES = {'manipulated_object', 'placement_destination', 'both', 'both_separate'}
CAMERA_MODES = {'external_only', 'wrist_ablate_pad', 'wrist_ablate_gray', 'dual_camera_mask'}
TEMPORAL_MODES = {'static_initial', 'dynamic_tracking'}
MASK_PLACEMENTS = {'min_overlap_square', 'centroid_square'}
MASK_APPEARANCES = {'gray', 'table_fill', 'blur'}
BACKGROUND_POLICIES = {'strict_tabletop', 'non_task_objects', 'strict_tabletop_preferred'}
RANDOMIZATION_SCOPES = {'within_layout', 'global'}
WRIST_BG_MODES = {'matched_non_task', 'matched_tabletop', 'none'}
WRIST_BG_PREFERS = {'periphery', 'center'}
BG_AREA_MODES = {'initial_target_size', 'live_target_size'}
OCCLUDED_FALLBACKS = {'last_valid', 'none'}


def stage2_code_hash():
    paths = sorted(Path('stage2').rglob('*.py')) + [
        Path('requirements-lock.txt'),
        Path('configs/source_versions.json'),
    ]
    return hashlib.sha256(
        b''.join(
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p).encode() + b'\0' + p.read_bytes()
            for p in paths
        )
    ).hexdigest()


def _resolve_anchors(raw):
    anchors = {}
    if raw.get('anchors_file'):
        data = json.loads(Path(raw['anchors_file']).read_text())
        tasks_map = data.get('tasks', data)
        tid_key = str(raw['task_id'])
        if tid_key not in tasks_map:
            raise ValueError(f'Task {tid_key} missing from anchors_file {raw["anchors_file"]}')
        entry = tasks_map[tid_key]
        raw_anchors = entry['anchors'] if 'anchors' in entry else entry
        for k, coords in raw_anchors.items():
            anchors[k] = [int(coords[0]), int(coords[1])]
    if raw.get('background_anchors'):
        for k, coords in raw['background_anchors'].items():
            anchors[k] = [int(coords[0]), int(coords[1])]
    return anchors


def load_and_validate_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    phase = raw.get('study_phase')
    if phase not in STUDY_PHASES:
        raise ValueError(f'Invalid study_phase {phase!r}; expected one of {sorted(STUDY_PHASES)}')

    state_ids = raw.get('state_ids')
    if not state_ids or len(set(state_ids)) != len(state_ids):
        raise ValueError('state_ids must be a nonempty list of unique integers')

    defaults = {
        'camera_mode': raw.get('camera_mode', 'external_only'),
        'temporal_mode': raw.get('temporal_mode', 'static_initial'),
        'mask_placement': raw.get('mask_placement', 'min_overlap_square'),
        'mask_appearance': raw.get('mask_appearance', 'gray'),
        'background_policy': raw.get('background_policy', 'strict_tabletop'),
        'side_slack': int(raw.get('side_slack', 0)),
        'side_scale': float(raw.get('side_scale', 1.0)),
        'offcenter_frac': list(raw.get('offcenter_frac', [0.0, 0.0])),
        'track_every_n_steps': int(raw.get('track_every_n_steps', 1)),
        'audit_live_coverage': bool(raw.get('audit_live_coverage', False)),
        'occluded_fallback': raw.get('occluded_fallback', 'last_valid'),
        'wrist_bg_mode': raw.get('wrist_bg_mode', 'matched_non_task'),
        'wrist_bg_prefer': raw.get('wrist_bg_prefer', 'periphery'),
        'wrist_side_scale': float(raw.get('wrist_side_scale', 1.0)),
        'max_wrist_side': raw.get('max_wrist_side', None),
        'bg_area_mode': raw.get('bg_area_mode', 'initial_target_size'),
        'allow_bg_shift_if_needed': bool(raw.get('allow_bg_shift_if_needed', False)),
    }

    anchors = _resolve_anchors(raw)
    raw_conditions = raw.get('conditions')
    if not raw_conditions:
        raise ValueError('conditions must be nonempty')

    seen_names = set()
    normalized_conditions = []
    for item in raw_conditions:
        if isinstance(item, str):
            raise ValueError('Stage 2 conditions must be structured mappings with name and kind')
        cond = {**defaults, **item}
        name = cond.get('name')
        if not name or not isinstance(name, str) or name in seen_names:
            raise ValueError(f'Invalid or duplicate condition name: {name!r}')
        seen_names.add(name)

        kind = cond.get('kind')
        if kind not in CONDITION_KINDS:
            raise ValueError(f'Condition {name}: invalid kind {kind!r}')
        if cond['camera_mode'] not in CAMERA_MODES:
            raise ValueError(f'Condition {name}: invalid camera_mode {cond["camera_mode"]!r}')
        if cond['temporal_mode'] not in TEMPORAL_MODES:
            raise ValueError(f'Condition {name}: invalid temporal_mode {cond["temporal_mode"]!r}')
        if cond['mask_placement'] not in MASK_PLACEMENTS:
            raise ValueError(f'Condition {name}: invalid mask_placement {cond["mask_placement"]!r}')
        if cond['mask_appearance'] not in MASK_APPEARANCES:
            raise ValueError(f'Condition {name}: invalid mask_appearance {cond["mask_appearance"]!r}')
        if float(cond['side_scale']) < 1.0:
            raise ValueError(f'Condition {name}: side_scale must be >= 1.0')
        cond['side_scale'] = float(cond['side_scale'])
        if float(cond['wrist_side_scale']) < 1.0:
            raise ValueError(f'Condition {name}: wrist_side_scale must be >= 1.0')
        cond['wrist_side_scale'] = float(cond['wrist_side_scale'])
        if cond['max_wrist_side'] is None:
            cond['max_wrist_side'] = 180 if cond['camera_mode'] == 'dual_camera_mask' else 512
        else:
            cond['max_wrist_side'] = int(cond['max_wrist_side'])
        if not 1 <= cond['max_wrist_side'] <= 512:
            raise ValueError(f'Condition {name}: max_wrist_side must be in [1, 512]')
        off = [float(v) for v in cond['offcenter_frac']]
        if len(off) != 2 or any(abs(v) > 0.45 for v in off):
            raise ValueError(f'Condition {name}: offcenter_frac must be 2 floats in [-0.45, 0.45]')
        cond['offcenter_frac'] = off
        if 'wrist_tracking' in cond:
            cond['wrist_tracking'] = bool(cond['wrist_tracking'])
        else:
            cond['wrist_tracking'] = bool(cond['camera_mode'] == 'dual_camera_mask')
        cond['allow_bg_shift_if_needed'] = bool(cond['allow_bg_shift_if_needed'])
        if cond['background_policy'] not in BACKGROUND_POLICIES:
            raise ValueError(f'Condition {name}: invalid background_policy {cond["background_policy"]!r}')
        if cond['wrist_bg_mode'] not in WRIST_BG_MODES:
            raise ValueError(f'Condition {name}: invalid wrist_bg_mode {cond["wrist_bg_mode"]!r}')
        if cond['wrist_bg_prefer'] not in WRIST_BG_PREFERS:
            raise ValueError(f'Condition {name}: invalid wrist_bg_prefer {cond["wrist_bg_prefer"]!r}')
        if cond['bg_area_mode'] not in BG_AREA_MODES:
            raise ValueError(f'Condition {name}: invalid bg_area_mode {cond["bg_area_mode"]!r}')
        if cond['occluded_fallback'] not in OCCLUDED_FALLBACKS:
            raise ValueError(f'Condition {name}: invalid occluded_fallback {cond["occluded_fallback"]!r}')
        if int(cond['track_every_n_steps']) < 1:
            raise ValueError(f'Condition {name}: track_every_n_steps must be >= 1')
        if int(cond['side_slack']) < 0:
            raise ValueError(f'Condition {name}: side_slack must be >= 0')

        if kind == 'baseline':
            cond['target_role'] = None
            cond['coverage'] = None
            cond['background_anchor_id'] = None
            cond['background_anchor'] = None
            cond['background_anchor_ids'] = []
            cond['background_anchors'] = []
            cond['is_diagnostic'] = bool(cond.get('is_diagnostic', False))
        else:
            role = cond.get('target_role')
            if role not in TARGET_ROLES:
                raise ValueError(f'Condition {name}: invalid target_role {role!r}')
            cov = float(cond.get('coverage', 0.0))
            if not 0.0 < cov <= 1.0:
                raise ValueError(f'Condition {name}: coverage must be in (0, 1], got {cov}')
            cond['coverage'] = cov
            cond['is_diagnostic'] = bool(cond.get('is_diagnostic', abs(cov - 1.0) < 1e-9))
            if kind == 'background':
                if role == 'both_separate':
                    aids = cond.get('background_anchor_ids')
                    if not isinstance(aids, (list, tuple)) or len(aids) != 2:
                        raise ValueError(
                            f'Condition {name}: both_separate background requires 2 background_anchor_ids'
                        )
                    for aid in aids:
                        if aid not in anchors:
                            raise ValueError(f'Condition {name}: unknown background_anchor_id {aid!r}')
                    cond['background_anchor_ids'] = list(aids)
                    cond['background_anchors'] = [anchors[aid] for aid in aids]
                    cond['background_anchor_id'] = aids[0]
                    cond['background_anchor'] = anchors[aids[0]]
                else:
                    aid = cond.get('background_anchor_id')
                    if not aid or aid not in anchors:
                        raise ValueError(f'Condition {name}: unknown background_anchor_id {aid!r}')
                    cond['background_anchor'] = anchors[aid]
                    cond['background_anchor_ids'] = [aid]
                    cond['background_anchors'] = [anchors[aid]]
            else:
                cond['background_anchor_id'] = None
                cond['background_anchor'] = None
                cond['background_anchor_ids'] = []
                cond['background_anchors'] = []

        normalized_conditions.append(cond)

    rollout_count = len(state_ids) * len(normalized_conditions)
    max_rollouts = int(raw.get('max_rollouts', 28))
    if rollout_count > max_rollouts:
        raise ValueError(f'Rollout count {rollout_count} exceeds max_rollouts {max_rollouts}')

    scope = raw.get('randomization_scope', 'within_layout')
    if scope not in RANDOMIZATION_SCOPES:
        raise ValueError(f'Invalid randomization_scope {scope!r}')

    normalized = dict(raw)
    normalized['background_anchors'] = anchors
    normalized['conditions'] = normalized_conditions
    normalized['randomization_scope'] = scope
    normalized['shuffle_layouts'] = bool(raw.get('shuffle_layouts', False))
    normalized['record_video'] = bool(raw.get('record_video', True))
    normalized['record_wrist_video'] = bool(raw.get('record_wrist_video', True))
    normalized['save_every_n_steps'] = int(raw.get('save_every_n_steps', 0))
    normalized['lift_threshold_m'] = float(raw.get('lift_threshold_m', 0.03))
    normalized['min_consecutive_grasp_steps'] = int(raw.get('min_consecutive_grasp_steps', 3))

    if phase == 'formal':
        approval_file = raw.get('approval_file')
        if not approval_file or not Path(approval_file).is_file():
            raise PermissionError('Formal Stage 2 runs require an explicit approval_file')
        approval = json.loads(Path(approval_file).read_text())
        if approval.get('approved') is not True or not approval.get('user_message'):
            raise PermissionError('Formal Stage 2 approval_file is not explicitly approved')
        if approval.get('approved_rollouts') != rollout_count:
            raise PermissionError(
                f'Approval covers {approval.get("approved_rollouts")} rollouts, config has {rollout_count}'
            )

    return normalized


def build_execution_order(state_ids, condition_names, order_seed, scope='within_layout', shuffle_layouts=False):
    if scope == 'global':
        order = [(int(s), str(c)) for s in state_ids for c in condition_names]
        random.Random(int(order_seed)).shuffle(order)
        return order
    if scope == 'within_layout':
        rng = random.Random(int(order_seed))
        ordered_states = [int(s) for s in state_ids]
        if shuffle_layouts:
            rng.shuffle(ordered_states)
        order = []
        for s in ordered_states:
            conds = [str(c) for c in condition_names]
            rng.shuffle(conds)
            for c in conds:
                order.append((s, c))
        return order
    raise ValueError(f'Unknown randomization_scope: {scope}')
