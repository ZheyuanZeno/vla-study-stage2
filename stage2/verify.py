"""Offline Stage 2 verification: state pairing, dual-camera actual inputs, area matching, and grasp telemetry."""
import argparse
import json
from pathlib import Path
import numpy as np

from stage2.io.state_pool import load_state_pool
from stage2.io.storage import atomic_json

VALID_STATUSES = {'success', 'valid_task_failure', 'task_timeout'}
GRAY_FLOAT = np.float32(128.0 / 255.0)


def _verify_squares_array(original, masked, bboxes, appearance='gray', fill_rgb=None):
    if not bboxes:
        if not np.array_equal(original, masked):
            raise ValueError('Unmasked camera tensor was modified')
        return
    outside = np.ones((512, 512), dtype=bool)
    for x0, y0, x1, y1 in bboxes:
        outside[y0:y1, x0:x1] = False
    if not np.array_equal(original[outside], masked[outside]):
        raise ValueError('Pixels outside mask bboxes were modified')
    for x0, y0, x1, y1 in bboxes:
        patch = masked[y0:y1, x0:x1]
        if appearance == 'gray':
            if not np.all(patch == GRAY_FLOAT):
                raise ValueError('Masked region pixels do not equal float32(128/255)')
        elif appearance == 'table_fill':
            rgb = fill_rgb if fill_rgb is not None else [GRAY_FLOAT, GRAY_FLOAT, GRAY_FLOAT]
            expected = np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3)
            if not np.allclose(patch, expected, atol=1e-5):
                raise ValueError('Masked region pixels do not match recorded table_fill RGB')
        elif appearance == 'blur':
            if not np.isfinite(patch).all() or patch.min() < -1e-5 or patch.max() > 1.0 + 1e-5:
                raise ValueError('Blurred patch out of [0, 1] range')
            orig_patch = original[y0:y1, x0:x1]
            if float(orig_patch.std()) > 0.01 and np.array_equal(orig_patch, patch):
                raise ValueError('Blurred patch is identical to original despite non-constant input')
        else:
            raise ValueError(f'Unknown mask appearance {appearance}')


def _verify_square_array(original, masked, bbox, appearance='gray', fill_rgb=None):
    _verify_squares_array(original, masked, [] if bbox is None else [bbox], appearance=appearance, fill_rgb=fill_rgb)


def verify(root, require_complete=True):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    expected_conds = {c['name'] for c in manifest['config']['conditions']}
    rows = [json.loads(line) for line in (root / 'results.jsonl').read_text().splitlines() if line.strip()]
    completed = [r for r in rows if r['status'] in VALID_STATUSES]
    if not completed:
        raise ValueError('No completed valid Stage 2 rollouts')

    keys = [(r['suite'], r['task_id'], r['state_id'], r['condition']) for r in completed]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate valid results found')

    groups = {k[:3] for k in keys}
    pools = {}
    blocks = []

    for group in sorted(groups):
        group_rows = [r for r in completed if (r['suite'], r['task_id'], r['state_id']) == group]
        by_cond = {r['condition']: r for r in group_rows}
        if require_complete and set(by_cond) != expected_conds:
            raise ValueError(f'Incomplete block {group}: missing {sorted(expected_conds - set(by_cond))}')

        if len({r.get('initial_state_bundle_id', r['state_sha256']) for r in group_rows}) != 1:
            raise ValueError(f'State bundle mismatch across conditions in {group}')
        if len({r['environment_reset_seed'] for r in group_rows}) != 1:
            raise ValueError(f'Environment reset seed mismatch in {group}')
        if len({r.get('policy_cuda_rng_sha256') for r in group_rows}) != 1:
            raise ValueError(f'Policy CUDA RNG state differs across conditions in {group}')

        init_states = [np.load(Path(r['attempt_dir']) / 'initial_state.npy') for r in group_rows]
        if not all(np.array_equal(s, init_states[0]) for s in init_states):
            raise ValueError(f'initial_state.npy differs across conditions in {group}')

        settled = [np.load(Path(r['attempt_dir']) / 'settled_state.npy') for r in group_rows]
        settled_delta = max(float(np.abs(s - settled[0]).max()) for s in settled)
        if settled_delta > 1e-8:
            raise ValueError(f'Settled states differ in {group}: {settled_delta}')

        layouts = [np.load(Path(r['attempt_dir']) / 'static_layout.npy') for r in group_rows]
        static_delta = max(float(np.abs(a - layouts[0]).max()) for a in layouts)
        if static_delta > 1e-12:
            raise ValueError(f'Static layouts differ in {group}: {static_delta}')

        for row in group_rows:
            p = Path(row['attempt_dir'])
            if row.get('initial_state_origin') == 'generated_seeded_reset':
                pool_path = row['initial_state_pool_file']
                if pool_path not in pools:
                    pools[pool_path] = load_state_pool(pool_path, row['initial_state_pool_manifest_file'])
                pool = pools[pool_path]
                sid = row['state_id']
                assert row['initial_state_pool_sha256'] == pool.sha256
                assert row['environment_reset_seed'] == int(pool.reset_seeds[sid])
                assert np.array_equal(np.load(p / 'initial_state.npy'), pool.states[sid])
                assert np.max(np.abs(np.load(p / 'settled_state.npy') - pool.settled_states[sid])) <= pool.manifest['state_replay_atol']

            assert row['env_steps'] > 0 and row['inference_calls'] == row['env_steps']

            # Dual-camera first-frame evidence checks
            ext_orig = np.load(p / 'external_original_rgb_float.npy')
            ext_mask = np.load(p / 'external_masked_rgb_float.npy')
            wr_orig = np.load(p / 'wrist_original_rgb_float.npy')
            wr_mask = np.load(p / 'wrist_masked_rgb_float.npy')
            ffi = json.loads((p / 'first_frame_intervention.json').read_text())
            appearance = ffi.get('appearance', row.get('mask_appearance', 'gray'))

            ext_bboxes = [sq['bbox'] for sq in ffi.get('external_squares', [])]
            if not ext_bboxes and ffi['external_square'] is not None:
                ext_bboxes = [ffi['external_square']['bbox']]
            _verify_squares_array(
                ext_orig,
                ext_mask,
                ext_bboxes,
                appearance=appearance,
                fill_rgb=ffi.get('ext_fill_rgb'),
            )

            wmode = ffi['wrist_mode']
            assert wmode == row['wrist_mode']
            if wmode == 'keep':
                assert ffi['img_masks'] == [True, True]
                if not np.array_equal(wr_orig, wr_mask):
                    raise ValueError(f'Wrist keep mode altered wrist pixels in {p}')
            elif wmode == 'ablate_gray':
                assert ffi['img_masks'] == [True, True]
                if not np.all(wr_mask == GRAY_FLOAT):
                    raise ValueError(f'Wrist ablate_gray pixels do not equal float32(128/255) in {p}')
            elif wmode == 'ablate_pad':
                assert ffi['img_masks'] == [True, False]
                assert ffi['wrist_normalized_fill'] == -1.0
                if not np.all(wr_mask == 0.0):
                    raise ValueError(f'Wrist ablate_pad visual mask is not zeroed in {p}')
            elif wmode == 'mask':
                assert ffi['img_masks'] == [True, True]
                wr_bboxes = [sq['bbox'] for sq in ffi.get('wrist_squares', [])]
                if not wr_bboxes and ffi['wrist_square'] is not None:
                    wr_bboxes = [ffi['wrist_square']['bbox']]
                _verify_squares_array(
                    wr_orig,
                    wr_mask,
                    wr_bboxes,
                    appearance=appearance,
                    fill_rgb=ffi.get('wrist_fill_rgb'),
                )
            else:
                raise ValueError(f'Unknown wrist_mode {wmode}')

            # Grasp telemetry consistency check against steps.jsonl
            step_rows = [json.loads(line) for line in (p / 'steps.jsonl').read_text().splitlines() if line.strip()]
            if len(step_rows) != row['env_steps']:
                raise ValueError(f'steps.jsonl count {len(step_rows)} != env_steps {row["env_steps"]} in {p}')
            min_streak = int(row['grasp_summary']['min_consecutive_steps'])
            streak = 0
            recomputed_grasp = False
            for srow in step_rows:
                assert 'gripper_contact_target' in srow and 'target_lift_dz' in srow
                if srow['is_lifted_grasp_step']:
                    streak += 1
                    if streak >= min_streak:
                        recomputed_grasp = True
                else:
                    streak = 0
            if recomputed_grasp != row['grasp_success']:
                raise ValueError(f'grasp_success mismatch vs steps.jsonl in {p}')

        # Area matching check between background conditions and matched target conditions (if both present)
        targets_by_key = {
            (
                r['target_role'],
                r['requested_coverage'],
                r.get('side_scale', 1.0),
                r['mask_placement'],
                r['camera_mode'],
                r.get('mask_appearance', 'gray'),
            ): r
            for r in group_rows if r['condition_kind'] == 'target'
        }
        for r in group_rows:
            if r['condition_kind'] != 'background':
                continue
            mg = r['mask_geometry']
            bg_sqs = mg.get('external_squares') or [mg['external_square']]
            ref_sqs = mg.get('external_target_squares') or [mg['external']['target_reference']]
            assert [s['side'] for s in bg_sqs] == [s['side'] for s in ref_sqs]
            assert [s['pixel_area'] for s in bg_sqs] == [s['pixel_area'] for s in ref_sqs]
            match_key = (
                r['target_role'],
                r['requested_coverage'],
                r.get('side_scale', 1.0),
                r['mask_placement'],
                r['camera_mode'],
                r.get('mask_appearance', 'gray'),
            )
            if match_key in targets_by_key:
                t_mg = targets_by_key[match_key]['mask_geometry']
                t_sqs = t_mg.get('external_squares') or [t_mg['external_square']]
                assert [s['side'] for s in bg_sqs] == [s['side'] for s in t_sqs]
                assert [s['pixel_area'] for s in bg_sqs] == [s['pixel_area'] for s in t_sqs]

        blocks.append({
            'suite': group[0],
            'task_id': group[1],
            'state_id': group[2],
            'conditions': sorted(by_cond),
            'complete': set(by_cond) == expected_conds,
            'settled_state_max_abs_delta': settled_delta,
            'static_layout_max_abs_delta': static_delta,
            'dual_camera_inputs_verified': True,
            'grasp_telemetry_verified': True,
        })

    report = {
        'valid_rollouts': len(completed),
        'infrastructure_attempts': len(rows) - len(completed),
        'blocks': blocks,
    }
    atomic_json(root / 'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(Path(args.root), require_complete=not args.allow_partial), indent=2))


if __name__ == '__main__':
    main()
