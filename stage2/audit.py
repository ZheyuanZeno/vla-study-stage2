"""Fast 404-state Stage 2 geometry, overlap, and multi-anchor auditor."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import yaml
from lerobot.envs.libero import LiberoEnv, _get_suite

from stage2.io.state_pool import load_state_pool, validate_pool_for_env
from stage2.io.storage import atomic_json
from stage2.masking.geometry import (
    compute_target_square,
    mask_diagnostics,
    mask_rgb,
    matched_background_square,
)
from stage2.masking.segmentation import (
    extract_semantic_masks,
    policy_segmentation,
    render_segmentation,
    resolve_task_objects,
)

LEVELS = (0.25, 0.50, 0.75, 1.00)


def _valid_attempt_dir(episode_dir):
    for p in sorted(episode_dir.glob('attempt*/result.json')):
        row = json.loads(p.read_text())
        if row.get('status') in ('success', 'task_timeout', 'valid_task_failure'):
            return p.parent
    raise FileNotFoundError(f'No valid attempt found in {episode_dir}')


def _parse_states(spec):
    if spec == 'all':
        return list(range(101))
    states = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            states.extend(range(int(lo), int(hi) + 1))
        else:
            states.append(int(part))
    return sorted(set(states))


def _max_inscribed_square_sides(table_mask):
    """Exact dynamic programming for largest square side centered near (x, y) inside table_mask."""
    h, w = table_mask.shape
    # dp[y, x] = side length of largest square with bottom-right corner at (y, x)
    dp = np.zeros((h, w), dtype=np.int32)
    m = table_mask.astype(np.int32)
    dp[0, :] = m[0, :]
    dp[:, 0] = m[:, 0]
    for y in range(1, h):
        row_m = m[y]
        prev_dp = dp[y - 1]
        cur_dp = dp[y]
        for x in range(1, w):
            if row_m[x]:
                a = prev_dp[x]
                b = cur_dp[x - 1]
                c = prev_dp[x - 1]
                mn = a if a < b else b
                if c < mn:
                    mn = c
                cur_dp[x] = mn + 1

    # Convert bottom-right side s -> center (x0 + s//2, y0 + s//2) with max side s
    candidates = []
    # Sample centers on a 10px grid or inspect all dp peaks
    ys, xs = np.nonzero(dp >= 50)
    for br_y, br_x in zip(ys.tolist(), xs.tolist()):
        s = int(dp[br_y, br_x])
        cx = br_x - s // 2
        cy = br_y - s // 2
        if cx % 10 == 0 and cy % 10 == 0:
            candidates.append((s, cx, cy))
    candidates.sort(reverse=True)
    return candidates


def _discover_anchors(table_all, stage1_anchor, min_sep=90, count=3):
    candidates = _max_inscribed_square_sides(table_all)
    chosen = {}
    pts = []

    # Check Stage 1 anchor first as bg_0 if it has a generous safe region (>= 60px)
    sx, sy = int(stage1_anchor[0]), int(stage1_anchor[1])
    s_stage1 = 0
    for side in range(2, 160, 2):
        try:
            matched_background_square(side, (sx, sy), ~table_all)
            s_stage1 = side
        except ValueError:
            break
    if s_stage1 >= 60:
        chosen['bg_0'] = [sx, sy]
        pts.append((sx, sy, s_stage1))

    for side, cx, cy in candidates:
        if len(chosen) >= count:
            break
        if all((cx - ax) ** 2 + (cy - ay) ** 2 >= min_sep ** 2 for ax, ay, _ in pts):
            key = f'bg_{len(chosen)}'
            chosen[key] = [int(cx), int(cy)]
            pts.append((int(cx), int(cy), int(side)))
    return chosen, pts


def _render_preview(path, rgb, masks_dict, role, level, min_sq, cent_sq, bg_squares, tid, sid):
    panel = Image.new('RGB', (660, 580), 'white')
    draw = ImageDraw.Draw(panel)
    draw.text((10, 8), f'Spatial {tid} state {sid:03d} | {role} {int(level*100)}% | left: Stage1 centroid | right: Stage2 min_overlap + anchors', fill='black')

    left = mask_rgb(rgb, cent_sq) if cent_sq is not None else rgb.copy()
    right = mask_rgb(rgb, min_sq) if min_sq is not None else rgb.copy()
    for _, bsq in bg_squares:
        right = mask_rgb(right, bsq)

    panel.paste(Image.fromarray(left).resize((310, 310), Image.Resampling.LANCZOS), (12, 34))
    panel.paste(Image.fromarray(right).resize((310, 310), Image.Resampling.LANCZOS), (336, 34))

    y = 356
    for label, sq in [('centroid_square', cent_sq), ('min_overlap_square', min_sq)]:
        if sq is None:
            draw.text((12, y), f'{label}: unavailable', fill='black')
        else:
            d = mask_diagnostics(sq, masks_dict, role)
            draw.text((12, y), f'{label}: side={sq.side} bbox={sq.bbox} cov={d["target_coverage"]:.3f} other_named_px={d["other_named_object_pixels"]} robot_px={d["robot_pixels"]}', fill='black')
        y += 22
    for aid, bsq in bg_squares:
        d = mask_diagnostics(bsq, masks_dict, role)
        draw.text((12, y), f'{aid}: side={bsq.side} bbox={bsq.bbox} non_table_px={d["non_tabletop_pixels"]} other_named_px={d["other_named_object_pixels"]}', fill='black')
        y += 22
    panel.save(path)


def _bind_pool_for_audit(env, tid):
    pool = load_state_pool(
        f'artifacts/generated_states_v1/libero_spatial_{tid}/states.npz',
        f'artifacts/generated_states_v1/libero_spatial_{tid}/pool.json',
    )
    validate_pool_for_env(pool, env)
    env._init_states = pool.states
    env.init_states = True
    return pool


def audit_task(tid, state_ids, source, output_dir):
    anchors_ref = json.loads(Path('configs/stage2/anchors_spatial_0_3.json').read_text())
    stage1_anchor = anchors_ref['tasks'][str(tid)]['stage1_anchor']
    suite = _get_suite('libero_spatial')
    env = LiberoEnv(suite, tid, 'libero_spatial', obs_type='pixels_agent_pos', init_states=True, episode_length=280)
    try:
        pool = _bind_pool_for_audit(env, tid)
        semantics = resolve_task_objects(env, suite.get_task(tid))

        if source == 'saved':
            pilot_attempt = _valid_attempt_dir(Path(f'artifacts/pilot_fresh_v1/libero_spatial_{tid}/episodes/state100_Baseline'))
            env.init_state_id = 100
            obs100, _ = env.reset(seed=int(pool.reset_seeds[100]))
            live_seg100 = policy_segmentation(render_segmentation(env, camera='agentview'))
            saved_seg100 = np.load(pilot_attempt / 'segmentation.npy')
            if not np.array_equal(live_seg100, saved_seg100):
                raise ValueError(f'Live state 100 segmentation differs from saved Stage 1 pilot on Spatial {tid}')

        segs = {}
        for sid in state_ids:
            if source == 'saved':
                if sid == 100:
                    segs[sid] = saved_seg100
                else:
                    att = _valid_attempt_dir(Path(f'artifacts/formal_fresh100_v1/libero_spatial_{tid}/episodes/state{sid:03d}_Baseline'))
                    segs[sid] = np.load(att / 'segmentation.npy')
            else:
                env.init_state_id = sid
                env.reset(seed=int(pool.reset_seeds[sid]))
                segs[sid] = policy_segmentation(render_segmentation(env, camera='agentview'))

        masks_by_state = {sid: extract_semantic_masks(segs[sid], semantics) for sid in state_ids}

        table_all = np.ones((512, 512), dtype=bool)
        non_task_all = np.ones((512, 512), dtype=bool)
        for sid in state_ids:
            m = masks_by_state[sid]
            table_all &= m['tabletop']
            non_task_all &= ~(m['task_involved'] | m['robot'])

        anchors, anchor_meta = _discover_anchors(table_all, stage1_anchor)

        comparison = {}
        anchor_audit = {}
        for role in ('manipulated_object', 'placement_destination'):
            comparison[role] = {}
            anchor_audit[role] = {}
            for lvl in LEVELS:
                key = f'{int(round(lvl * 100))}'
                cent_overlap_states = 0
                min_overlap_states = 0
                cent_other_px = []
                min_other_px = []
                cent_sides = []
                min_sides = []
                min_robot_px = []
                cent_robot_px = []
                visible_count = 0
                anchor_pass = {aid: 0 for aid in anchors}

                for sid in state_ids:
                    m = masks_by_state[sid]
                    target = m[role]
                    if not target.any():
                        continue
                    visible_count += 1
                    other_task = m['placement_destination'] if role == 'manipulated_object' else m['manipulated_object']
                    other_named = np.zeros_like(target)
                    self_mask = target
                    for obj_name, obj_mask in m['per_object'].items():
                        if not np.array_equal(obj_mask, self_mask):
                            other_named |= obj_mask

                    try:
                        csq = compute_target_square(target, lvl, placement='centroid_square')
                        cd = mask_diagnostics(csq, m, role)
                        cent_sides.append(csq.side)
                        cent_other_px.append(cd['other_named_object_pixels'])
                        cent_robot_px.append(cd['robot_pixels'])
                        if cd['other_named_object_pixels'] > 0:
                            cent_overlap_states += 1
                    except ValueError:
                        csq = None

                    try:
                        msq = compute_target_square(
                            target,
                            lvl,
                            placement='min_overlap_square',
                            priority_penalties=(other_task, other_named, m['robot']),
                            side_slack=0,
                        )
                        md = mask_diagnostics(msq, m, role)
                        min_sides.append(msq.side)
                        min_other_px.append(md['other_named_object_pixels'])
                        min_robot_px.append(md['robot_pixels'])
                        if md['other_named_object_pixels'] > 0:
                            min_overlap_states += 1

                        for aid, acoords in anchors.items():
                            try:
                                matched_background_square(
                                    msq.side,
                                    acoords,
                                    forbidden_mask=(m['task_involved'] | m['robot'] | other_named),
                                    allowed_mask=m['tabletop'],
                                )
                                anchor_pass[aid] += 1
                            except ValueError:
                                pass
                    except ValueError:
                        msq = None

                comparison[role][key] = {
                    'visible_states': visible_count,
                    'centroid_square': {
                        'fit_states': len(cent_sides),
                        'states_with_other_named_object_overlap': cent_overlap_states,
                        'mean_other_named_object_pixels': float(np.mean(cent_other_px)) if cent_other_px else None,
                        'median_side': float(np.median(cent_sides)) if cent_sides else None,
                    },
                    'min_overlap_square': {
                        'fit_states': len(min_sides),
                        'states_with_other_named_object_overlap': min_overlap_states,
                        'mean_other_named_object_pixels': float(np.mean(min_other_px)) if min_other_px else None,
                        'median_side': float(np.median(min_sides)) if min_sides else None,
                    },
                }
                anchor_audit[role][key] = {
                    aid: {'pass': cnt, 'total': visible_count} for aid, cnt in anchor_pass.items()
                }

        if source == 'saved':
            rgb100 = np.asarray(Image.open(pilot_attempt / 'original.png'))
        else:
            env.init_state_id = 100
            obs100, _ = env.reset(seed=int(pool.reset_seeds[100]))
            from stage2.runner import resize_with_pad
            import torch
            flipped = np.flip(obs100['pixels']['image'], axis=(0, 1)).copy()
            tensor = torch.from_numpy(flipped).permute(2, 0, 1)[None].float() / 255.0
            rgb100 = np.rint(resize_with_pad(tensor, 512, 512, pad_value=0)[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        m100 = masks_by_state[100]
        for role in ('manipulated_object', 'placement_destination'):
            other_task = m100['placement_destination'] if role == 'manipulated_object' else m100['manipulated_object']
            other_named = np.zeros_like(m100[role])
            for _, obj_mask in m100['per_object'].items():
                if not np.array_equal(obj_mask, m100[role]):
                    other_named |= obj_mask
            csq = compute_target_square(m100[role], 0.75, placement='centroid_square')
            msq = compute_target_square(
                m100[role], 0.75, placement='min_overlap_square',
                priority_penalties=(other_task, other_named, m100['robot']),
            )
            bg_sqs = []
            for aid, acoords in anchors.items():
                try:
                    bsq = matched_background_square(
                        msq.side, acoords,
                        forbidden_mask=(m100['task_involved'] | m100['robot'] | other_named),
                        allowed_mask=m100['tabletop'],
                    )
                    bg_sqs.append((aid, bsq))
                except ValueError:
                    pass
            _render_preview(
                output_dir / f'preview_spatial_{tid}_state100_{role}_75.png',
                rgb100, m100, role, 0.75, msq, csq, bg_sqs, tid, 100,
            )

        return {
            'task_id': tid,
            'instruction': semantics.instruction,
            'manipulated_object': semantics.manipulated_object,
            'placement_destination': semantics.placement_destination,
            'stage1_anchor': stage1_anchor,
            'discovered_anchors': anchors,
            'anchor_max_inscribed_sides': [{'id': f'bg_{i}', 'x': p[0], 'y': p[1], 'max_side': p[2]} for i, p in enumerate(anchor_meta)],
            'n_states': len(state_ids),
            'live_state100_segmentation_verified': True,
            'comparison': comparison,
            'anchor_audit': anchor_audit,
        }, table_all
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument('--states', default='all')
    parser.add_argument('--source', choices=['saved', 'live'], default='saved')
    parser.add_argument('--output', required=True)
    parser.add_argument('--write-anchors', default=None)
    args = parser.parse_args()

    state_ids = _parse_states(args.states)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    task_reports = {}
    table_intersection = np.ones((512, 512), dtype=bool)
    for tid in args.tasks:
        report, table_all = audit_task(tid, state_ids, args.source, output_dir)
        task_reports[str(tid)] = report
        table_intersection &= table_all
        atomic_json(output_dir / f'spatial_{tid}.json', report)
        print(
            f'Spatial {tid}: anchors={report["discovered_anchors"]} '
            f'bowl75_overlap(cent={report["comparison"]["manipulated_object"]["75"]["centroid_square"]["states_with_other_named_object_overlap"]}, '
            f'min={report["comparison"]["manipulated_object"]["75"]["min_overlap_square"]["states_with_other_named_object_overlap"]})',
            flush=True,
        )

    common_anchors, common_meta = _discover_anchors(table_intersection, [320, 460], min_sep=90, count=3)
    summary = {
        'tasks': args.tasks,
        'n_states_per_task': len(state_ids),
        'source': args.source,
        'common_cross_task_anchors': common_anchors,
        'common_cross_task_max_sides': [{'id': f'bg_{i}', 'x': p[0], 'y': p[1], 'max_side': p[2]} for i, p in enumerate(common_meta)],
        'per_task': task_reports,
    }
    atomic_json(output_dir / 'summary.json', summary)

    if args.write_anchors:
        anchors_doc = {
            'version': 'stage2-anchors-v1',
            'source_audit': str(output_dir / 'summary.json'),
            'common_cross_task_anchors': common_anchors,
            'tasks': {
                str(tid): {
                    'task_id': tid,
                    'stage1_anchor': rep['stage1_anchor'],
                    'anchors': rep['discovered_anchors'],
                    'anchor_max_inscribed_sides': rep['anchor_max_inscribed_sides'],
                }
                for tid, rep in [(int(k), v) for k, v in task_reports.items()]
            },
        }
        atomic_json(Path(args.write_anchors), anchors_doc)


if __name__ == '__main__':
    main()
