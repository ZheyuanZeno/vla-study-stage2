"""Export the verified 280-rollout Formal v2 study, figures, and representative 4x7 dual videos into docs/."""
import argparse
import json
from pathlib import Path
import shutil

from stage2.export_site import _compose_dual_videos, _copy_png_resized
from stage2.io.storage import atomic_json

COND_ORDER = ['Baseline', 'T_Low', 'T_Med', 'T_High', 'B_Low', 'B_Med', 'B_High']

COND_META_V2 = {
    'Baseline': ('基线无遮挡', '双相机均无遮挡，作为配对参照基准（Table-Fill 与双视角控制组共享同款初始物理布局）。'),
    'T_Low': ('双目标低档遮挡 (50%)', '外部与腕部双视角独立紧致遮挡黑碗与放置盘各 ≥50% 像素（both_separate + table_fill）。'),
    'T_Med': ('双目标中档遮挡 (75%)', '外部与腕部双视角独立遮挡黑碗与放置盘各 ≥75% 像素，明显挤压局部可见线索。'),
    'T_High': ('双目标高档诊断 (100%+1.15×)', '全覆盖再外扩 1.15×（含偏置 [0.10, -0.10]），同时限制腕部框上限 180px。'),
    'B_Low': ('匹配背景低档 (50%)', '在两个不重叠桌面锚点放置与 T_Low 完全等边长的 table_fill 补丁；腕部背景优先周边。'),
    'B_Med': ('匹配背景中档 (75%)', '在两个严格桌面锚点放置与 T_Med 等边长的背景补丁，0 干扰物重叠。'),
    'B_High': ('匹配背景高档 (100%+1.15×)', '与 T_High 严格等面积匹配；strict_tabletop_preferred 策略下实现 0 干扰物像素泄漏。'),
}


def _select_representative_state(rows):
    by_sid = {}
    for r in rows:
        by_sid.setdefault(int(r['state_id']), {})[r['condition']] = r

    best_sid = None
    best_score = None
    for sid, cmap in sorted(by_sid.items()):
        if set(cmap) != set(COND_ORDER):
            continue
        base_ok = int(bool(cmap['Baseline']['success']))
        b_hi_ok = int(bool(cmap['B_High']['success']))
        t_hi_fail = int(not bool(cmap['T_High']['success']))
        b_sum = sum(int(bool(cmap[c]['success'])) for c in ('B_Low', 'B_Med', 'B_High'))
        t_sum = sum(int(bool(cmap[c]['success'])) for c in ('T_Low', 'T_Med', 'T_High'))
        score = (base_ok and b_hi_ok and t_hi_fail, base_ok, b_sum - t_sum, b_hi_ok, -sid)
        if best_score is None or score > best_score:
            best_score = score
            best_sid = sid
    return best_sid, by_sid[best_sid]


def export_formal_site(
    formal_root='artifacts/formal_v2',
    docs_dir='docs',
):
    formal_root = Path(formal_root)
    docs_dir = Path(docs_dir)
    fig_dir = docs_dir / 'media' / 'figures'
    v2_media = docs_dir / 'media' / 'formal_v2'
    data_dir = docs_dir / 'data'
    for d in (fig_dir, v2_media, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    analysis_dir = formal_root / 'analysis'
    stats = json.loads((analysis_dir / 'statistics.json').read_text())
    for fname in ('dose_response_interaction.png', 'task_vs_grasp_success.png', 'paired_gaps_task_and_grasp.png'):
        src = analysis_dir / fname
        if src.exists():
            shutil.copy2(src, fig_dir / fname)

    tasks_payload = []
    verif_summary = []
    leakage_audit = []

    for tid in range(4):
        task_root = formal_root / f'libero_spatial_{tid}'
        rows = [json.loads(l) for l in (task_root / 'results.jsonl').read_text().splitlines() if l.strip()]
        verif = json.loads((task_root / 'verification.json').read_text())
        verif_summary.append({
            'task_id': tid,
            'valid_rollouts': verif['valid_rollouts'],
            'infrastructure_attempts': verif['infrastructure_attempts'],
            'n_blocks': len(verif['blocks']),
        })

        for c in ('B_Low', 'B_Med', 'B_High'):
            cr = [r for r in rows if r['condition'] == c]
            leaks = [((r['mask_geometry'].get('external') or {}).get('background') or {}).get('soft_leakage_pixels', 0) for r in cr]
            others = [((r['mask_geometry'].get('external') or {}).get('background') or {}).get('other_named_object_pixels', 0) for r in cr]
            wclean = [((r['mask_geometry'].get('wrist') or {}).get('wrist_background') or {}).get('wrist_strict_clean') for r in cr]
            leakage_audit.append({
                'task_id': tid,
                'condition': c,
                'n_rollouts': len(cr),
                'other_object_nonzero': sum(x > 0 for x in others),
                'table_edge_leak_nonzero': sum(x > 0 for x in leaks),
                'max_table_edge_leak_px': int(max(leaks)),
                'wrist_strict_clean': sum(bool(x) for x in wclean),
            })

        rep_sid, rep_map = _select_representative_state(rows)
        task_media_dir = v2_media / f'task_{tid}'
        task_media_dir.mkdir(parents=True, exist_ok=True)

        episodes = []
        for cname in COND_ORDER:
            row = rep_map[cname]
            attempt = Path(row['attempt_dir'])
            steps = [json.loads(l) for l in (attempt / 'steps.jsonl').read_text().splitlines() if l.strip()]
            ffi = json.loads((attempt / 'first_frame_intervention.json').read_text())

            raw_rel = f'media/formal_v2/task_{tid}/{cname}_raw_dual.mp4'
            masked_rel = f'media/formal_v2/task_{tid}/{cname}_masked_dual.mp4'
            _compose_dual_videos(
                attempt,
                steps,
                row['wrist_mode'],
                docs_dir / raw_rel,
                docs_dir / masked_rel,
                appearance=ffi.get('appearance', row.get('mask_appearance', 'table_fill')),
                ext_fill=ffi.get('ext_fill_rgb'),
                wrist_fill=ffi.get('wrist_fill_rgb'),
            )

            ext_png_rel = f'media/formal_v2/task_{tid}/{cname}_ext_masked.png'
            wr_png_rel = f'media/formal_v2/task_{tid}/{cname}_wrist_masked.png'
            _copy_png_resized(attempt / 'external_masked.png', docs_dir / ext_png_rel)
            _copy_png_resized(attempt / 'wrist_masked.png', docs_dir / wr_png_rel)
            overlay_rel = None
            if (attempt / 'target_overlay_external.png').exists():
                overlay_rel = f'media/formal_v2/task_{tid}/{cname}_ext_overlay.png'
                _copy_png_resized(attempt / 'target_overlay_external.png', docs_dir / overlay_rel)

            mg = row.get('mask_geometry') or {}
            ext_meta = mg.get('external') or {}
            bg_meta = ext_meta.get('background') or {}
            tgt_meta = ext_meta.get('target') or {}
            diag_block = bg_meta if bg_meta else tgt_meta
            wr_bg = (mg.get('wrist') or {}).get('wrist_background') or {}

            step_ext_bboxes = []
            step_wr_bboxes = []
            step_lift_cm = []
            step_contact = []
            step_cov = []
            for s in steps:
                telem = s.get('mask_telemetry') or {}
                ext_bbs = telem.get('external_bboxes') or ([telem['external_bbox']] if telem.get('external_bbox') else [])
                wr_bbs = telem.get('wrist_bboxes') or ([telem['wrist_bbox']] if telem.get('wrist_bbox') else [])
                step_ext_bboxes.append(ext_bbs)
                step_wr_bboxes.append(wr_bbs)
                step_lift_cm.append(round(float(s['target_lift_dz']) * 100.0, 2))
                step_contact.append(bool(s['gripper_contact_target']))
                cov = telem.get('live_target_coverage')
                step_cov.append(None if cov is None else round(float(cov), 3))

            title_zh, desc_zh = COND_META_V2[cname]
            episodes.append({
                'condition': cname,
                'title_zh': title_zh,
                'description_zh': desc_zh,
                'kind': row['condition_kind'],
                'wrist_mode': row['wrist_mode'],
                'success': bool(row['success']),
                'grasp_success': bool(row['grasp_success']),
                'fingerpad_grasp_success': bool(row.get('fingerpad_grasp_success', row['grasp_success'])),
                'grasp_then_failed_task': bool(row['grasp_success'] and not row['success']),
                'env_steps': int(row['env_steps']),
                'elapsed_time': round(float(row['elapsed_time']), 2),
                'max_lift_cm': round(float(row['grasp_summary']['max_target_lift_m']) * 100.0, 2),
                'ext_sides': [s['side'] for s in (mg.get('external_squares') or [])],
                'wr_sides': [s['side'] for s in (mg.get('wrist_squares') or [])],
                'other_object_px': diag_block.get('other_named_object_pixels', 0),
                'soft_leakage_px': bg_meta.get('soft_leakage_pixels', 0),
                'wrist_strict_clean': wr_bg.get('wrist_strict_clean'),
                'target_coverage': None if diag_block.get('target_coverage') is None else round(float(diag_block['target_coverage']), 4),
                'media': {
                    'raw_dual_mp4': raw_rel,
                    'masked_dual_mp4': masked_rel,
                    'ext_masked_png': ext_png_rel,
                    'wrist_masked_png': wr_png_rel,
                    'ext_overlay_png': overlay_rel,
                },
                'steps_data': {
                    'ext_bboxes': step_ext_bboxes,
                    'wrist_bboxes': step_wr_bboxes,
                    'lift_cm': step_lift_cm,
                    'contact': step_contact,
                    'cov': step_cov,
                },
            })

        first_row = rows[0]
        tasks_payload.append({
            'task_id': tid,
            'rep_state_id': rep_sid,
            'instruction': first_row['task_instruction'],
            'manipulated_object': first_row['manipulated_object'],
            'placement_destination': first_row['placement_destination'],
            'background_anchor_ids': (rep_map['B_High'].get('background_anchor_ids') or []),
            'episodes': episodes,
        })

    payload = {
        'study': {
            'name': 'Stage 2 Formal v2 · Balanced 2×3 Factorial + Baseline',
            'checkpoint': 'HuggingFaceVLA/smolvla_libero',
            'suite': 'libero_spatial',
            'total_valid_rollouts': sum(v['valid_rollouts'] for v in verif_summary),
            'total_infra_failures': sum(v['infrastructure_attempts'] for v in verif_summary),
            'n_tasks': 4,
            'states_per_task': 10,
            'n_blocks': 40,
            'n_conditions': 7,
            'cond_order': COND_ORDER,
            'visibility_exclusions': [
                {'task_id': 0, 'excluded_state_id': 7, 'reason': 'manip_px=0 at t=0 (pre-intervention occluded behind cabinet)'},
                {'task_id': 1, 'excluded_state_id': 5, 'reason': 'manip_px=0 at t=0 (pre-intervention occluded behind cabinet)'},
            ],
        },
        'verification': verif_summary,
        'leakage_audit': leakage_audit,
        'statistics': stats,
        'tasks': tasks_payload,
    }
    js_text = 'window.FORMAL_V2_DATA = ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';\n'
    (data_dir / 'formal_v2.js').write_text(js_text, encoding='utf-8')
    atomic_json(data_dir / 'formal_v2_manifest.json', {
        'n_tasks': len(tasks_payload),
        'n_episodes': sum(len(t['episodes']) for t in tasks_payload),
        'formal_v2_js_bytes': len(js_text.encode('utf-8')),
    })
    print(f'Exported formal_v2 dashboard & 28 representative dual-camera episodes to {docs_dir} (formal_v2.js={len(js_text)//1024} KB)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal-root', default='artifacts/formal_v2')
    parser.add_argument('--docs-dir', default='docs')
    args = parser.parse_args()
    export_formal_site(args.formal_root, args.docs_dir)


if __name__ == '__main__':
    main()
