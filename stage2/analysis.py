"""Stage 2 offline paired bootstrap analysis: dual metrics (task & grasp), multi-anchor, and diagnostic split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from stage2.io.storage import atomic_json

VALID_STATUSES = {'success', 'valid_task_failure', 'task_timeout'}


def _ci95(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def build_blocks(rows, phase='formal', allow_synthetic=False):
    selected = [r for r in rows if r.get('study_phase') == phase]
    if not selected:
        raise ValueError(f'No rows for study_phase={phase!r}')
    if any(r.get('data_origin') == 'synthetic' for r in selected) and not allow_synthetic:
        raise ValueError('Synthetic data rejected in real analysis')

    units = defaultdict(dict)
    meta_by_cond = {}
    infra = 0
    for row in selected:
        if row['status'] == 'infrastructure_failure':
            infra += 1
            continue
        if row['status'] not in VALID_STATUSES:
            raise ValueError(f'Unknown status: {row["status"]}')
        key = ((row['suite'], int(row['task_id'])), int(row['state_id']))
        cname = row['condition']
        if cname in units[key]:
            raise ValueError(f'Duplicate valid condition {cname} in {key}')
        units[key][cname] = row
        meta_by_cond[cname] = {
            'condition': cname,
            'kind': row.get('condition_kind'),
            'target_role': row.get('target_role'),
            'requested_coverage': row.get('requested_coverage'),
            'is_diagnostic': bool(row.get('is_diagnostic', False)),
            'camera_mode': row.get('camera_mode'),
            'temporal_mode': row.get('temporal_mode'),
            'mask_placement': row.get('mask_placement'),
            'background_anchor_id': row.get('background_anchor_id'),
        }

    cond_names = sorted(meta_by_cond)
    cond_set = set(cond_names)
    blocks = defaultdict(list)
    for (task, sid), unit in sorted(units.items()):
        if set(unit) != cond_set:
            raise ValueError(f'Incomplete block {task}/{sid}: missing {sorted(cond_set - set(unit))}')
        if len({r['state_sha256'] for r in unit.values()}) != 1:
            raise ValueError(f'Paired block {task}/{sid} has mismatched state_sha256')
        blocks[task].append([
            (int(bool(unit[c]['success'])), int(bool(unit[c]['grasp_success'])))
            for c in cond_names
        ])

    return {
        f'{suite}:{tid}': np.asarray(vals, dtype=np.float64)
        for (suite, tid), vals in blocks.items()
    }, cond_names, meta_by_cond, infra


def _find_matched_contrasts(cond_names, meta_by_cond):
    """Pair each background condition and multi-anchor mean with its matched target condition."""
    targets = {}
    bgs_by_group = defaultdict(list)
    for idx, cname in enumerate(cond_names):
        m = meta_by_cond[cname]
        group_key = (
            m['target_role'], m['requested_coverage'], m['is_diagnostic'],
            m['camera_mode'], m['temporal_mode'], m['mask_placement'],
        )
        if m['kind'] == 'target':
            targets[group_key] = (idx, cname)
        elif m['kind'] == 'background':
            bgs_by_group[group_key].append((idx, cname))

    single_pairs = []
    multi_anchor_groups = []
    for group_key, bg_list in sorted(bgs_by_group.items()):
        if group_key not in targets:
            continue
        t_idx, t_name = targets[group_key]
        for b_idx, b_name in bg_list:
            single_pairs.append((f'{b_name} - {t_name}', b_idx, t_idx))
        if len(bg_list) > 1:
            multi_anchor_groups.append((
                f'mean_bg({",".join(b for _, b in bg_list)}) - {t_name}',
                [b_idx for b_idx, _ in bg_list],
                t_idx,
            ))
    return single_pairs, multi_anchor_groups


def summarize(blocks, cond_names, meta_by_cond, n_bootstrap=5000, seed=20261115):
    rng = np.random.default_rng(seed)
    single_pairs, multi_groups = _find_matched_contrasts(cond_names, meta_by_cond)

    def summarize_metric(metric_idx):
        per_task = {}
        task_pts = []
        task_boots = []
        for task, arr in sorted(blocks.items()):
            mat = arr[:, :, metric_idx]  # (N_states, N_conds)
            indices = rng.integers(0, len(mat), size=(n_bootstrap, len(mat)))
            boot = mat[indices].mean(axis=1)  # (n_boot, N_conds)
            point = mat.mean(axis=0)
            ci = _ci95(boot)

            contrasts = {}
            for label, b_idx, t_idx in single_pairs:
                diff_pt = float(point[b_idx] - point[t_idx])
                diff_boot = boot[:, b_idx] - boot[:, t_idx]
                contrasts[label] = {'point': diff_pt, 'ci95': _ci95(diff_boot[:, None])[0]}
            for label, b_idxs, t_idx in multi_groups:
                diff_pt = float(np.mean([point[i] for i in b_idxs]) - point[t_idx])
                diff_boot = boot[:, b_idxs].mean(axis=1) - boot[:, t_idx]
                contrasts[label] = {'point': diff_pt, 'ci95': _ci95(diff_boot[:, None])[0]}

            per_task[task] = {
                'n_blocks': len(mat),
                'rates': dict(zip(cond_names, point.tolist())),
                'rate_ci95': dict(zip(cond_names, ci)),
                'matched_bg_minus_target_gaps': contrasts,
            }
            task_pts.append(point)
            task_boots.append(boot)

        avg_pt = np.mean(task_pts, axis=0)
        avg_boot = np.mean(task_boots, axis=0)
        avg_contrasts = {}
        for label, b_idx, t_idx in single_pairs:
            diff_pt = float(avg_pt[b_idx] - avg_pt[t_idx])
            diff_boot = avg_boot[:, b_idx] - avg_boot[:, t_idx]
            avg_contrasts[label] = {'point': diff_pt, 'ci95': _ci95(diff_boot[:, None])[0]}
        for label, b_idxs, t_idx in multi_groups:
            diff_pt = float(np.mean([avg_pt[i] for i in b_idxs]) - avg_pt[t_idx])
            diff_boot = avg_boot[:, b_idxs].mean(axis=1) - avg_boot[:, t_idx]
            avg_contrasts[label] = {'point': diff_pt, 'ci95': _ci95(diff_boot[:, None])[0]}

        return {
            'per_task': per_task,
            'equal_task_average': {
                'rates': dict(zip(cond_names, avg_pt.tolist())),
                'rate_ci95': dict(zip(cond_names, _ci95(avg_boot))),
                'matched_bg_minus_target_gaps': avg_contrasts,
            },
        }

    return {
        'bootstrap_replicates': n_bootstrap,
        'bootstrap_seed': seed,
        'conditions': [meta_by_cond[c] for c in cond_names],
        'primary_conditions': [c for c in cond_names if not meta_by_cond[c]['is_diagnostic']],
        'diagnostic_conditions': [c for c in cond_names if meta_by_cond[c]['is_diagnostic']],
        'task_success': summarize_metric(0),
        'grasp_success': summarize_metric(1),
    }


def make_plots(report, output_dir):
    conds = [c['condition'] for c in report['conditions']]
    x = np.arange(len(conds))
    ts = report['task_success']['equal_task_average']['rates']
    gs = report['grasp_success']['equal_task_average']['rates']

    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(conds)), 4.5))
    w = 0.36
    ax.bar(x - w / 2, [ts[c] for c in conds], width=w, label='Task success')
    ax.bar(x + w / 2, [gs[c] for c in conds], width=w, label='Grasp success')
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=25, ha='right')
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel('Rate')
    ax.set_title('Stage 2 Task Success vs Grasp Success')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / 'task_vs_grasp_success.png', dpi=200)
    plt.close(fig)

    gaps_t = report['task_success']['equal_task_average']['matched_bg_minus_target_gaps']
    gaps_g = report['grasp_success']['equal_task_average']['matched_bg_minus_target_gaps']
    if gaps_t:
        labels = list(gaps_t.keys())
        y = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.7 * len(labels))))
        for offset, (title, gdict) in [(-0.15, ('Task gap', gaps_t)), (0.15, ('Grasp gap', gaps_g))]:
            pts = np.array([gdict[k]['point'] for k in labels])
            cis = np.array([gdict[k]['ci95'] for k in labels])
            yerr = np.maximum(0.0, np.vstack((pts - cis[:, 0], cis[:, 1] - pts)))
            ax.errorbar(pts, y + offset, xerr=yerr, fmt='o', capsize=4, label=title)
        ax.axvline(0.0, color='black', linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel('Background - Target rate')
        ax.set_title('Matched Background-minus-Target Gaps (95% paired bootstrap)')
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / 'paired_gaps_task_and_grasp.png', dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', choices=['smoke', 'pilot', 'formal'], default='pilot')
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--n-bootstrap', type=int, default=5000)
    args = parser.parse_args()

    rows = []
    for f in args.input:
        rows.extend(json.loads(line) for line in Path(f).read_text().splitlines() if line.strip())

    blocks, cond_names, meta_by_cond, infra = build_blocks(rows, phase=args.phase)
    report = summarize(blocks, cond_names, meta_by_cond, n_bootstrap=args.n_bootstrap, seed=args.seed)
    report.update(
        study_phase=args.phase,
        data_origin='real_rollout',
        input_files=args.input,
        infrastructure_attempts=infra,
    )
    if args.phase in ('smoke', 'pilot'):
        report['warning'] = 'Pilot/smoke only; not a formal population estimate.'

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'statistics.json', report)
    make_plots(report, out)
    print(f'Saved Stage 2 {args.phase} analysis to {out}')


if __name__ == '__main__':
    main()
