"""Stage 2 offline paired bootstrap analysis: dual metrics (task & grasp), McNemar tests, and RQ2 interaction."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from stage2.io.storage import atomic_json

VALID_STATUSES = {'success', 'valid_task_failure', 'task_timeout'}


def _ci95(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def _mcnemar_exact_p(b, c):
    """Two-sided exact binomial McNemar p-value from discordant paired counts."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    if n <= 1000:
        denom = 1 << n
        tail = sum(math.comb(n, k) for k in range(0, m + 1)) / denom
    else:
        log_denom = n * math.log(2.0)
        log_n_fact = math.lgamma(n + 1)
        tail = sum(
            math.exp(log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log_denom)
            for k in range(0, m + 1)
        )
    return float(min(1.0, 2.0 * tail))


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
            'side_scale': float(row.get('side_scale', 1.0)),
            'camera_mode': row.get('camera_mode'),
            'temporal_mode': row.get('temporal_mode'),
            'mask_placement': row.get('mask_placement'),
            'mask_appearance': row.get('mask_appearance', 'gray'),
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
        row_vals = []
        for c in cond_names:
            r = unit[c]
            ts = int(bool(r['success']))
            gs = int(bool(r['grasp_success']))
            gtf = int(bool(gs) and not bool(ts))
            fpg = int(bool(r.get('fingerpad_grasp_success', gs)))
            row_vals.append((ts, gs, gtf, fpg))
        blocks[task].append(row_vals)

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
            m['target_role'],
            m['requested_coverage'],
            m['is_diagnostic'],
            float(m.get('side_scale', 1.0)),
            m['camera_mode'],
            m['temporal_mode'],
            m['mask_placement'],
            m.get('mask_appearance', 'gray'),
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


def _find_severity_pairs(cond_names, meta_by_cond):
    """Find matched (Background, Target) pairs across severity levels for RQ2 interaction analysis."""
    families = defaultdict(lambda: defaultdict(dict))
    for idx, cname in enumerate(cond_names):
        m = meta_by_cond[cname]
        if m['kind'] not in ('target', 'background') or m['requested_coverage'] is None:
            continue
        fam_key = (
            m['target_role'],
            m['camera_mode'],
            m['temporal_mode'],
            m['mask_placement'],
            m.get('mask_appearance', 'gray'),
        )
        cov_key = round(float(m['requested_coverage']), 4)
        families[fam_key][cov_key].setdefault(m['kind'], []).append((idx, cname))

    for _, by_cov in sorted(families.items()):
        matched = {}
        for cov_key, by_kind in sorted(by_cov.items()):
            if 'target' in by_kind and 'background' in by_kind:
                t_idx, t_name = by_kind['target'][0]
                b_idx, b_name = by_kind['background'][0]
                matched[cov_key] = (b_idx, b_name, t_idx, t_name)
        if 0.5 in matched and 1.0 in matched:
            return matched
    return None


def _paired_discordant(mat, idx_a, idx_b):
    a = mat[:, idx_a]
    b = mat[:, idx_b]
    n_a_only = int(np.sum((a == 1) & (b == 0)))
    n_b_only = int(np.sum((a == 0) & (b == 1)))
    return n_a_only, n_b_only, _mcnemar_exact_p(n_a_only, n_b_only)


def summarize(blocks, cond_names, meta_by_cond, n_bootstrap=5000, seed=20261115):
    rng = np.random.default_rng(seed)
    single_pairs, multi_groups = _find_matched_contrasts(cond_names, meta_by_cond)
    sev_pairs = _find_severity_pairs(cond_names, meta_by_cond)
    base_idx = cond_names.index('Baseline') if 'Baseline' in cond_names else None

    def summarize_metric(metric_idx):
        per_task = {}
        task_pts = []
        task_boots = []
        task_mats = []
        for task, arr in sorted(blocks.items()):
            mat = arr[:, :, metric_idx]  # (N_states, N_conds)
            task_mats.append(mat)
            indices = rng.integers(0, len(mat), size=(n_bootstrap, len(mat)))
            boot = mat[indices].mean(axis=1)  # (n_boot, N_conds)
            point = mat.mean(axis=0)
            ci = _ci95(boot)

            contrasts = {}
            for label, b_idx, t_idx in single_pairs:
                diff_pt = float(point[b_idx] - point[t_idx])
                diff_boot = boot[:, b_idx] - boot[:, t_idx]
                nb, nt, mp = _paired_discordant(mat, b_idx, t_idx)
                contrasts[label] = {
                    'point': diff_pt,
                    'ci95': _ci95(diff_boot[:, None])[0],
                    'n_b_only': nb,
                    'n_t_only': nt,
                    'mcnemar_exact_p': mp,
                }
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

        pooled = np.vstack(task_mats)
        avg_pt = np.mean(task_pts, axis=0)
        avg_boot = np.mean(task_boots, axis=0)
        avg_contrasts = {}
        for label, b_idx, t_idx in single_pairs:
            diff_pt = float(avg_pt[b_idx] - avg_pt[t_idx])
            diff_boot = avg_boot[:, b_idx] - avg_boot[:, t_idx]
            nb, nt, mp = _paired_discordant(pooled, b_idx, t_idx)
            avg_contrasts[label] = {
                'point': diff_pt,
                'ci95': _ci95(diff_boot[:, None])[0],
                'n_b_only': nb,
                'n_t_only': nt,
                'mcnemar_exact_p': mp,
            }
        for label, b_idxs, t_idx in multi_groups:
            diff_pt = float(np.mean([avg_pt[i] for i in b_idxs]) - avg_pt[t_idx])
            diff_boot = avg_boot[:, b_idxs].mean(axis=1) - avg_boot[:, t_idx]
            avg_contrasts[label] = {'point': diff_pt, 'ci95': _ci95(diff_boot[:, None])[0]}

        vs_baseline = {}
        if base_idx is not None:
            for c_idx, cname in enumerate(cond_names):
                if c_idx == base_idx:
                    continue
                diff_pt = float(avg_pt[base_idx] - avg_pt[c_idx])
                diff_boot = avg_boot[:, base_idx] - avg_boot[:, c_idx]
                nb, nc, mp = _paired_discordant(pooled, base_idx, c_idx)
                vs_baseline[f'Baseline - {cname}'] = {
                    'point': diff_pt,
                    'ci95': _ci95(diff_boot[:, None])[0],
                    'n_baseline_only': nb,
                    'n_cond_only': nc,
                    'mcnemar_exact_p': mp,
                }

        rq2_interaction = None
        if sev_pairs is not None:
            b_lo, b_lo_name, t_lo, t_lo_name = sev_pairs[0.5]
            b_hi, b_hi_name, t_hi, t_hi_name = sev_pairs[1.0]
            inter_pt = float((avg_pt[b_hi] - avg_pt[t_hi]) - (avg_pt[b_lo] - avg_pt[t_lo]))
            inter_boot = (avg_boot[:, b_hi] - avg_boot[:, t_hi]) - (avg_boot[:, b_lo] - avg_boot[:, t_lo])
            boot_p = float(min(1.0, 2.0 * min(np.mean(inter_boot <= 0.0), np.mean(inter_boot >= 0.0))))

            # Equal-task paired sign-flip permutation test across blocks (10,000 flips)
            perm_rng = np.random.default_rng(seed + 100 + metric_idx)
            n_perm = 10000
            perm_task_means = []
            for mat in task_mats:
                d_vec = (mat[:, b_hi] - mat[:, t_hi]) - (mat[:, b_lo] - mat[:, t_lo])
                signs = perm_rng.choice([-1.0, 1.0], size=(n_perm, len(d_vec)))
                perm_task_means.append((signs * d_vec[None, :]).mean(axis=1))
            perm_inter = np.mean(perm_task_means, axis=0)
            perm_p = float(np.mean(np.abs(perm_inter) >= abs(inter_pt) - 1e-12))

            rq2_interaction = {
                'low_pair': [b_lo_name, t_lo_name],
                'high_pair': [b_hi_name, t_hi_name],
                'high_minus_low_interaction': {
                    'point': inter_pt,
                    'ci95': _ci95(inter_boot[:, None])[0],
                    'bootstrap_two_sided_p': boot_p,
                    'paired_sign_flip_p': perm_p,
                    'n_permutations': n_perm,
                },
            }

            if 0.75 in sev_pairs:
                b_med, b_med_name, t_med, t_med_name = sev_pairs[0.75]
                covs = np.array([0.50, 0.75, 1.00], dtype=np.float64)
                xc = covs - covs.mean()
                denom = float(np.dot(xc, xc))
                b_pt_vec = np.array([avg_pt[b_lo], avg_pt[b_med], avg_pt[b_hi]], dtype=np.float64)
                t_pt_vec = np.array([avg_pt[t_lo], avg_pt[t_med], avg_pt[t_hi]], dtype=np.float64)
                b_slope_pt = float(np.dot(xc, b_pt_vec) / denom)
                t_slope_pt = float(np.dot(xc, t_pt_vec) / denom)
                slope_diff_pt = float(b_slope_pt - t_slope_pt)

                b_boot_mat = np.stack([avg_boot[:, b_lo], avg_boot[:, b_med], avg_boot[:, b_hi]], axis=1)
                t_boot_mat = np.stack([avg_boot[:, t_lo], avg_boot[:, t_med], avg_boot[:, t_hi]], axis=1)
                slope_diff_boot = ((b_boot_mat - t_boot_mat) @ xc) / denom
                slope_boot_p = float(min(1.0, 2.0 * min(np.mean(slope_diff_boot <= 0.0), np.mean(slope_diff_boot >= 0.0))))
                rq2_interaction['med_pair'] = [b_med_name, t_med_name]
                rq2_interaction['linear_slope_diff'] = {
                    'coverages': covs.tolist(),
                    'bg_slope': b_slope_pt,
                    'target_slope': t_slope_pt,
                    'slope_diff_bg_minus_target': slope_diff_pt,
                    'ci95': _ci95(slope_diff_boot[:, None])[0],
                    'bootstrap_two_sided_p': slope_boot_p,
                }

        return {
            'per_task': per_task,
            'equal_task_average': {
                'rates': dict(zip(cond_names, avg_pt.tolist())),
                'rate_ci95': dict(zip(cond_names, _ci95(avg_boot))),
                'matched_bg_minus_target_gaps': avg_contrasts,
                'baseline_minus_condition': vs_baseline,
                'rq2_severity_interaction': rq2_interaction,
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
        'grasp_then_failed_task': summarize_metric(2),
        'fingerpad_grasp_success': summarize_metric(3),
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

    ts_avg = report['task_success']['equal_task_average']
    rq2 = ts_avg.get('rq2_severity_interaction')
    if rq2:
        t_names = [rq2['low_pair'][1]]
        b_names = [rq2['low_pair'][0]]
        tick_labels = ['Low (50%)']
        if 'med_pair' in rq2:
            t_names.append(rq2['med_pair'][1])
            b_names.append(rq2['med_pair'][0])
            tick_labels.append('Med (75%)')
        t_names.append(rq2['high_pair'][1])
        b_names.append(rq2['high_pair'][0])
        tick_labels.append('High (100%+1.15x)')

        sx = np.arange(len(tick_labels))
        ts_cis = ts_avg['rate_ci95']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

        for series_names, label, marker, color in [
            (b_names, 'Background Control (area-matched)', 's', '#2a7b6f'),
            (t_names, 'Target Occlusion (both_separate)', 'o', '#b8422b'),
        ]:
            pts = np.array([ts[n] for n in series_names])
            cis = np.array([ts_cis[n] for n in series_names])
            yerr = np.maximum(0.0, np.vstack((pts - cis[:, 0], cis[:, 1] - pts)))
            ax1.errorbar(sx, pts, yerr=yerr, fmt=f'{marker}-', color=color, linewidth=2.2, capsize=5, label=label)

        if 'Baseline' in ts:
            ax1.axhline(ts['Baseline'], color='#182e31', linestyle='--', linewidth=1.4, label=f'Unoccluded Baseline ({ts["Baseline"]:.2f})')
        ax1.set_xticks(sx)
        ax1.set_xticklabels(tick_labels)
        ax1.set_ylim(-0.02, 1.05)
        ax1.set_ylabel('Task Success Rate')
        ax1.set_title('RQ1 & RQ2: Occlusion Relevance × Severity')
        ax1.legend(loc='lower left', fontsize=8.5)
        ax1.grid(alpha=0.25)

        gtf = report['grasp_then_failed_task']['equal_task_average']['rates']
        order = (['Baseline'] if 'Baseline' in ts else []) + [
            n for pair in zip(b_names, t_names) for n in pair
        ]
        bx = np.arange(len(order))
        w2 = 0.36
        ax2.bar(bx - w2 / 2, [gs[c] for c in order], width=w2, color='#2c5d8a', label='Grasp Success')
        ax2.bar(bx + w2 / 2, [gtf[c] for c in order], width=w2, color='#d9822b', label='Grasp-then-Fail Placement')
        ax2.set_xticks(bx)
        ax2.set_xticklabels(order, rotation=25, ha='right')
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_ylabel('Rate')
        ax2.set_title('Mechanism: Grasp vs Post-Grasp Placement Failure')
        ax2.legend(fontsize=8.5)
        ax2.grid(axis='y', alpha=0.25)

        fig.tight_layout()
        fig.savefig(output_dir / 'dose_response_interaction.png', dpi=200)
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
