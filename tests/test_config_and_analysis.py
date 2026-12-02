import hashlib
import json
import os
from pathlib import Path
import pytest

from stage2.analysis import _mcnemar_exact_p, build_blocks, summarize
from stage2.config import build_execution_order, load_and_validate_config, stage2_code_hash


def test_stage2_code_hash_and_optional_stage1_integrity():
    assert len(stage2_code_hash()) == 64
    stage1_root = Path(os.environ.get('VLA_STAGE1_ROOT', '/home/zy/vla_study'))
    proto_path = stage1_root / 'configs/formal_fresh100_protocol.json'
    if proto_path.exists():
        proto = json.loads(proto_path.read_text())
        src_paths = sorted((stage1_root / 'src').rglob('*.py')) + [
            stage1_root / 'requirements-lock.txt',
            stage1_root / 'configs/source_versions.json',
            stage1_root / 'scripts/formal_protocol.py',
        ]
        s1_hash = hashlib.sha256(
            b''.join(str(p.relative_to(stage1_root)).encode() + b'\0' + p.read_bytes() for p in src_paths)
        ).hexdigest()
        assert s1_hash == proto['execution_code_hash']


def test_within_layout_order_keeps_each_state_block_contiguous():
    order = build_execution_order([10, 20, 30], ['Baseline', 'O50', 'OB50_bg0'], order_seed=42, scope='within_layout')
    assert [s for s, _ in order[:3]] == [10, 10, 10]
    assert [s for s, _ in order[3:6]] == [20, 20, 20]
    assert [s for s, _ in order[6:9]] == [30, 30, 30]
    assert set(c for _, c in order[:3]) == {'Baseline', 'O50', 'OB50_bg0'}


def test_formal_phase_requires_explicit_approval(tmp_path):
    cfg_path = tmp_path / 'formal.yaml'
    cfg_path.write_text(
        """
study_phase: formal
suite: libero_spatial
task_id: 0
state_ids: [0, 1]
max_rollouts: 10
background_anchors:
  bg_0: [320, 460]
conditions:
  - name: Baseline
    kind: baseline
"""
    )
    with pytest.raises(PermissionError):
        load_and_validate_config(cfg_path)


def test_multi_anchor_dual_metric_bootstrap_analysis():
    rows = []
    for tid in range(2):
        for sid in range(10):
            # Target: task=0.4, grasp=0.8; bg_0: task=0.8, grasp=0.9; bg_1: task=0.6, grasp=0.9
            outcomes = {
                'Baseline': (True, True),
                'O50': (sid < 4, sid < 8),
                'OB50_bg0': (sid < 8, sid < 9),
                'OB50_bg1': (sid < 6, sid < 9),
                'O100_diag': (sid < 1, sid < 2),
            }
            for cname, (ts, gs) in outcomes.items():
                kind = 'baseline' if cname == 'Baseline' else ('background' if cname.startswith('OB') else 'target')
                rows.append({
                    'study_phase': 'pilot',
                    'data_origin': 'synthetic',
                    'suite': 'libero_spatial',
                    'task_id': tid,
                    'state_id': sid,
                    'condition': cname,
                    'condition_kind': kind,
                    'target_role': None if kind == 'baseline' else 'manipulated_object',
                    'requested_coverage': None if kind == 'baseline' else (1.0 if cname == 'O100_diag' else 0.5),
                    'is_diagnostic': cname == 'O100_diag',
                    'camera_mode': 'external_only',
                    'temporal_mode': 'static_initial',
                    'mask_placement': 'min_overlap_square',
                    'background_anchor_id': cname.split('_')[1] if kind == 'background' else None,
                    'status': 'success' if ts else 'task_timeout',
                    'success': ts,
                    'grasp_success': gs,
                    'state_sha256': f'hash-{tid}-{sid}',
                })
    blocks, names, meta, infra = build_blocks(rows, phase='pilot', allow_synthetic=True)
    assert infra == 0
    rep = summarize(blocks, names, meta, n_bootstrap=200, seed=42)
    assert rep['diagnostic_conditions'] == ['O100_diag']
    assert 'O100_diag' not in rep['primary_conditions']
    ts_gaps = rep['task_success']['equal_task_average']['matched_bg_minus_target_gaps']
    gs_gaps = rep['grasp_success']['equal_task_average']['matched_bg_minus_target_gaps']
    assert pytest.approx(ts_gaps['mean_bg(OB50_bg0,OB50_bg1) - O50']['point'], abs=1e-6) == 0.3
    assert pytest.approx(gs_gaps['mean_bg(OB50_bg0,OB50_bg1) - O50']['point'], abs=1e-6) == 0.1


def test_strict_tabletop_preferred_config_mcnemar_and_rq2_interaction(tmp_path):
    cfg_path = tmp_path / 'pilot.yaml'
    cfg_path.write_text(
        """
study_phase: pilot
suite: libero_spatial
task_id: 1
state_ids: [0, 1]
max_rollouts: 4
background_policy: strict_tabletop_preferred
background_anchors:
  bg_1: [100, 460]
  bg_2: [390, 470]
conditions:
  - name: Baseline
    kind: baseline
  - name: B_High
    kind: background
    target_role: both_separate
    coverage: 1.0
    side_scale: 1.15
    background_anchor_ids: [bg_2, bg_1]
"""
    )
    cfg = load_and_validate_config(cfg_path)
    assert cfg['conditions'][1]['background_policy'] == 'strict_tabletop_preferred'
    assert cfg['conditions'][1]['background_anchor_ids'] == ['bg_2', 'bg_1']

    assert pytest.approx(_mcnemar_exact_p(8, 0), abs=1e-9) == 2.0 / 256.0
    assert _mcnemar_exact_p(0, 0) == 1.0

    rows = []
    for tid in range(2):
        for sid in range(10):
            outcomes = {
                'Baseline': (True, True),
                'B_Low': (sid < 9, True),
                'B_Med': (sid < 9, True),
                'B_High': (sid < 8, sid < 9),
                'T_Low': (sid < 8, True),
                'T_Med': (sid < 5, sid < 9),
                'T_High': (sid < 2, sid < 6),
            }
            for cname, (ts, gs) in outcomes.items():
                kind = 'baseline' if cname == 'Baseline' else ('background' if cname.startswith('B_') else 'target')
                cov = None if kind == 'baseline' else (0.5 if cname.endswith('Low') else (0.75 if cname.endswith('Med') else 1.0))
                rows.append({
                    'study_phase': 'formal',
                    'data_origin': 'synthetic',
                    'suite': 'libero_spatial',
                    'task_id': tid,
                    'state_id': sid,
                    'condition': cname,
                    'condition_kind': kind,
                    'target_role': None if kind == 'baseline' else 'both_separate',
                    'requested_coverage': cov,
                    'is_diagnostic': bool(cov == 1.0),
                    'side_scale': 1.15 if cov == 1.0 else 1.0,
                    'camera_mode': 'dual_camera_mask',
                    'temporal_mode': 'static_initial',
                    'mask_placement': 'min_overlap_square',
                    'mask_appearance': 'table_fill',
                    'background_anchor_id': 'bg_2' if kind == 'background' else None,
                    'status': 'success' if ts else 'task_timeout',
                    'success': ts,
                    'grasp_success': gs,
                    'fingerpad_grasp_success': gs,
                    'state_sha256': f'h-{tid}-{sid}',
                })
    blocks, names, meta, _ = build_blocks(rows, phase='formal', allow_synthetic=True)
    rep = summarize(blocks, names, meta, n_bootstrap=300, seed=7)
    ts_avg = rep['task_success']['equal_task_average']
    assert pytest.approx(ts_avg['matched_bg_minus_target_gaps']['B_High - T_High']['point'], abs=1e-6) == 0.6
    assert ts_avg['matched_bg_minus_target_gaps']['B_High - T_High']['mcnemar_exact_p'] < 0.01
    rq2 = ts_avg['rq2_severity_interaction']
    assert pytest.approx(rq2['high_minus_low_interaction']['point'], abs=1e-6) == 0.5
    assert rq2['high_minus_low_interaction']['paired_sign_flip_p'] < 0.05
    assert rq2['linear_slope_diff']['slope_diff_bg_minus_target'] > 0.5
