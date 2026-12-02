"""Export verified Stage 2 rollouts, dual-camera videos, inputs, and 404-state audits into docs/."""
import argparse
import json
from pathlib import Path
import shutil

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from stage2.io.storage import atomic_json

GROUP_DEFS = [
    {
        'id': 'g1_bowl',
        'title_zh': '组 1 · 基线与黑碗目标遮挡（25% / 50% / 75% + 100% 诊断）',
        'title_en': 'Group 1 · Baseline & Manipulated Bowl Occlusion',
        'desc_zh': '对比无遮挡基线与 min_overlap_square 算法生成的 25% / 50% / 75% 主档位及 100% 诊断条件（仅外部相机）。',
    },
    {
        'id': 'g2_plate',
        'title_zh': '组 2 · 放置盘目标遮挡（50% + 100% 诊断）',
        'title_en': 'Group 2 · Placement Destination (Plate) Occlusion',
        'desc_zh': '针对放置目标 plate_1 验证 50% 与 100% 全遮挡，检验失去视觉放置参照后的抓取与放置表现。',
    },
    {
        'id': 'g3_bowl_bg',
        'title_zh': '组 3 · 多位置等面积黑碗背景对照（bg_0 / bg_1）',
        'title_en': 'Group 3 · Multi-Anchor Bowl-Matched Background Controls',
        'desc_zh': '在两个互不重叠的严格桌面区域（bg_0, bg_1）放置与 O50 完全同面积的灰块，消除单一背景位置混杂。',
    },
    {
        'id': 'g4_plate_bg',
        'title_zh': '组 4 · 多位置等面积放置盘背景对照（bg_0 / bg_1）',
        'title_en': 'Group 4 · Multi-Anchor Plate-Matched Background Controls',
        'desc_zh': '在两个严格桌面区域放置与 P50 同面积（~53×53 px）灰块，评估背景位置与面积敏感性。',
    },
    {
        'id': 'g5_wrist_ablate',
        'title_zh': '组 5 · 腕部相机消融控制（Pad 置空 / 全灰填充）',
        'title_en': 'Group 5 · Wrist-Camera Ablation Controls',
        'desc_zh': '通过 SmolVLA 原生 empty_cameras 置空（pad_mask=False）或全图 RGB 128 填充关闭腕部补偿视角。',
    },
    {
        'id': 'g6_dynamic_dual',
        'title_zh': '组 6 · 动态实时跟踪与双视角同步遮挡',
        'title_en': 'Group 6 · Dynamic Tracking & Dual-Camera Masking',
        'desc_zh': '每步重渲染语义分割，随机械臂抓放实时追踪黑碗；O50_dual_dyn 同步在外部与腕部双视角遮挡目标。',
    },
]

COND_META = {
    'Baseline': ('g1_bowl', '无遮挡基线', '外部与腕部双相机完整可见，用于对照任务与抓取基线。'),
    'O25': ('g1_bowl', '黑碗 25%（最小重叠）', '外部视角使用 min_overlap_square 遮挡至少 25% 黑碗像素。'),
    'O50': ('g1_bowl', '黑碗 50%（最小重叠）', '外部视角遮挡至少 50% 黑碗像素，同时尽量避开相邻物体。'),
    'O75': ('g1_bowl', '黑碗 75%（最小重叠）', '外部视角高强度遮挡至少 75% 黑碗像素。'),
    'O100_diag': ('g1_bowl', '黑碗 100%（诊断条件）', '首帧完整覆盖黑碗外接正方形，作为极端诊断条件单独报告。'),
    'P50': ('g2_plate', '放置盘 50%（最小重叠）', '外部视角遮挡至少 50% 放置盘像素。'),
    'P100_diag': ('g2_plate', '放置盘 100%（诊断条件）', '首帧完整覆盖放置盘外接正方形（~96×96 px），作为诊断条件。'),
    'OB50_bg0': ('g3_bowl_bg', '黑碗等面积背景 bg_0', '桌面锚点 bg_0 [320, 460]，面积与 O50 完全相同，严格零重叠。'),
    'OB50_bg1': ('g3_bowl_bg', '黑碗等面积背景 bg_1', '桌面锚点 bg_1 [230, 460]，面积与 O50 完全相同，验证多位置稳健性。'),
    'PB50_bg0': ('g4_plate_bg', '放置盘等面积背景 bg_0', '桌面锚点 bg_0 [320, 460]，面积与 P50 完全相同。'),
    'PB50_bg1': ('g4_plate_bg', '放置盘等面积背景 bg_1', '桌面锚点 bg_1 [230, 460]，面积与 P50 完全相同。'),
    'Baseline_wrist_pad': ('g5_wrist_ablate', '基线 + 腕部置空', '外部相机无遮挡，腕部相机按 SmolVLA empty_cameras 规范置为 -1 且 mask=False。'),
    'O50_wrist_pad': ('g5_wrist_ablate', '黑碗 50% + 腕部置空', '外部遮挡 50% 黑碗并关闭腕部相机，检验失去双视角补偿后的抓取表现。'),
    'O50_wrist_gray': ('g5_wrist_ablate', '黑碗 50% + 腕部全灰', '外部遮挡 50% 黑碗，腕部保留注意力掩码但图像全填 RGB 128。'),
    'O50_ext_dyn': ('g6_dynamic_dual', '黑碗 50% 动态跟踪（外部）', '每步实时重渲染外部分割并更新 50% 遮挡框，随黑碗移动。'),
    'O50_dual_dyn': ('g6_dynamic_dual', '黑碗 50% 动态双视角遮挡', '每步同时跟踪并遮挡外部与腕部两个相机画面中的黑碗（50%）。'),
}


def _make_header(width=512, height=32):
    bar = Image.new('RGB', (width, height), (24, 46, 49))
    draw = ImageDraw.Draw(bar)
    draw.line([(256, 0), (256, height)], fill=(70, 94, 96), width=1)
    draw.text((10, 9), 'External Camera (agentview)', fill=(246, 245, 239))
    draw.text((266, 9), 'Wrist Camera (eye_in_hand)', fill=(246, 245, 239))
    return np.asarray(bar, dtype=np.uint8)


def _ablate_banner(text, bg_color):
    img = Image.new('RGB', (256, 256), bg_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 108, 240, 148], outline=(200, 210, 210), width=1)
    draw.text((26, 122), text, fill=(246, 245, 239) if sum(bg_color) < 300 else (24, 46, 49))
    return np.asarray(img, dtype=np.uint8)


def _scale_bbox_256(bbox):
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    return [
        max(0, min(256, int(round(x0 / 2.0)))),
        max(0, min(256, int(round(y0 / 2.0)))),
        max(0, min(256, int(round(x1 / 2.0)))),
        max(0, min(256, int(round(y1 / 2.0)))),
    ]


def _apply_vis_patch(frame, bbox_256, appearance, fill_rgb):
    if bbox_256 is None:
        return frame
    x0, y0, x1, y1 = bbox_256
    if x1 <= x0 or y1 <= y0:
        return frame
    if appearance == 'gray':
        frame[y0:y1, x0:x1] = 128
    elif appearance == 'table_fill':
        rgb = fill_rgb or [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0]
        frame[y0:y1, x0:x1] = np.rint(np.clip(np.asarray(rgb), 0.0, 1.0) * 255.0).astype(np.uint8)
    elif appearance == 'blur':
        from PIL import ImageFilter
        patch = Image.fromarray(frame[y0:y1, x0:x1]).filter(ImageFilter.GaussianBlur(radius=14))
        frame[y0:y1, x0:x1] = np.asarray(patch, dtype=np.uint8)
    return frame


def _compose_dual_videos(attempt_dir, steps, wrist_mode, raw_out, masked_out, appearance='gray', ext_fill=None, wrist_fill=None):
    header = _make_header()
    pad_banner = _ablate_banner('WRIST ABLATED (pad_mask=False)', (28, 34, 38))
    gray_banner = _ablate_banner('WRIST ABLATED (RGB 128)', (128, 128, 128))

    raw_writer = imageio.get_writer(
        raw_out, fps=30, codec='libx264', pixelformat='yuv420p',
        macro_block_size=16, ffmpeg_params=['-crf', '24', '-movflags', '+faststart'],
    )
    masked_writer = imageio.get_writer(
        masked_out, fps=30, codec='libx264', pixelformat='yuv420p',
        macro_block_size=16, ffmpeg_params=['-crf', '24', '-movflags', '+faststart'],
    )
    count = 0
    try:
        with imageio.get_reader(attempt_dir / 'rollout_external.mp4') as ext_reader, \
             imageio.get_reader(attempt_dir / 'rollout_wrist.mp4') as wr_reader:
            for idx, (ef, wf) in enumerate(zip(ext_reader, wr_reader)):
                raw_dual = np.vstack([header, np.hstack([ef, wf])])
                raw_writer.append_data(raw_dual)

                step_idx = min(idx, len(steps) - 1)
                telem = steps[step_idx].get('mask_telemetry') or {}
                ext_bboxes = telem.get('external_bboxes') or (
                    [telem['external_bbox']] if telem.get('external_bbox') else []
                )
                ef_m = ef.copy()
                for bbox in ext_bboxes:
                    ef_m = _apply_vis_patch(ef_m, _scale_bbox_256(bbox), appearance, ext_fill)

                if wrist_mode == 'ablate_pad':
                    wf_m = pad_banner
                elif wrist_mode == 'ablate_gray':
                    wf_m = gray_banner
                elif wrist_mode == 'mask':
                    wr_bboxes = telem.get('wrist_bboxes') or (
                        [telem['wrist_bbox']] if telem.get('wrist_bbox') else []
                    )
                    wf_m = wf.copy()
                    for bbox in wr_bboxes:
                        wf_m = _apply_vis_patch(wf_m, _scale_bbox_256(bbox), appearance, wrist_fill)
                else:
                    wf_m = wf

                masked_dual = np.vstack([header, np.hstack([ef_m, wf_m])])
                masked_writer.append_data(masked_dual)
                count += 1
        assert count == len(steps) + 1, f'Frame count {count} != {len(steps) + 1}'
    finally:
        raw_writer.close()
        masked_writer.close()


def _copy_png_resized(src, dst, size=(256, 256)):
    Image.open(src).resize(size, Image.Resampling.BILINEAR).save(dst, optimize=True)


def export_site(run_root, audit_root, docs_dir):
    run_root = Path(run_root)
    audit_root = Path(audit_root)
    docs_dir = Path(docs_dir)

    runs_media = docs_dir / 'media' / 'runs'
    inputs_media = docs_dir / 'media' / 'inputs'
    audit_media = docs_dir / 'media' / 'audit'
    analysis_media = docs_dir / 'media' / 'analysis'
    data_dir = docs_dir / 'data'
    for d in (runs_media, inputs_media, audit_media, analysis_media, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in (run_root / 'results.jsonl').read_text().splitlines() if line.strip()]
    by_cond = {r['condition']: r for r in rows}
    verif = json.loads((run_root / 'verification.json').read_text())
    stats = json.loads((run_root / 'analysis' / 'statistics.json').read_text())

    # Copy analysis plots
    for name in ('task_vs_grasp_success.png', 'paired_gaps_task_and_grasp.png'):
        src = run_root / 'analysis' / name
        if src.exists():
            shutil.copy2(src, analysis_media / name)

    # Copy audit summary & preview PNGs
    audit_summary = json.loads((audit_root / 'summary.json').read_text())
    audit_previews = {}
    for tid in ('0', '1', '2', '3'):
        audit_previews[tid] = {}
        for role in ('manipulated_object', 'placement_destination'):
            fname = f'preview_spatial_{tid}_state100_{role}_75.png'
            shutil.copy2(audit_root / fname, audit_media / fname)
            audit_previews[tid][role] = f'media/audit/{fname}'

    ordered_names = [k for k in COND_META if k in by_cond] + [k for k in sorted(by_cond) if k not in COND_META]
    cases = []
    for cname in ordered_names:
        row = by_cond[cname]
        attempt = Path(row['attempt_dir'])
        steps = [json.loads(line) for line in (attempt / 'steps.jsonl').read_text().splitlines() if line.strip()]
        ffi = json.loads((attempt / 'first_frame_intervention.json').read_text())

        raw_rel = f'media/runs/{cname}_raw_dual.mp4'
        masked_rel = f'media/runs/{cname}_masked_dual.mp4'
        _compose_dual_videos(
            attempt,
            steps,
            row['wrist_mode'],
            docs_dir / raw_rel,
            docs_dir / masked_rel,
            appearance=ffi.get('appearance', row.get('mask_appearance', 'gray')),
            ext_fill=ffi.get('ext_fill_rgb'),
            wrist_fill=ffi.get('wrist_fill_rgb'),
        )

        ext_in_rel = f'media/inputs/{cname}_ext_masked.png'
        wr_in_rel = f'media/inputs/{cname}_wrist_masked.png'
        _copy_png_resized(attempt / 'external_masked.png', docs_dir / ext_in_rel)
        _copy_png_resized(attempt / 'wrist_masked.png', docs_dir / wr_in_rel)

        overlay_rel = None
        if (attempt / 'target_overlay_external.png').exists():
            overlay_rel = f'media/inputs/{cname}_ext_overlay.png'
            _copy_png_resized(attempt / 'target_overlay_external.png', docs_dir / overlay_rel)

        ext_diag = (row.get('mask_geometry') or {}).get('external') or {}
        if 'target' in ext_diag:
            dblock = ext_diag['target']
        elif 'background' in ext_diag:
            dblock = ext_diag['background']
        else:
            dblock = {}

        gid, title_zh, desc_zh = COND_META.get(cname, ('g1_bowl', cname, ''))
        step_ext_bboxes = []
        step_wr_bboxes = []
        step_lift_cm = []
        step_contact = []
        step_cov = []
        for s in steps:
            telem = s.get('mask_telemetry') or {}
            step_ext_bboxes.append(telem.get('external_bbox'))
            step_wr_bboxes.append(telem.get('wrist_bbox'))
            step_lift_cm.append(round(float(s['target_lift_dz']) * 100.0, 2))
            step_contact.append(bool(s['gripper_contact_target']))
            cov = telem.get('live_target_coverage')
            step_cov.append(None if cov is None else round(float(cov), 3))

        cases.append({
            'condition': cname,
            'group': gid,
            'title_zh': title_zh,
            'description_zh': desc_zh,
            'kind': row['condition_kind'],
            'target_role': row['target_role'],
            'requested_coverage': row['requested_coverage'],
            'is_diagnostic': row['is_diagnostic'],
            'camera_mode': row['camera_mode'],
            'wrist_mode': row['wrist_mode'],
            'temporal_mode': row['temporal_mode'],
            'mask_placement': row['mask_placement'],
            'background_anchor_id': row['background_anchor_id'],
            'background_anchor': row['background_anchor'],
            'status': row['status'],
            'success': row['success'],
            'grasp_success': row['grasp_success'],
            'env_steps': row['env_steps'],
            'elapsed_time': round(float(row['elapsed_time']), 2),
            'grasp_summary': row['grasp_summary'],
            'temporal_coverage_summary': row.get('temporal_coverage_summary'),
            'reset_diag': {
                'side': dblock.get('side'),
                'pixel_area': dblock.get('pixel_area'),
                'bbox': dblock.get('bbox'),
                'target_coverage': None if dblock.get('target_coverage') is None else round(float(dblock['target_coverage']), 4),
                'other_named_object_pixels': dblock.get('other_named_object_pixels'),
                'robot_pixels': dblock.get('robot_pixels'),
                'img_masks': ffi['img_masks'],
            },
            'media': {
                'raw_dual_mp4': raw_rel,
                'masked_dual_mp4': masked_rel,
                'ext_masked_png': ext_in_rel,
                'wrist_masked_png': wr_in_rel,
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

    payload = {
        'generated_for': {
            'suite': 'libero_spatial',
            'task_id': 0,
            'state_id': 100,
            'instruction': rows[0]['task_instruction'],
            'manipulated_object': rows[0]['manipulated_object'],
            'placement_destination': rows[0]['placement_destination'],
            'checkpoint': 'HuggingFaceVLA/smolvla_libero',
            'n_conditions': len(cases),
        },
        'verification': verif,
        'statistics': stats,
        'groups': GROUP_DEFS,
        'cases': cases,
        'geometry_audit': {
            'summary': audit_summary,
            'previews': audit_previews,
        },
    }
    js_text = 'window.STAGE2_DATA = ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';\n'
    (data_dir / 'cases.js').write_text(js_text, encoding='utf-8')
    atomic_json(data_dir / 'export_manifest.json', {
        'n_cases': len(cases),
        'cases_js_bytes': len(js_text.encode('utf-8')),
    })
    print(f'Exported {len(cases)} dual-camera Stage 2 cases to {docs_dir} (cases.js={len(js_text)//1024} KB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', default='artifacts/minimal_verification_v1')
    parser.add_argument('--audit-root', default='artifacts/geometry_audit_ref')
    parser.add_argument('--docs-dir', default='docs')
    args = parser.parse_args()
    export_site(args.run_root, args.audit_root, args.docs_dir)


if __name__ == '__main__':
    main()
