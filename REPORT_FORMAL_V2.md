# II2202 Stage 2 Formal v2 Research Report
## Evaluating Visual Occlusion Robustness of a Lightweight Vision-Language-Action Model (`SmolVLA` on `LIBERO-Spatial`)

## 1. Study Design & Methodological Evolution

This study evaluates whether lightweight Vision-Language-Action (VLA) policies rely selectively on **task-relevant visual cues** versus suffering from **non-specific visual perturbation**, and how this selectivity interacts with **occlusion severity**:

- **RQ1 (Visual-Content Relevance)**: Does occluding task-relevant objects degrade manipulation performance more severely than equal-area, area-matched background occlusion?
- **RQ2 (Severity Interaction)**: Does the performance gap between task-relevant and task-irrelevant occlusion widen as occlusion severity increases from Low (50%) to Medium (75%) to High (100% + 1.15× diagnostic boundary dilation)?

### Key Methodological Corrections from Pilot Calibration (Round 1 → Round 2 → Formal v2)
1. **Simultaneous Target & Destination Masking (`both_separate`)**: Single-object bowl masking allowed `SmolVLA` to triangulate bowl location relative to the visible plate (`plate_1`) and scene distractors. Formal v2 places independent, overlap-minimized (`min_overlap_square`) bounding squares on **both** `manipulated_object` (`akita_black_bowl_1`) and `placement_destination` (`plate_1`), paired with two non-overlapping equal-side background squares anchored on clean tabletop coordinates (`bg_0/bg_1` for Tasks 0, 2, 3; `bg_2/bg_1` for Task 1).
2. **Tabletop Median Fill (`table_fill`) Replacing Neutral Gray**: Round 1 calibration showed neutral RGB 128 gray patches created spurious edge saliency that degraded background controls even off-object. Replacing patches with each camera's reset tabletop median RGB stabilizes background controls near baseline while preserving occlusion of object features.
3. **Dual-Camera Intervention with Peripheral Wrist Controls**: Because `SmolVLA` observes both `agentview` (external) and `robot0_eye_in_hand` (wrist), occluding only the external view fails whenever the gripper enters close proximity. Formal v2 tracks wrist target objects (`max_wrist_side = 180 px`, `wrist_side_scale = 1.0`) and places wrist background controls strictly in peripheral tabletop regions (`prefer_position = periphery`), yielding `120/120` (`100%`) strictly clean wrist background frames.
4. **Zero-Distractor Prioritized Placement (`strict_tabletop_preferred`)**: Background controls prioritize zero overlap against all named distractor objects and scene boundaries while strictly forbidding overlap with task objects and robot geometry. Across all `120` background rollouts (`B_Low`, `B_Med`, `B_High`), `other_named_object_pixels == 0` in `120/120` rollouts.
5. **Contact-Aware Grasp Metric (`any_finger_contact ∨ fingerpad_contact`)**: Fixed false negatives from dual-fingerpad contact (`robosuite._check_grasp`) during valid rim-hook lifts while retaining `fingerpad_grasp_success` as a secondary telemetry column.
6. **Pre-Intervention `t=0` Visibility Screening**: In the held-out `generated_states_v1` pools, Task 0 `state_id=7` (`manip_px=0, dest_px=6616`) and Task 1 `state_id=5` (`manip_px=0, dest_px=5256`) had the target bowl completely occluded behind static cabinet geometry at reset (`t=0`), making graded `50%/75%/100%` target occlusion undefined. Per the pre-intervention visibility rule (`manip_px > 0` and `dest_px > 0`), both states were replaced prior to completion with the next held-out states (`[0..6, 8..10]` for Task 0; `[0..4, 6..10]` for Task 1; `[0..9]` for Tasks 2 & 3).

---

## 2. Formal v2 Results Summary (`N = 280` Paired Rollouts, 40 Blocks × 7 Conditions)

All `280/280` rollouts completed with `0` infrastructure failures and passed offline state-pairing, tensor-equivalence, area-matching, and grasp-telemetry verification (`stage2.verify`). Statistics below use 10,000 paired block bootstrap replicates and two-sided exact binomial McNemar tests over pooled paired blocks.

### Equal-Task Means Across `LIBERO-Spatial` Tasks 0–3 (`N = 40` Paired Layouts)

| Condition | Task Success [95% CI] | T0 | T1 | T2 | T3 | Grasp Success [95% CI] | Grasp-then-Fail Placement | Fingerpad Grasp | Base − Cond (Exact McNemar *p*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline` | **0.775** [0.650, 0.900] | 0.70 | 0.60 | 0.80 | 1.00 | **0.825** [0.725, 0.925] | **0.050** [0.000, 0.125] | 0.750 | — |
| `B_Low` (50%) | **0.800** [0.700, 0.900] | 0.70 | 0.50 | 1.00 | 1.00 | 0.850 [0.750, 0.950] | 0.050 [0.000, 0.125] | 0.800 | −0.025 (*p* = 1.000) |
| `B_Med` (75%) | **0.725** [0.600, 0.850] | 0.70 | 0.40 | 0.80 | 1.00 | 0.850 [0.750, 0.950] | 0.125 [0.050, 0.225] | 0.775 | +0.050 (*p* = 0.727) |
| `B_High` (100%+1.15×) | **0.700** [0.600, 0.800] | 0.70 | 0.20 | 0.90 | 1.00 | 0.775 [0.675, 0.875] | 0.075 [0.000, 0.175] | 0.700 | +0.075 (*p* = 0.508) |
| `T_Low` (50%) | **0.750** [0.600, 0.875] | 0.80 | 0.80 | 0.60 | 0.80 | **0.975** [0.925, 1.000] | **0.225** [0.100, 0.350] | 0.650 | +0.025 (*p* = 1.000) |
| `T_Med` (75%) | **0.600** [0.475, 0.725] | 0.70 | 0.80 | 0.80 | 0.10 | **0.975** [0.925, 1.000] | **0.375** [0.250, 0.500] | 0.725 | +0.175 (*p* = 0.167) |
| `T_High` (100%+1.15×) | **0.425** [0.300, 0.550] | 0.20 | 0.80 | 0.60 | 0.10 | **0.575** [0.475, 0.700] | 0.150 [0.050, 0.275] | 0.550 | **+0.350 (*p* = 0.0094)** |

### Hypothesis Tests (RQ1, RQ2, and Failure-Stage Mechanism)
- **RQ1 (Matched `Background − Target` Task Success Gaps)**:
  - Low (50%): `+0.050` (95% CI `[−0.100, +0.200]`, 7 vs 5 discordant pairs, McNemar *p* = `0.774`)
  - Med (75%): `+0.125` (95% CI `[−0.025, +0.275]`, 12 vs 7 discordant pairs, McNemar *p* = `0.359`)
  - High (100%+1.15×): **`+0.275`** (95% CI `[+0.100, +0.450]`, 20 vs 9 discordant pairs, McNemar *p* = `0.0614`; `Baseline − T_High = +0.350`, *p* = `0.0094`)
- **RQ2 (Severity Interaction: High − Low Difference & Linear Slope)**:
  - **Task Success Interaction `(B_High − T_High) − (B_Low − T_Low)`**: **`+0.225`** (95% CI `[+0.050, +0.400]`, paired bootstrap *p* = **`0.018`**, exact block sign-flip permutation *p* = `0.0905`; 3-level linear slope difference `+0.450`, 95% CI `[+0.100, +0.800]`, *p* = **`0.018`**).
  - **Grasp Success Interaction**: **`+0.325`** (95% CI `[+0.175, +0.450]`, paired bootstrap *p* < **`0.001`**, exact sign-flip *p* = **`0.0068`**).
- **Two-Regime Failure-Stage Mechanism (`Grasp` vs `Grasp-then-Fail Placement`)**:
  - At Low (50%) and Med (75%) target occlusion, `SmolVLA` still grasps the bowl even more reliably than Baseline (`0.975` vs `0.825`, McNemar *p* = `0.031`), yet **post-grasp placement failure (`grasp_then_failed_task`) surges 7.5×** from `0.050` (Baseline) and `0.125` (`B_Med`) to **`0.375`** under `T_Med` (`Baseline − T_Med = −0.325`, exact McNemar *p* = **`0.00235`**; `B_Med − T_Med = −0.250`, McNemar *p* = **`0.0309`**).
  - At High (`T_High`, full + 1.15× boundary occlusion), initial grasping itself collapses (`0.975 → 0.575`; `B_High − T_High = +0.200`, 95% CI `[+0.050, +0.350]`).

---

## 3. Per-Task Heterogeneity & Limitations

1. **Task Heterogeneity (Why Pooled `B_High − T_High` Is +0.275 Rather Than Larger)**:
   - Tasks 0, 2, and 3 follow a clean selective-sensitivity pattern (notably Task 3 drops from `1.00` across all Baseline/Background runs to `0.10` under `T_Med` and `T_High`, and Task 0 drops from `0.70` across all Baseline/Background runs to `0.20` under `T_High`).
   - Conversely, on **Task 1** (`"pick up the black bowl next to the ramekin and place it on the plate"`), target masking increased success (`0.60 → 0.80`) while background masking lowered success (`0.60 → 0.50 → 0.40 → 0.20`) despite `0 px` distractor overlap and `10/10` clean wrist backgrounds. Visual inspection indicates that on Task 1, uniform `table_fill` patches over left foreground tabletop regions alter edge/tabletop spatial landmarks referenced next to the ramekin/plate, whereas masking the far-left bowl-plate cluster reduces visual distraction during approach.
2. **Scope Limitations for Paper Discussion**:
   - Evaluation covers a single pretrained VLA architecture (`SmolVLA`) on 4 tasks of `LIBERO-Spatial` (`N = 40` paired blocks, 10 per task).
   - Static initial-frame external masks (`static_initial`) intentionally isolate initial visual localization robustness while `wrist_tracking=true` handles dynamic close-up feedback; once the bowl moves post-grasp, placement failure under `T_Low`/`T_Med` reflects loss of destination visual reference plus partial initial-location memory.
   - Mild tabletop-edge soft leakage occurred in `12/40` `B_High` external squares (e.g., max `10–12 px` on Tasks 2–3 and `326–559 px` on Tasks 0–1) only when ~110 px boxes exceeded open tabletop margins, while distractor overlap remained `0 px` across all `120` runs.
