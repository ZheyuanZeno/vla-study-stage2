# Stage 2 Refined Experimental Environment (`stage2/`)

本目录在保留本机 Stage 1 冻结环境与全部证据完整不变的前提下，搭建并验证论文第 2.1 节与摘要中规划的 **Stage 2 Refined Experimental Study** 实验环境。

## 1. 基础环境与 Stage 1 隔离边界

- **Conda 环境**：`smolvla-libero`（Python 3.10.22，PyTorch 2.7.1+cu126，LeRobot 0.4.4，hf-libero 0.1.3，MuJoCo 3.3.7，robosuite 1.4.0，transformers 4.57.1）
- **GPU / 离线缓存**：RTX 3060 Laptop GPU 6 GB，复用本地离线缓存 `HuggingFaceVLA/smolvla_libero`、`HuggingFaceTB/SmolVLM2-500M-Instruct` 与 `lerobot/libero-assets`，以及 `artifacts/generated_states_v1/libero_spatial_{0..3}`（每任务 0–99 正式候选状态 + 100 保留 Pilot 状态）。
- **不可变边界**：`src/`、`scripts/formal_protocol.py`、`requirements-lock.txt`、`configs/source_versions.json`、`tests/` 及 Stage 1 `artifacts/` 均未改动；`stage2.check_env` 与 `tests_stage2/test_config_and_analysis.py` 均显式校验证明 `execution_code_hash` 与 Stage 1 冻结协议完全一致。

## 2. Stage 1 与 Stage 2 实验能力对照

| 维度 | Stage 1 (`src/`) | Stage 2 (`stage2/`) |
|---|---|---|
| 区域选择 | 手工 `regions*.json`（仅放置盘；扩展仅黑碗） | BDDL + MuJoCo 子树自动解析 `manipulated_object` / `placement_destination` / `both`，支持 `strict_tabletop` 与 `non_task_objects` 背景策略 |
| 遮挡放置 | `centroid_square` | 新增 `min_overlap_square`（2D 积分图精确最小面积搜索，显著降低与相邻物体和机械臂的无意重叠） |
| 遮挡档位 | 25% / 50% / 75% | 25% / 50% / 75% 主档位 + **100%** 独立诊断条件（分析时自动区分 `is_diagnostic`） |
| 背景控制 | 每任务单一背景坐标 | 支持每任务多背景 anchor（`bg_0` / `bg_1` / `bg_2`）及多 anchor 等权均值对比 |
| 相机配置 | 仅外部相机遮挡，腕部保持可见 | 四种模式：`external_only`、`wrist_ablate_pad`（`images[1]=-1.0, img_masks[1]=False`）、`wrist_ablate_gray`（全图 RGB 128）、`dual_camera_mask`（双视角同步遮挡） |
| 时间覆盖 | 静态首帧固定框 | `static_initial`（可选逐步实时覆盖率审计）与 `dynamic_tracking`（逐步重渲染分割动态跟踪） |
| 性能指标 | 任务成功率（280 步） | 任务成功率 + 基于 `robosuite._check_grasp` 与抬升高度（默认 ≥ 0.03 m 且连续 ≥ 3 步）的物理抓取成功率（`grasp_success`）及逐步接触/抬升日志 |
| 随机化范围 | 全局打乱 | 默认 `within_layout`（每个初始状态块内随机化条件顺序），亦兼容 `global` |

## 3. 404 状态几何与多 Anchor 审计摘要

已通过 `stage2.audit` 对 Spatial 0–3 全部 404 个状态（0–99 正式池 + 100 Pilot）完成核验（`configs/stage2/anchors_spatial_0_3.json`、`artifacts/stage2/geometry_audit/summary.json`）：

- 全部 4 个任务在 `25%`、`50%`、`75%` 三个主档位下，不论遮挡目标为黑碗还是放置盘，三个严格桌面背景位点（`bg_0`、`bg_1`、`bg_2`）均 **100% 通过全部可见状态检验**（100/100 或 101/101）。
- 跨任务共同严格桌面位点亦可用至 75% 档位（如 `[390, 470]` 与 `[230, 470]`，最大安全边长 82 px）。
- `min_overlap_square` 显著减少了 75% 遮挡时无意覆盖其他命名物体的状态数：Spatial 0 黑碗由 `54 -> 11`，Spatial 3 黑碗由 `57 -> 8`，Spatial 2 放置盘由 `7 -> 0`。

## 4. 常用命令

```bash
cd /home/zy/vla_study
source scripts/activate_stage2.sh

# 1. 环境、缓存、Stage 1 哈希与双视角对齐检查
python -m stage2.check_env

# 2. 单元测试（Stage 1 + Stage 2）
python -m pytest tests -q
python -m pytest tests_stage2 -q

# 3. 404 状态几何与多 anchor 审计
python -m stage2.audit --tasks 0 1 2 3 --states all --source saved \
  --output artifacts/stage2/geometry_audit \
  --write-anchors configs/stage2/anchors_spatial_0_3.json

# 4. 运行 7 条件 Smoke Pilot（Spatial 0, state 100）
python -m stage2.runner --config configs/stage2/pilot_smoke_spatial0.yaml

# 5. 无模型离线配对与双相机输入核验
python -m stage2.verify --root artifacts/stage2/pilot_smoke_spatial0

# 6. 双指标（任务 + 抓取）配对 Bootstrap 分析与绘图
python -m stage2.analysis \
  --input artifacts/stage2/pilot_smoke_spatial0/results.jsonl \
  --output artifacts/stage2/pilot_smoke_spatial0/analysis \
  --phase smoke
```

其他已就绪模板配置：
- `configs/stage2/pilot_camera_ablation_spatial0.yaml`（4 种相机模式对照，8 条）
- `configs/stage2/pilot_refined_spatial_{0..3}.yaml`（Spatial 0–3 完整 Stage 2 Pilot 模板，每任务 21 条）
