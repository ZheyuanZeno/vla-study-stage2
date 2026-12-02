# SmolVLA + LIBERO-Spatial · Stage 2 Refined Occlusion Robustness

本仓库是针对 II2202 论文 *Evaluating Visual Occlusion Robustness of a Lightweight Vision-Language-Action Model* 第 2.1 节所规划 **Stage 2 Refined Experimental Study** 搭建的独立实验环境与双视角交互式可视化网站。

- **在线可视化页面（GitHub Pages）**：<https://zheyuanzeno.github.io/vla-study-stage2/>
- **本地离线查看**：直接在浏览器打开 [`docs/index.html`](docs/index.html)（已内置 `docs/data/cases.js`，无需启动服务器或联网即可播放全部分组双视角录像）。
- **Stage 1 原始仓库**：<https://github.com/ZheyuanZeno/vla-study>

---

## Stage 2 实验改进要点

1. **双目标自动解析与最小重叠遮挡（`min_overlap_square`）**：直接从任务 BDDL 解析 `(On <manipulated_object> <placement_destination>)` 与 MuJoCo 刚体子树，利用二维积分图搜索在保证目标覆盖率的同时最小化对其他物体和机械臂的无意遮挡。
2. **主档位 + 100% 诊断分离**：保留 25% / 50% / 75% 主遮挡档位，新增 100% 初始外接覆盖作为独立诊断条件（`is_diagnostic: true`）。
3. **多位置严格桌面背景对照**：经 Spatial 0–3 全部 404 个状态审计，为每项任务自动选定 3 个互不重叠的严格桌面锚点（`bg_0`、`bg_1`、`bg_2`）。
4. **四模式腕部相机与双视角遮挡**：支持 `external_only`、`wrist_ablate_pad`（SmolVLA 原生 `empty_cameras` 规范 `images[1]=-1.0, img_masks[1]=False`）、`wrist_ablate_gray`（全图 RGB 128）以及 `dual_camera_mask`。
5. **动态实时跟踪与覆盖率审计**：支持逐帧重渲染分割动态跟踪目标（`dynamic_tracking`）与静态框实时覆盖率监控。
6. **双指标评估**：在 280 步任务谓词外，结合 `robosuite._check_grasp` 与抬升高度（默认 ≥ 0.03 m 且连续 ≥ 3 步）记录物理抓取成功率 `grasp_success` 及逐帧接触/抬升遥测。

---

## 目录结构

```text
vla_study_stage2/
├── stage2/
│   ├── masking/          # BDDL/子树语义分割、二维积分图最小重叠算法、双视角 hook
│   ├── metrics/          # GraspTracker 物理抓取接触与抬升遥测
│   ├── io/               # 状态池校验与原子 JSON 存储
│   ├── config.py         # 配置校验、within_layout 随机化与代码指纹
│   ├── audit.py          # 404 状态几何重叠与多背景锚点审计
│   ├── runner.py         # 实机闭环 rollout 执行器
│   ├── verify.py         # 无模型离线配对/双相机输入/抓取遥测核验器
│   ├── analysis.py       # 双指标（任务+抓取）多 anchor 配对 Bootstrap 分析
│   ├── check_env.py      # 依赖、CUDA、离线缓存与双视角对齐检查
│   └── export_site.py    # 导出双视角 H.264 录像与静态网页数据
├── configs/stage2/       # 锚点配置、16 条件最小验证与四任务 Pilot 模板
├── tests/                # Stage 2 单元测试套件
├── docs/                 # 交互式可视化网页（GitHub Pages / 本地直开）
├── scripts/activate.sh   # Conda 环境与离线缓存激活脚本
├── environment.yml
├── constraints.txt
└── requirements-lock.txt
```

---

## 本地运行与复现命令

```bash
source scripts/activate.sh

# 1. 环境、CUDA、离线缓存与双视角对齐校验
python -m stage2.check_env

# 2. 单元测试
python -m pytest tests -q

# 3. 运行 16 条件分最小验证套件（Spatial 0, state 100）
python -m stage2.runner --config configs/stage2/minimal_verification_spatial0.yaml
python -m stage2.verify --root artifacts/minimal_verification_v1
python -m stage2.analysis \
  --input artifacts/minimal_verification_v1/results.jsonl \
  --output artifacts/minimal_verification_v1/analysis \
  --phase pilot

# 4. 重新导出网页素材与数据
python -m stage2.export_site
```
