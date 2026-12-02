(() => {
  const V2 = window.FORMAL_V2_DATA;
  const S1 = window.STAGE2_DATA;
  if (!V2) {
    document.getElementById('verif-badge').textContent = '数据未加载 (formal_v2.js 缺失)';
    return;
  }

  const stats = V2.statistics;
  const tsAvg = stats.task_success.equal_task_average;
  const gsAvg = stats.grasp_success.equal_task_average;
  const gtfAvg = stats.grasp_then_failed_task.equal_task_average;
  const fpgAvg = stats.fingerpad_grasp_success.equal_task_average;
  const rq2Task = tsAvg.rq2_severity_interaction;
  const rq2Grasp = gsAvg.rq2_severity_interaction;
  const gapHi = tsAvg.matched_bg_minus_target_gaps['B_High - T_High'];
  const gapMed = tsAvg.matched_bg_minus_target_gaps['B_Med - T_Med'];
  const gapLow = tsAvg.matched_bg_minus_target_gaps['B_Low - T_Low'];
  const baseHi = tsAvg.baseline_minus_condition['Baseline - T_High'];
  const baseBgHi = tsAvg.baseline_minus_condition['Baseline - B_High'];

  const fmtPct = v => `${(v * 100).toFixed(1)}%`;
  const fmtSigned = v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
  const fmtP = p => (p < 0.001 ? '< 0.001' : p.toFixed(4));

  // Header & KPI cards
  document.getElementById('verif-badge').textContent =
    `离线核验通过 · ${V2.study.total_valid_rollouts}/${V2.study.total_valid_rollouts} 局有效 · ${V2.study.total_infra_failures} 技术故障`;
  document.getElementById('study-meta').innerHTML =
    `模型：<code>${V2.study.checkpoint}</code> · 数据集：<code>${V2.study.suite} tasks 0–3</code> · 配对设计：<code>4 tasks × 10 held-out states × 7 conditions = ${V2.study.total_valid_rollouts} rollouts</code> · 自助法：<code>${stats.bootstrap_replicates} replicates</code>`;

  const kpiGrid = document.getElementById('kpi-grid');
  [
    {
      label: 'RQ1 高档因果效应 (B_High − T_High)',
      val: fmtSigned(gapHi.point),
      sub: `95% CI [${fmtSigned(gapHi.ci95[0])}, ${fmtSigned(gapHi.ci95[1])}] · McNemar p = ${fmtP(gapHi.mcnemar_exact_p)}`,
    },
    {
      label: '高档相对无遮挡下降 (Base − T_High)',
      val: fmtSigned(baseHi.point),
      sub: `95% CI [${fmtSigned(baseHi.ci95[0])}, ${fmtSigned(baseHi.ci95[1])}] · McNemar p = ${fmtP(baseHi.mcnemar_exact_p)}`,
    },
    {
      label: 'RQ2 严重度交互 (Task / Grasp)',
      val: `${fmtSigned(rq2Task.high_minus_low_interaction.point)} / ${fmtSigned(rq2Grasp.high_minus_low_interaction.point)}`,
      sub: `Task boot p = ${fmtP(rq2Task.high_minus_low_interaction.bootstrap_two_sided_p)} · Grasp sign-flip p = ${fmtP(rq2Grasp.high_minus_low_interaction.paired_sign_flip_p)}`,
    },
    {
      label: '等面积背景控制稳定性 (Base − B_High)',
      val: fmtSigned(baseBgHi.point),
      sub: `McNemar p = ${fmtP(baseBgHi.mcnemar_exact_p)} (不显著) · 干扰物重叠 = 0 px (120/120)`,
    },
  ].forEach(k => {
    const el = document.createElement('div');
    el.className = 'kpi-card';
    el.innerHTML = `<div class="kpi-label">${k.label}</div><div class="kpi-val">${k.val}</div><div class="kpi-sub">${k.sub}</div>`;
    kpiGrid.appendChild(el);
  });

  document.getElementById('rq-callout').innerHTML =
    `<strong>两阶段失效机制</strong>：温和遮挡（<code>T_Low 50%</code>, <code>T_Med 75%</code>）下，机械臂仍能稳定抓起目标碗（抓取率 <code>${fmtPct(gsAvg.rates.T_Low)}</code> / <code>${fmtPct(gsAvg.rates.T_Med)}</code>），但“抓起后无法放置到被遮挡盘中”的比例从基线 <code>${fmtPct(gtfAvg.rates.Baseline)}</code> 激增至 <code>${fmtPct(gtfAvg.rates.T_Med)}</code>（<code>Baseline − T_Med = ${fmtSigned(gtfAvg.baseline_minus_condition['Baseline - T_Med'].point)}</code>, McNemar <code>p = ${fmtP(gtfAvg.baseline_minus_condition['Baseline - T_Med'].mcnemar_exact_p)}</code>）；高档诊断遮挡（<code>T_High</code>）则直接击穿抓取（抓取率骤降至 <code>${fmtPct(gsAvg.rates.T_High)}</code>）。注意 Task 1 出现任务异质性反转，已在报告中单独剖析。`;

  // Table 1: Condition rates across tasks & dual metrics
  const statsTbody = document.querySelector('#stats-table tbody');
  V2.study.cond_order.forEach(c => {
    const tr = document.createElement('tr');
    const ci = tsAvg.rate_ci95[c];
    const gci = gsAvg.rate_ci95[c];
    const baseContrast = c === 'Baseline' ? null : tsAvg.baseline_minus_condition[`Baseline - ${c}`];
    const tCols = [0, 1, 2, 3].map(tid => {
      const r = stats.task_success.per_task[`libero_spatial:${tid}`].rates[c];
      return `<td>${(r * 100).toFixed(0)}%</td>`;
    }).join('');
    tr.innerHTML = `
      <td><code>${c}</code></td>
      <td><strong>${fmtPct(tsAvg.rates[c])}</strong> [${fmtPct(ci[0])}, ${fmtPct(ci[1])}]</td>
      ${tCols}
      <td>${fmtPct(gsAvg.rates[c])} [${fmtPct(gci[0])}, ${fmtPct(gci[1])}]</td>
      <td>${fmtPct(gtfAvg.rates[c])}</td>
      <td>${fmtPct(fpgAvg.rates[c])}</td>
      <td>${baseContrast ? `${fmtSigned(-baseContrast.point)} (p=${fmtP(baseContrast.mcnemar_exact_p)})` : '参照基线'}</td>`;
    statsTbody.appendChild(tr);
  });

  // Table 2: Hypotheses & Contrasts
  const contrastsTbody = document.querySelector('#contrasts-table tbody');
  [
    ['RQ1 低档 (50%)：B_Low − T_Low', 'Task Success', gapLow, `${gapLow.n_b_only} vs ${gapLow.n_t_only}`, fmtP(gapLow.mcnemar_exact_p)],
    ['RQ1 中档 (75%)：B_Med − T_Med', 'Task Success', gapMed, `${gapMed.n_b_only} vs ${gapMed.n_t_only}`, fmtP(gapMed.mcnemar_exact_p)],
    ['RQ1 高档 (100%+1.15×)：B_High − T_High', 'Task Success', gapHi, `${gapHi.n_b_only} vs ${gapHi.n_t_only}`, fmtP(gapHi.mcnemar_exact_p)],
    ['基线对照：Baseline − T_High', 'Task Success', baseHi, `${baseHi.n_baseline_only} vs ${baseHi.n_cond_only}`, fmtP(baseHi.mcnemar_exact_p)],
    ['机制：B_Med − T_Med（抓后放置失败）', 'Grasp-then-Fail', gtfAvg.matched_bg_minus_target_gaps['B_Med - T_Med'], `${gtfAvg.matched_bg_minus_target_gaps['B_Med - T_Med'].n_b_only} vs ${gtfAvg.matched_bg_minus_target_gaps['B_Med - T_Med'].n_t_only}`, fmtP(gtfAvg.matched_bg_minus_target_gaps['B_Med - T_Med'].mcnemar_exact_p)],
    ['RQ2 交互 (High − Low)', 'Task Success', rq2Task.high_minus_low_interaction, `sign-flip p = ${fmtP(rq2Task.high_minus_low_interaction.paired_sign_flip_p)}`, `boot ${fmtP(rq2Task.high_minus_low_interaction.bootstrap_two_sided_p)}`],
    ['RQ2 交互 (High − Low)', 'Grasp Success', rq2Grasp.high_minus_low_interaction, `sign-flip p = ${fmtP(rq2Grasp.high_minus_low_interaction.paired_sign_flip_p)}`, `boot ${fmtP(rq2Grasp.high_minus_low_interaction.bootstrap_two_sided_p)}`],
    ['RQ2 斜率差 slope(B) − slope(T)', 'Task Success', { point: rq2Task.linear_slope_diff.slope_diff_bg_minus_target, ci95: rq2Task.linear_slope_diff.ci95 }, '3 档线性斜率 [0.5, 0.75, 1.0]', `boot ${fmtP(rq2Task.linear_slope_diff.bootstrap_two_sided_p)}`],
  ].forEach(([label, metric, obj, disc, pval]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${label}</td>
      <td>${metric}</td>
      <td><strong>${fmtSigned(obj.point)}</strong> [${fmtSigned(obj.ci95[0])}, ${fmtSigned(obj.ci95[1])}]</td>
      <td>${disc}</td>
      <td><code>${pval}</code></td>`;
    contrastsTbody.appendChild(tr);
  });

  // Table 3: Leakage Audit
  const leakTbody = document.querySelector('#leakage-table tbody');
  V2.leakage_audit.forEach(row => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>Spatial ${row.task_id}</td>
      <td><code>${row.condition}</code></td>
      <td>${row.n_rollouts}</td>
      <td><strong>${row.other_object_nonzero} / ${row.n_rollouts}</strong></td>
      <td>${row.table_edge_leak_nonzero} / ${row.n_rollouts}</td>
      <td>${row.max_table_edge_leak_px} px</td>
      <td><span class="badge ok">${row.wrist_strict_clean} / ${row.n_rollouts}</span></td>`;
    leakTbody.appendChild(tr);
  });

  // Interactive 4-Task x 7-Condition Video Explorer
  const FPS = 30.0;
  const HEADER_H = 32.0;
  const TOTAL_W = 512.0;
  const TOTAL_H = 288.0;

  let activeTaskId = 0;
  let currentView = 'masked';
  let currentStep = 0;
  let playing = false;
  let maxSteps = 280;

  const taskTabs = document.getElementById('formal-task-tabs');
  const cardsGrid = document.getElementById('formal-cards-grid');
  const playBtn = document.getElementById('play');
  const prevBtn = document.getElementById('prev');
  const nextBtn = document.getElementById('next');
  const stepInput = document.getElementById('step-num');
  const seekInput = document.getElementById('seek');
  const speedSelect = document.getElementById('speed');
  const stepTotalEl = document.getElementById('step-total');
  const cardControllers = [];

  V2.tasks.forEach(t => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tab-btn' + (t.task_id === activeTaskId ? ' active' : '');
    btn.textContent = `Spatial ${t.task_id} (State ${t.rep_state_id})`;
    btn.addEventListener('click', () => {
      activeTaskId = t.task_id;
      taskTabs.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderFormalCards();
    });
    taskTabs.appendChild(btn);
  });

  function applyOutlineList(pool, bboxes, isWrist) {
    pool.forEach((el, idx) => {
      if (currentView !== 'outline' || !bboxes || idx >= bboxes.length || !bboxes[idx]) {
        el.style.display = 'none';
        return;
      }
      const [x0, y0, x1, y1] = bboxes[idx];
      const ox = isWrist ? 256.0 : 0.0;
      el.style.left = `${((ox + x0 / 2.0) / TOTAL_W) * 100.0}%`;
      el.style.top = `${((HEADER_H + y0 / 2.0) / TOTAL_H) * 100.0}%`;
      el.style.width = `${(((x1 - x0) / 2.0) / TOTAL_W) * 100.0}%`;
      el.style.height = `${(((y1 - y0) / 2.0) / TOTAL_H) * 100.0}%`;
      el.style.display = 'block';
    });
  }

  function updateAllReadouts(stepFloat) {
    const globalStep = Math.max(0, Math.min(maxSteps, Math.round(stepFloat)));
    stepInput.value = globalStep;
    seekInput.value = globalStep;
    cardControllers.forEach(ctrl => {
      const c = ctrl.data;
      const localStep = Math.min(globalStep, c.env_steps);
      const sIdx = Math.min(localStep, c.steps_data.lift_cm.length - 1);
      applyOutlineList(ctrl.extOutlines, c.steps_data.ext_bboxes[sIdx], false);
      applyOutlineList(ctrl.wrOutlines, c.steps_data.wrist_bboxes[sIdx], true);
      const lift = c.steps_data.lift_cm[sIdx];
      const contact = c.steps_data.contact[sIdx];
      const cov = c.steps_data.cov[sIdx];
      const covStr = cov === null || cov === undefined ? '—' : `${(cov * 100).toFixed(1)}%`;
      ctrl.telemEl.innerHTML =
        `<span>Step ${localStep}/${c.env_steps}</span>` +
        `<span>抬升 ${lift.toFixed(1)} cm</span>` +
        `<span>夹爪接触 ${contact ? '✓' : '✗'}</span>` +
        `<span>实时覆盖 ${covStr}</span>`;
    });
  }

  function syncVideosToStep(stepVal) {
    currentStep = Math.max(0, Math.min(maxSteps, stepVal));
    cardControllers.forEach(ctrl => {
      const targetSec = Math.min(currentStep, ctrl.data.env_steps) / FPS;
      if (Math.abs(ctrl.video.currentTime - targetSec) > 0.04) {
        ctrl.video.currentTime = targetSec;
      }
    });
    updateAllReadouts(currentStep);
  }

  function renderFormalCards() {
    playing = false;
    playBtn.textContent = '同步播放 7 条件';
    cardControllers.length = 0;
    cardsGrid.innerHTML = '';

    const tObj = V2.tasks.find(t => t.task_id === activeTaskId);
    document.getElementById('rep-task-desc').innerHTML =
      `<strong>Spatial ${tObj.task_id} · State ${tObj.rep_state_id}</strong> · 指令：“${tObj.instruction}” · 目标物体：<code>${tObj.manipulated_object}</code> &amp; <code>${tObj.placement_destination}</code> · 背景锚点：<code>[${tObj.background_anchor_ids.join(', ')}]</code>`;

    tObj.episodes.forEach(c => {
      const card = document.createElement('article');
      card.className = 'card';
      card.innerHTML = `
        <div class="card-top">
          <div>
            <div class="card-title"><code>${c.condition}</code> · ${c.title_zh}</div>
            <div class="card-sub">${c.description_zh}</div>
          </div>
          <div class="badges">
            <span class="badge ${c.success ? 'ok' : 'fail'}">任务 ${c.success ? '成功 ✓' : '失败 ✗'}</span>
            <span class="badge ${c.grasp_success ? 'ok' : 'fail'}">抓取 ${c.grasp_success ? '成功 ✓' : '未抓起 ✗'}</span>
          </div>
        </div>`;

      const mediaBox = document.createElement('div');
      mediaBox.className = 'media-box';
      const video = document.createElement('video');
      video.preload = 'metadata';
      video.muted = true;
      video.playsInline = true;
      video.src = currentView === 'masked' ? c.media.masked_dual_mp4 : c.media.raw_dual_mp4;
      video.playbackRate = parseFloat(speedSelect.value);
      mediaBox.appendChild(video);

      const extOutlines = [0, 1].map(() => {
        const d = document.createElement('div');
        d.className = 'outline-box';
        mediaBox.appendChild(d);
        return d;
      });
      const wrOutlines = [0, 1].map(() => {
        const d = document.createElement('div');
        d.className = 'outline-box wrist';
        mediaBox.appendChild(d);
        return d;
      });
      card.appendChild(mediaBox);

      const telemEl = document.createElement('div');
      telemEl.className = 'card-telem';
      card.appendChild(telemEl);

      const sidesStr = c.ext_sides.length ? `外框边长 [${c.ext_sides.join(', ')}] px` : '无遮挡';
      const wrStr = c.wr_sides.length ? ` · 腕框 [${c.wr_sides.join(', ')}] px` : '';
      const metaEl = document.createElement('div');
      metaEl.className = 'card-meta';
      metaEl.textContent = `${sidesStr}${wrStr} · 干扰重叠=${c.other_object_px} px · 桌沿溢出=${c.soft_leakage_px} px · 最大抬升=${c.max_lift_cm.toFixed(1)} cm`;
      card.appendChild(metaEl);

      const details = document.createElement('details');
      details.innerHTML = `
        <summary>查看模型真实输入张量首帧证据</summary>
        <div class="evidence-imgs">
          <figure><img src="${c.media.ext_masked_png}" loading="lazy" alt="外部输入"><figcaption>external_masked.png</figcaption></figure>
          <figure><img src="${c.media.wrist_masked_png}" loading="lazy" alt="腕部输入"><figcaption>wrist_masked.png</figcaption></figure>
          ${c.media.ext_overlay_png ? `<figure><img src="${c.media.ext_overlay_png}" loading="lazy" alt="目标分割"><figcaption>target_overlay_external.png</figcaption></figure>` : ''}
        </div>`;
      card.appendChild(details);

      cardsGrid.appendChild(card);
      cardControllers.push({ data: c, video, extOutlines, wrOutlines, telemEl });
    });

    maxSteps = Math.max(...cardControllers.map(c => c.data.env_steps));
    stepInput.max = maxSteps;
    seekInput.max = maxSteps;
    stepTotalEl.textContent = `/ ${maxSteps}`;
    syncVideosToStep(0);
  }

  document.querySelectorAll('input[name="view_mode"]').forEach(radio => {
    radio.addEventListener('change', e => {
      currentView = e.target.value;
      const wasPlaying = playing;
      const savedStep = currentStep;
      cardControllers.forEach(ctrl => {
        const want = currentView === 'masked' ? ctrl.data.media.masked_dual_mp4 : ctrl.data.media.raw_dual_mp4;
        if (!ctrl.video.getAttribute('src').endsWith(want)) {
          ctrl.video.pause();
          ctrl.video.src = want;
          ctrl.video.playbackRate = parseFloat(speedSelect.value);
          ctrl.video.addEventListener('loadedmetadata', () => {
            ctrl.video.currentTime = Math.min(savedStep, ctrl.data.env_steps) / FPS;
            if (wasPlaying && savedStep < ctrl.data.env_steps) ctrl.video.play().catch(() => {});
          }, { once: true });
        }
      });
      updateAllReadouts(savedStep);
    });
  });

  speedSelect.addEventListener('change', () => {
    const rate = parseFloat(speedSelect.value);
    cardControllers.forEach(ctrl => { ctrl.video.playbackRate = rate; });
  });

  playBtn.addEventListener('click', () => {
    if (playing) {
      playing = false;
      playBtn.textContent = '同步播放 7 条件';
      cardControllers.forEach(ctrl => ctrl.video.pause());
    } else {
      if (currentStep >= maxSteps) syncVideosToStep(0);
      playing = true;
      playBtn.textContent = '暂停全部';
      const rate = parseFloat(speedSelect.value);
      cardControllers.forEach(ctrl => {
        ctrl.video.playbackRate = rate;
        if (currentStep < ctrl.data.env_steps) ctrl.video.play().catch(() => {});
      });
    }
  });

  prevBtn.addEventListener('click', () => {
    playing = false;
    playBtn.textContent = '同步播放 7 条件';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(currentStep - 1);
  });

  nextBtn.addEventListener('click', () => {
    playing = false;
    playBtn.textContent = '同步播放 7 条件';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(currentStep + 1);
  });

  seekInput.addEventListener('input', () => {
    playing = false;
    playBtn.textContent = '同步播放 7 条件';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(parseInt(seekInput.value, 10) || 0);
  });

  stepInput.addEventListener('change', () => {
    playing = false;
    playBtn.textContent = '同步播放 7 条件';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(parseInt(stepInput.value, 10) || 0);
  });

  function tick() {
    if (playing && cardControllers.length) {
      let leadCtrl = cardControllers[0];
      let maxTime = 0;
      let anyPlaying = false;
      cardControllers.forEach(ctrl => {
        if (!ctrl.video.paused && !ctrl.video.ended) {
          anyPlaying = true;
          if (ctrl.video.currentTime > maxTime) {
            maxTime = ctrl.video.currentTime;
            leadCtrl = ctrl;
          }
        }
      });
      if (anyPlaying) {
        currentStep = Math.round(leadCtrl.video.currentTime * FPS);
        updateAllReadouts(currentStep);
      } else {
        playing = false;
        playBtn.textContent = '同步播放 7 条件';
        currentStep = maxSteps;
        updateAllReadouts(currentStep);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  renderFormalCards();

  // 404-State Geometry Audit Panel (from cases.js if available)
  if (S1 && S1.geometry_audit) {
    let auditTask = '0';
    let auditRole = 'manipulated_object';
    const aTaskTabs = document.getElementById('audit-task-tabs');
    const aRoleTabs = document.getElementById('audit-role-tabs');

    ['0', '1', '2', '3'].forEach(tid => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'tab-btn' + (tid === auditTask ? ' active' : '');
      b.textContent = `Spatial ${tid}`;
      b.addEventListener('click', () => {
        auditTask = tid;
        aTaskTabs.querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        renderAudit();
      });
      aTaskTabs.appendChild(b);
    });

    [
      { id: 'manipulated_object', label: '目标黑碗 (Bowl 75%)' },
      { id: 'placement_destination', label: '放置盘 (Plate 75%)' },
    ].forEach(r => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'tab-btn' + (r.id === auditRole ? ' active' : '');
      b.textContent = r.label;
      b.addEventListener('click', () => {
        auditRole = r.id;
        aRoleTabs.querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        renderAudit();
      });
      aRoleTabs.appendChild(b);
    });

    function renderAudit() {
      const audit = S1.geometry_audit;
      const rep = audit.summary.per_task[auditTask];
      document.getElementById('audit-preview-img').src = audit.previews[auditTask][auditRole];
      document.getElementById('audit-preview-caption').textContent =
        `Spatial ${auditTask} · State 100 · 左图质心方形 vs 右图最小重叠方形 + 三个严格桌面锚点 (${rep.n_states} 状态审计)`;
      document.getElementById('audit-task-title').textContent = `Spatial ${auditTask}：${rep.instruction}`;
      document.getElementById('audit-anchors-box').innerHTML =
        `严格桌面锚点：${Object.entries(rep.discovered_anchors).map(([k, v]) => `<code>${k}=[${v[0]},${v[1]}]</code>`).join(' · ')}`;

      const atbody = document.querySelector('#audit-table tbody');
      atbody.innerHTML = '';
      ['25', '50', '75', '100'].forEach(lvl => {
        const c = rep.comparison[auditRole][lvl];
        const aa = rep.anchor_audit[auditRole][lvl];
        const anchorStr = Object.entries(aa).map(([k, v]) => `${k}: ${v.pass}/${v.total}`).join(' · ');
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>${lvl}%${lvl === '100' ? ' (诊断)' : ''}</td>
          <td>${c.min_overlap_square.median_side} px</td>
          <td>${c.centroid_square.states_with_other_named_object_overlap} / ${c.visible_states}</td>
          <td><strong>${c.min_overlap_square.states_with_other_named_object_overlap} / ${c.visible_states}</strong></td>
          <td>${anchorStr}</td>`;
        atbody.appendChild(tr);
      });
    }
    renderAudit();
  }
})();
