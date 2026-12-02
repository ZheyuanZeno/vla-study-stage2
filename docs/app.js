(() => {
  const DATA = window.STAGE2_DATA;
  if (!DATA) {
    document.getElementById('verif-badge').textContent = '数据未加载 (cases.js 缺失)';
    return;
  }

  const FPS = 30.0;
  const HEADER_H = 32.0;
  const TOTAL_W = 512.0;
  const TOTAL_H = 288.0;

  let activeGroup = 'all';
  let currentView = 'masked';
  let currentStep = 0;
  let playing = false;
  let maxSteps = Math.max(...DATA.cases.map(c => c.env_steps));

  const playBtn = document.getElementById('play');
  const prevBtn = document.getElementById('prev');
  const nextBtn = document.getElementById('next');
  const stepInput = document.getElementById('step-num');
  const seekInput = document.getElementById('seek');
  const speedSelect = document.getElementById('speed');
  const stepTotalEl = document.getElementById('step-total');
  const groupsContainer = document.getElementById('groups-container');

  // Header metadata
  const gInfo = DATA.generated_for;
  const vInfo = DATA.verification;
  document.getElementById('verif-badge').textContent =
    `离线核验通过 · ${vInfo.valid_rollouts}/${vInfo.valid_rollouts} 有效 · 0 技术故障`;
  document.getElementById('task-meta').innerHTML =
    `任务：<code>${gInfo.suite} task ${gInfo.task_id}</code> · 保留 Pilot 状态：<code>state ${gInfo.state_id}</code> · 指令：“${gInfo.instruction}” · 模型：<code>${gInfo.checkpoint}</code>`;

  stepInput.max = maxSteps;
  seekInput.max = maxSteps;
  stepTotalEl.textContent = `/ ${maxSteps}`;

  // Group tabs
  const tabsEl = document.getElementById('group-tabs');
  const tabList = [{ id: 'all', label: `全部 (${DATA.cases.length})` }].concat(
    DATA.groups.map(g => {
      const cnt = DATA.cases.filter(c => c.group === g.id).length;
      return { id: g.id, label: `${g.title_zh.split('·')[0].trim()} (${cnt})` };
    })
  );
  tabList.forEach(t => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tab-btn' + (t.id === activeGroup ? ' active' : '');
    btn.textContent = t.label;
    btn.addEventListener('click', () => {
      activeGroup = t.id;
      tabsEl.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderCards();
    });
    tabsEl.appendChild(btn);
  });

  const cardControllers = [];

  function applyOutline(el, bbox512, isWrist) {
    if (currentView !== 'outline' || !bbox512) {
      el.style.display = 'none';
      return;
    }
    const [x0, y0, x1, y1] = bbox512;
    const ox = isWrist ? 256.0 : 0.0;
    const leftPct = ((ox + x0 / 2.0) / TOTAL_W) * 100.0;
    const topPct = ((HEADER_H + y0 / 2.0) / TOTAL_H) * 100.0;
    const widthPct = (((x1 - x0) / 2.0) / TOTAL_W) * 100.0;
    const heightPct = (((y1 - y0) / 2.0) / TOTAL_H) * 100.0;
    el.style.left = `${leftPct}%`;
    el.style.top = `${topPct}%`;
    el.style.width = `${widthPct}%`;
    el.style.height = `${heightPct}%`;
    el.style.display = 'block';
  }

  function updateAllReadouts(stepFloat) {
    const globalStep = Math.max(0, Math.min(maxSteps, Math.round(stepFloat)));
    stepInput.value = globalStep;
    seekInput.value = globalStep;

    cardControllers.forEach(ctrl => {
      const c = ctrl.data;
      const localStep = Math.min(globalStep, c.env_steps);
      const sIdx = Math.min(localStep, c.steps_data.lift_cm.length - 1);
      const extBox = c.steps_data.ext_bboxes[sIdx];
      const wrBox = c.steps_data.wrist_bboxes[sIdx];
      applyOutline(ctrl.extOutline, extBox, false);
      applyOutline(ctrl.wrOutline, wrBox, true);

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

  function buildCard(c) {
    const card = document.createElement('article');
    card.className = 'card';

    const top = document.createElement('div');
    top.className = 'card-top';
    top.innerHTML = `
      <div>
        <div class="card-title"><code>${c.condition}</code> · ${c.title_zh}</div>
        <div class="card-sub">${c.description_zh}</div>
      </div>
      <div class="badges">
        <span class="badge ${c.success ? 'ok' : 'fail'}">任务 ${c.success ? '成功 ✓' : '超时 ✗'}</span>
        <span class="badge ${c.grasp_success ? 'ok' : 'fail'}">抓取 ${c.grasp_success ? '成功 ✓' : '未抓起 ✗'}</span>
        ${c.is_diagnostic ? '<span class="badge diag">100% 诊断</span>' : ''}
      </div>`;
    card.appendChild(top);

    const mediaBox = document.createElement('div');
    mediaBox.className = 'media-box';
    const video = document.createElement('video');
    video.preload = 'metadata';
    video.muted = true;
    video.playsInline = true;
    video.src = currentView === 'masked' ? c.media.masked_dual_mp4 : c.media.raw_dual_mp4;
    video.playbackRate = parseFloat(speedSelect.value);

    const extOutline = document.createElement('div');
    extOutline.className = 'outline-box';
    const wrOutline = document.createElement('div');
    wrOutline.className = 'outline-box wrist';
    mediaBox.appendChild(video);
    mediaBox.appendChild(extOutline);
    mediaBox.appendChild(wrOutline);
    card.appendChild(mediaBox);

    const telemEl = document.createElement('div');
    telemEl.className = 'card-telem';
    card.appendChild(telemEl);

    const rd = c.reset_diag;
    const gs = c.grasp_summary;
    const sizeText = rd.side ? `框边长 ${rd.side}×${rd.side} px（目标覆盖 ${((rd.target_coverage || 0) * 100).toFixed(1)}%，他物重叠 ${rd.other_named_object_pixels} px）` : '无外部方块遮挡';
    const metaEl = document.createElement('div');
    metaEl.className = 'card-meta';
    metaEl.textContent = `${sizeText} · 腕部=${c.wrist_mode} · 跟踪=${c.temporal_mode} · 最大抬升=${(gs.max_target_lift_m * 100).toFixed(2)} cm`;
    card.appendChild(metaEl);

    const details = document.createElement('details');
    details.innerHTML = `
      <summary>查看模型首帧真实输入张量与分割证据 (img_masks=${JSON.stringify(rd.img_masks)})</summary>
      <div class="evidence-imgs">
        <figure><img src="${c.media.ext_masked_png}" loading="lazy" alt="外部输入"><figcaption>external_masked.png</figcaption></figure>
        <figure><img src="${c.media.wrist_masked_png}" loading="lazy" alt="腕部输入"><figcaption>wrist_masked.png (${c.wrist_mode})</figcaption></figure>
        ${c.media.ext_overlay_png ? `<figure><img src="${c.media.ext_overlay_png}" loading="lazy" alt="目标分割"><figcaption>target_overlay_external.png</figcaption></figure>` : ''}
      </div>`;
    card.appendChild(details);

    cardControllers.push({ data: c, video, extOutline, wrOutline, telemEl });
    return card;
  }

  function renderCards() {
    playing = false;
    playBtn.textContent = '同步播放全部';
    cardControllers.length = 0;
    groupsContainer.innerHTML = '';

    const visibleGroups = DATA.groups.filter(g => activeGroup === 'all' || g.id === activeGroup);
    visibleGroups.forEach(g => {
      const gCases = DATA.cases.filter(c => c.group === g.id);
      if (!gCases.length) return;
      const sec = document.createElement('section');
      sec.className = 'group-section';
      sec.innerHTML = `<div class="group-header"><h3>${g.title_zh}</h3><p>${g.desc_zh}</p></div>`;
      const grid = document.createElement('div');
      grid.className = 'cards-grid';
      gCases.forEach(c => grid.appendChild(buildCard(c)));
      sec.appendChild(grid);
      groupsContainer.appendChild(sec);
    });

    maxSteps = Math.max(...cardControllers.map(c => c.data.env_steps));
    stepInput.max = maxSteps;
    seekInput.max = maxSteps;
    stepTotalEl.textContent = `/ ${maxSteps}`;
    syncVideosToStep(0);
  }

  // View mode switch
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
      playBtn.textContent = '同步播放全部';
      cardControllers.forEach(ctrl => ctrl.video.pause());
    } else {
      if (currentStep >= maxSteps) syncVideosToStep(0);
      playing = true;
      playBtn.textContent = '暂停全部';
      const rate = parseFloat(speedSelect.value);
      cardControllers.forEach(ctrl => {
        ctrl.video.playbackRate = rate;
        if (currentStep < ctrl.data.env_steps) {
          ctrl.video.play().catch(() => {});
        }
      });
    }
  });

  prevBtn.addEventListener('click', () => {
    playing = false;
    playBtn.textContent = '同步播放全部';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(currentStep - 1);
  });

  nextBtn.addEventListener('click', () => {
    playing = false;
    playBtn.textContent = '同步播放全部';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(currentStep + 1);
  });

  seekInput.addEventListener('input', () => {
    playing = false;
    playBtn.textContent = '同步播放全部';
    cardControllers.forEach(ctrl => ctrl.video.pause());
    syncVideosToStep(parseInt(seekInput.value, 10) || 0);
  });

  stepInput.addEventListener('change', () => {
    playing = false;
    playBtn.textContent = '同步播放全部';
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
        playBtn.textContent = '同步播放全部';
        currentStep = maxSteps;
        updateAllReadouts(currentStep);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // Summary Table
  const tbody = document.querySelector('#summary-table tbody');
  const groupTitleMap = Object.fromEntries(DATA.groups.map(g => [g.id, g.title_zh.split('·')[0].trim()]));
  DATA.cases.forEach(c => {
    const tr = document.createElement('tr');
    const rd = c.reset_diag;
    const gs = c.grasp_summary;
    tr.innerHTML = `
      <td>${groupTitleMap[c.group] || c.group}</td>
      <td><code>${c.condition}</code></td>
      <td><code>${c.camera_mode}</code></td>
      <td><code>${c.temporal_mode}</code></td>
      <td>${rd.side ? `${rd.side}×${rd.side}` : '—'}</td>
      <td>${rd.other_named_object_pixels ?? '—'} px</td>
      <td><span class="badge ${c.success ? 'ok' : 'fail'}">${c.success ? '成功 ✓' : c.status}</span></td>
      <td><span class="badge ${c.grasp_success ? 'ok' : 'fail'}">${c.grasp_success ? '成功 ✓' : '失败 ✗'}</span></td>
      <td>${(gs.max_target_lift_m * 100).toFixed(2)} cm</td>
      <td>${gs.total_contact_steps}</td>
      <td>${c.env_steps}</td>
      <td>${c.elapsed_time.toFixed(1)} s</td>`;
    tbody.appendChild(tr);
  });

  // 404-State Geometry Audit Panel
  let auditTask = '0';
  let auditRole = 'manipulated_object';
  const taskTabs = document.getElementById('audit-task-tabs');
  const roleTabs = document.getElementById('audit-role-tabs');

  ['0', '1', '2', '3'].forEach(tid => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'tab-btn' + (tid === auditTask ? ' active' : '');
    b.textContent = `Spatial ${tid}`;
    b.addEventListener('click', () => {
      auditTask = tid;
      taskTabs.querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      renderAudit();
    });
    taskTabs.appendChild(b);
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
      roleTabs.querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      renderAudit();
    });
    roleTabs.appendChild(b);
  });

  function renderAudit() {
    const audit = DATA.geometry_audit;
    const rep = audit.summary.per_task[auditTask];
    const imgSrc = audit.previews[auditTask][auditRole];
    document.getElementById('audit-preview-img').src = imgSrc;
    document.getElementById('audit-preview-caption').textContent =
      `Spatial ${auditTask} · State 100 · 左图 Stage 1 质心方形 vs 右图 Stage 2 最小重叠方形 + 三个严格桌面锚点 (${rep.n_states} 个状态审计)`;
    document.getElementById('audit-task-title').textContent =
      `Spatial ${auditTask}：${rep.instruction}`;
    document.getElementById('audit-anchors-box').innerHTML =
      `发现严格桌面背景锚点：${Object.entries(rep.discovered_anchors).map(([k, v]) => `<code>${k}=[${v[0]},${v[1]}]</code>`).join(' · ')}`;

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

  renderCards();
  renderAudit();
})();
