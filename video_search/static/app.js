'use strict';

const state = {
  videos: [],
  currentHits: [],
  previewIndex: -1,
};

const el = {
  globalStatus: document.getElementById('global-status'),
  videoSelect: document.getElementById('video-select'),
  videoMeta: document.getElementById('video-meta'),
  refreshVideosBtn: document.getElementById('refresh-videos-btn'),
  reindexBtn: document.getElementById('reindex-btn'),
  extractForm: document.getElementById('extract-form'),
  extractSubmitBtn: document.getElementById('extract-submit-btn'),
  modeTextRadio: document.getElementById('mode-text'),
  modeImageRadio: document.getElementById('mode-image'),
  textSearchForm: document.getElementById('text-search-form'),
  textQueryInput: document.getElementById('text-query'),
  textSearchBtn: document.getElementById('text-search-btn'),
  imageSearchForm: document.getElementById('image-search-form'),
  imageFileInput: document.getElementById('image-file'),
  imageSearchBtn: document.getElementById('image-search-btn'),
  dropzone: document.getElementById('dropzone'),
  dropzonePreview: document.getElementById('dropzone-preview'),
  queryThumb: document.getElementById('query-thumb'),
  queryFilename: document.getElementById('query-filename'),
  topKSelect: document.getElementById('top-k-select'),
  modelSelect: document.getElementById('model-select'),
  resultsSummary: document.getElementById('results-summary'),
  spansContainer: document.getElementById('spans-container'),
  spansList: document.getElementById('spans-list'),
  hitsGrid: document.getElementById('hits-grid'),
  dialog: document.getElementById('preview-dialog'),
  dialogTitle: document.getElementById('dialog-title'),
  dialogImg: document.getElementById('dialog-img'),
  dialogInfo: document.getElementById('dialog-info'),
  dialogPrevBtn: document.getElementById('dialog-prev-btn'),
  dialogNextBtn: document.getElementById('dialog-next-btn'),
  dialogSimilarBtn: document.getElementById('dialog-similar-btn'),
  dialogYtLink: document.getElementById('dialog-yt-link'),
};

function setStatus(text, kind = 'idle') {
  el.globalStatus.textContent = text;
  el.globalStatus.dataset.state = kind;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(payload.error || `Request failed (${res.status})`);
  }
  return payload;
}

function updateSelectedVideoMeta() {
  const vid = el.videoSelect.value;
  const info = state.videos.find((v) => v.video_id === vid);
  if (!info) {
    el.videoMeta.textContent = 'No extracted videos found yet. Use "+ Extract frames" below.';
    return;
  }
  const idxBadge = info.indexed ? `Indexed (${info.index_model})` : 'Not indexed yet';
  const dur = info.duration_s ? `${Math.round(info.duration_s)}s` : 'unknown duration';
  el.videoMeta.textContent = `${info.title} · ${info.frame_count} frames · ${dur} · ${idxBadge}`;
  if (info.index_model && el.modelSelect.querySelector(`option[value="${info.index_model}"]`)) {
    el.modelSelect.value = info.index_model;
  }
}

async function loadVideos(preferredId = null) {
  const data = await apiJson('/api/videos');
  state.videos = data.videos || [];
  el.videoSelect.innerHTML = '';

  if (state.videos.length === 0) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = '(No extracted videos in ./frames)';
    el.videoSelect.appendChild(opt);
  } else {
    for (const v of state.videos) {
      const opt = document.createElement('option');
      opt.value = v.video_id;
      opt.textContent = `${v.video_id} — ${v.title} (${v.frame_count}f)`;
      el.videoSelect.appendChild(opt);
    }
    if (preferredId && state.videos.some((v) => v.video_id === preferredId)) {
      el.videoSelect.value = preferredId;
    }
  }
  updateSelectedVideoMeta();
}

function renderResults(resp) {
  state.currentHits = resp.hits || [];
  el.resultsSummary.textContent =
    `Query (${resp.query_type}): "${resp.query}" · ${state.currentHits.length} hits ` +
    `from ${resp.total_frames} frames in ${resp.elapsed_ms.toFixed(1)} ms (${resp.model})`;

  el.spansList.innerHTML = '';
  if (resp.spans && resp.spans.length > 0) {
    el.spansContainer.hidden = false;
    for (const span of resp.spans) {
      const chip = document.createElement('div');
      chip.className = 'span-chip';
      const range =
        span.start_timestamp === span.end_timestamp
          ? span.start_timestamp
          : `${span.start_timestamp} - ${span.end_timestamp}`;
      const label = document.createElement('span');
      label.textContent = `${range} · score ${span.peak_score.toFixed(3)} (${span.frame_count}f)`;
      chip.appendChild(label);

      if (span.youtube_url_at_start) {
        const link = document.createElement('a');
        link.href = span.youtube_url_at_start;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = 'YouTube';
        chip.appendChild(link);
      }
      el.spansList.appendChild(chip);
    }
  } else {
    el.spansContainer.hidden = true;
  }

  el.hitsGrid.innerHTML = '';
  state.currentHits.forEach((hit, idx) => {
    const card = document.createElement('article');
    card.className = 'hit-card';

    const thumbBtn = document.createElement('button');
    thumbBtn.type = 'button';
    thumbBtn.className = 'hit-thumb-btn';
    thumbBtn.setAttribute('aria-label', `Preview frame at ${hit.timestamp}`);
    thumbBtn.addEventListener('click', () => openPreview(idx));

    const img = document.createElement('img');
    img.src = hit.image_url;
    img.alt = `Frame at ${hit.timestamp}`;
    img.loading = 'lazy';
    thumbBtn.appendChild(img);
    card.appendChild(thumbBtn);

    const body = document.createElement('div');
    body.className = 'hit-body';

    const meta = document.createElement('div');
    meta.className = 'hit-meta';
    const timeBadge = document.createElement('span');
    timeBadge.className = 'badge-time';
    timeBadge.textContent = `#${hit.rank} · ${hit.timestamp}`;
    const scoreBadge = document.createElement('span');
    scoreBadge.className = 'badge-score';
    scoreBadge.textContent = hit.score.toFixed(4);
    meta.append(timeBadge, scoreBadge);
    body.appendChild(meta);

    const actions = document.createElement('div');
    actions.className = 'hit-actions';

    const simBtn = document.createElement('button');
    simBtn.type = 'button';
    simBtn.className = 'btn btn-secondary btn-sm';
    simBtn.textContent = 'Find Similar';
    simBtn.addEventListener('click', () => searchSimilarFrame(resp.video_id, hit.file));
    actions.appendChild(simBtn);

    if (hit.youtube_url_at_t) {
      const ytLink = document.createElement('a');
      ytLink.href = hit.youtube_url_at_t;
      ytLink.target = '_blank';
      ytLink.rel = 'noopener noreferrer';
      ytLink.className = 'btn btn-ghost btn-sm';
      ytLink.textContent = 'Watch';
      actions.appendChild(ytLink);
    }

    body.appendChild(actions);
    card.appendChild(body);
    el.hitsGrid.appendChild(card);
  });
}

function openPreview(index) {
  if (index < 0 || index >= state.currentHits.length) return;
  state.previewIndex = index;
  const hit = state.currentHits[index];

  el.dialogTitle.textContent = `Frame #${hit.rank} — ${hit.timestamp}`;
  el.dialogImg.src = hit.image_url;
  el.dialogImg.alt = `Video frame at ${hit.timestamp}`;
  el.dialogInfo.textContent = `${hit.file} · score ${hit.score.toFixed(4)} (${hit.timestamp_s}s)`;

  el.dialogPrevBtn.disabled = index === 0;
  el.dialogNextBtn.disabled = index === state.currentHits.length - 1;

  if (hit.youtube_url_at_t) {
    el.dialogYtLink.href = hit.youtube_url_at_t;
    el.dialogYtLink.hidden = false;
  } else {
    el.dialogYtLink.hidden = true;
  }

  if (!el.dialog.open) {
    el.dialog.showModal();
  }
}

async function searchSimilarFrame(videoId, frameFile) {
  setStatus('Finding similar frames…', 'busy');
  try {
    const resp = await apiJson('/api/search/image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        video_id: videoId,
        frame_file: frameFile,
        top_k: Number(el.topKSelect.value),
        model: el.modelSelect.value,
      }),
    });
    if (el.dialog.open) el.dialog.close();
    renderResults(resp);
    setStatus('Search complete', 'ok');
  } catch (err) {
    setStatus(err.message, 'error');
  }
}

function syncSearchMode() {
  const isText = el.modeTextRadio.checked;
  el.textSearchForm.hidden = !isText;
  el.imageSearchForm.hidden = isText;
}

el.modeTextRadio.addEventListener('change', syncSearchMode);
el.modeImageRadio.addEventListener('change', syncSearchMode);
el.videoSelect.addEventListener('change', updateSelectedVideoMeta);
el.refreshVideosBtn.addEventListener('click', () => loadVideos(el.videoSelect.value));

el.reindexBtn.addEventListener('click', async () => {
  const vid = el.videoSelect.value;
  if (!vid) return;
  el.reindexBtn.disabled = true;
  setStatus(`Indexing ${vid}…`, 'busy');
  try {
    const res = await apiJson('/api/index', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video_id: vid, model: el.modelSelect.value, rebuild: true }),
    });
    await loadVideos(vid);
    setStatus(`Indexed ${res.frame_count} frames`, 'ok');
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    el.reindexBtn.disabled = false;
  }
});

el.extractForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!el.extractForm.reportValidity()) return;

  const formData = new FormData(el.extractForm);
  el.extractSubmitBtn.disabled = true;
  setStatus('Extracting frames & building index…', 'busy');
  try {
    const res = await apiJson('/api/extract', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: formData.get('url'),
        duration: formData.get('duration') || 'full',
        max_height: Number(formData.get('max_height') || 144),
        model: el.modelSelect.value,
      }),
    });
    await loadVideos(res.video_id);
    setStatus(`Ready: ${res.frame_count} frames in ${res.elapsed_s}s`, 'ok');
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    el.extractSubmitBtn.disabled = false;
  }
});

el.textQueryInput.addEventListener('keydown', (e) => {
  if (e.isComposing) return;
});

el.textSearchForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const vid = el.videoSelect.value;
  if (!vid) {
    setStatus('Select or extract a video first.', 'error');
    return;
  }
  if (!el.textSearchForm.reportValidity()) return;

  el.textSearchBtn.disabled = true;
  setStatus('Searching frames…', 'busy');
  try {
    const resp = await apiJson('/api/search/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        video_id: vid,
        query: el.textQueryInput.value.trim(),
        top_k: Number(el.topKSelect.value),
        model: el.modelSelect.value,
      }),
    });
    renderResults(resp);
    await loadVideos(vid);
    setStatus('Search complete', 'ok');
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    el.textSearchBtn.disabled = false;
  }
});

function showQueryImagePreview(file) {
  if (!file) {
    el.dropzonePreview.hidden = true;
    return;
  }
  el.queryFilename.textContent = file.name;
  el.queryThumb.src = URL.createObjectURL(file);
  el.dropzonePreview.hidden = false;
}

el.imageFileInput.addEventListener('change', () => {
  showQueryImagePreview(el.imageFileInput.files[0]);
});

el.dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  el.dropzone.classList.add('is-dragover');
});

el.dropzone.addEventListener('dragleave', () => {
  el.dropzone.classList.remove('is-dragover');
});

el.dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  el.dropzone.classList.remove('is-dragover');
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    const dt = new DataTransfer();
    dt.items.add(file);
    el.imageFileInput.files = dt.files;
    showQueryImagePreview(file);
  }
});

el.imageSearchForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const vid = el.videoSelect.value;
  if (!vid) {
    setStatus('Select or extract a video first.', 'error');
    return;
  }
  if (!el.imageFileInput.files[0]) {
    setStatus('Choose a query image first.', 'error');
    return;
  }

  const fd = new FormData();
  fd.append('video_id', vid);
  fd.append('top_k', el.topKSelect.value);
  fd.append('model', el.modelSelect.value);
  fd.append('file', el.imageFileInput.files[0]);

  el.imageSearchBtn.disabled = true;
  setStatus('Searching by image…', 'busy');
  try {
    const resp = await apiJson('/api/search/image', { method: 'POST', body: fd });
    renderResults(resp);
    await loadVideos(vid);
    setStatus('Search complete', 'ok');
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    el.imageSearchBtn.disabled = false;
  }
});

// Dialog controls & closedby fallback (per modern-web-guidance)
el.dialogPrevBtn.addEventListener('click', () => openPreview(state.previewIndex - 1));
el.dialogNextBtn.addEventListener('click', () => openPreview(state.previewIndex + 1));
el.dialogSimilarBtn.addEventListener('click', () => {
  const hit = state.currentHits[state.previewIndex];
  const vid = el.videoSelect.value;
  if (hit && vid) searchSimilarFrame(vid, hit.file);
});

el.dialog.addEventListener('close', () => {
  el.dialog.returnValue = '';
});

if (!('closedBy' in HTMLDialogElement.prototype)) {
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  el.dialog.addEventListener('pointerdown', (e) => {
    pressedOutside = outside(e, el.dialog);
  });
  el.dialog.addEventListener('pointerup', (e) => {
    if (pressedOutside && outside(e, el.dialog)) el.dialog.close();
  });
}

loadVideos().catch((err) => setStatus(err.message, 'error'));
