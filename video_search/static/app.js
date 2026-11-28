'use strict';

const state = {
  mode: 'text',
  currentUrl: '',
  currentHits: [],
  previewIndex: -1,
};

const el = {
  globalStatus: document.getElementById('global-status'),
  navTextBtn: document.getElementById('nav-text-btn'),
  navImageBtn: document.getElementById('nav-image-btn'),
  askForm: document.getElementById('ask-form'),
  ytUrlInput: document.getElementById('yt-url'),
  ytDurationInput: document.getElementById('yt-duration'),
  textInputBox: document.getElementById('text-input-box'),
  textQueryInput: document.getElementById('text-query'),
  imageInputBox: document.getElementById('image-input-box'),
  imageFileInput: document.getElementById('image-file'),
  dropzone: document.getElementById('dropzone'),
  dropzoneEmpty: document.getElementById('dropzone-empty'),
  dropzonePreview: document.getElementById('dropzone-preview'),
  queryThumb: document.getElementById('query-thumb'),
  queryFilename: document.getElementById('query-filename'),
  searchSubmitBtn: document.getElementById('search-submit-btn'),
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

function setMode(mode) {
  state.mode = mode;
  const isText = mode === 'text';
  el.navTextBtn.classList.toggle('is-active', isText);
  el.navTextBtn.setAttribute('aria-pressed', String(isText));
  el.navImageBtn.classList.toggle('is-active', !isText);
  el.navImageBtn.setAttribute('aria-pressed', String(!isText));

  el.textInputBox.hidden = !isText;
  el.imageInputBox.hidden = isText;
  el.textQueryInput.required = isText;

  if (isText) {
    el.textQueryInput.focus();
  }
}

function renderResults(resp) {
  state.currentHits = resp.hits || [];
  setStatus(`${state.currentHits.length} frames · ${resp.elapsed_ms.toFixed(0)} ms`, 'idle');

  el.spansList.innerHTML = '';
  if (resp.spans && resp.spans.length > 0) {
    el.spansList.hidden = false;
    for (const span of resp.spans) {
      const range =
        span.start_timestamp === span.end_timestamp
          ? span.start_timestamp
          : `${span.start_timestamp} – ${span.end_timestamp}`;
      if (span.youtube_url_at_start) {
        const a = document.createElement('a');
        a.className = 'span-chip';
        a.href = span.youtube_url_at_start;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = `${range} ↗`;
        el.spansList.appendChild(a);
      } else {
        const chip = document.createElement('span');
        chip.className = 'span-chip';
        chip.textContent = range;
        el.spansList.appendChild(chip);
      }
    }
  } else {
    el.spansList.hidden = true;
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

    const meta = document.createElement('div');
    meta.className = 'hit-meta';
    const timeBadge = document.createElement('span');
    timeBadge.className = 'badge-time';
    timeBadge.textContent = hit.timestamp;
    const scoreBadge = document.createElement('span');
    scoreBadge.className = 'badge-score';
    scoreBadge.textContent = hit.score.toFixed(3);
    meta.append(timeBadge, scoreBadge);

    card.append(thumbBtn, meta);
    el.hitsGrid.appendChild(card);
  });
}

function openPreview(index) {
  if (index < 0 || index >= state.currentHits.length) return;
  state.previewIndex = index;
  const hit = state.currentHits[index];

  el.dialogTitle.textContent = hit.timestamp;
  el.dialogImg.src = hit.image_url;
  el.dialogImg.alt = `Video frame at ${hit.timestamp}`;
  el.dialogInfo.textContent = `Score ${hit.score.toFixed(4)} · ${hit.timestamp_s}s`;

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

async function searchSimilarFrame(frameFile) {
  if (!state.currentUrl) return;
  setStatus('Finding similar…', 'busy');
  try {
    const resp = await apiJson('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: state.currentUrl,
        duration: el.ytDurationInput.value.trim() || 'full',
        frame_file: frameFile,
        top_k: 12,
      }),
    });
    if (el.dialog.open) el.dialog.close();
    renderResults(resp);
  } catch (err) {
    setStatus(err.message, 'error');
  }
}

el.navTextBtn.addEventListener('click', () => setMode('text'));
el.navImageBtn.addEventListener('click', () => setMode('image'));

el.textQueryInput.addEventListener('keydown', (e) => {
  if (e.isComposing) return;
});

function showQueryImagePreview(file) {
  if (!file) {
    el.dropzoneEmpty.hidden = false;
    el.dropzonePreview.hidden = true;
    return;
  }
  el.queryFilename.textContent = file.name;
  el.queryThumb.src = URL.createObjectURL(file);
  el.dropzoneEmpty.hidden = true;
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

el.askForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!el.askForm.reportValidity()) return;

  const url = el.ytUrlInput.value.trim();
  const duration = el.ytDurationInput.value.trim() || 'full';
  state.currentUrl = url;

  if (state.mode === 'image' && !el.imageFileInput.files[0]) {
    setStatus('Drop or choose an image', 'error');
    return;
  }

  el.searchSubmitBtn.disabled = true;
  setStatus('Loading video & searching…', 'busy');
  try {
    let resp;
    if (state.mode === 'text') {
      resp = await apiJson('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url,
          duration,
          query: el.textQueryInput.value.trim(),
          top_k: 12,
        }),
      });
    } else {
      const fd = new FormData();
      fd.append('url', url);
      fd.append('duration', duration);
      fd.append('top_k', '12');
      fd.append('file', el.imageFileInput.files[0]);
      resp = await apiJson('/api/ask', { method: 'POST', body: fd });
    }
    renderResults(resp);
  } catch (err) {
    setStatus(err.message, 'error');
  } finally {
    el.searchSubmitBtn.disabled = false;
  }
});

el.dialogPrevBtn.addEventListener('click', () => openPreview(state.previewIndex - 1));
el.dialogNextBtn.addEventListener('click', () => openPreview(state.previewIndex + 1));
el.dialogSimilarBtn.addEventListener('click', () => {
  const hit = state.currentHits[state.previewIndex];
  if (hit) searchSimilarFrame(hit.file);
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
