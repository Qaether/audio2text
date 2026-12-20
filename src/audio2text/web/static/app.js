(() => {
  const healthDot = document.getElementById("healthDot");
  const envStatusTooltip = document.getElementById("envStatusTooltip");
  const modelSummaryBadge = document.getElementById("modelSummaryBadge");
  const noticeBar = document.getElementById("noticeBar");

  const startBtn = document.getElementById("startMeetingBtn");
  const stopBtn = document.getElementById("stopMeetingBtn");
  const meetingStatus = document.getElementById("meetingStatus");
  const captionFeed = document.getElementById("captionFeed");
  const liveMemoViewer = document.getElementById("liveMemoViewer");
  const copyLiveMemoBtn = document.getElementById("copyLiveMemoBtn");
  const downloadLiveMemoBtn = document.getElementById("downloadLiveMemoBtn");
  const clearLiveBtn = document.getElementById("clearLiveBtn");
  const overlayToggleBtn = document.getElementById("overlayToggleBtn");
  const resetScreenBtn = document.getElementById("resetScreenBtn");

  const fileForm = document.getElementById("fileForm");
  const fileSubmitBtn = document.getElementById("fileSubmitBtn");
  const fileStatus = document.getElementById("fileStatus");
  const fileResultFeed = document.getElementById("fileResultFeed");
  const fileMemoViewer = document.getElementById("fileMemoViewer");
  const downloadFileMemoBtn = document.getElementById("downloadFileMemoBtn");
  const fileExportBtns = document.querySelectorAll("#fileExportBtns button");

  const settingsForm = document.getElementById("settingsForm");
  const settingsStatus = document.getElementById("settingsStatus");
  const resetSettingsBtn = document.getElementById("resetSettingsBtn");
  const refreshModelsBtn = document.getElementById("refreshModelsBtn");
  const ollamaStatusNote = document.getElementById("ollamaStatusNote");
  const openaiModelsNote = document.getElementById("openaiModelsNote");

  const CUSTOM_MODEL_VALUE = "__custom__";
  let cachedPresets = null;

  const MODEL_SELECTORS = [
    { selectId: "setOpenaiStt", customId: "setOpenaiSttCustom" },
    { selectId: "setOpenaiTranslate", customId: "setOpenaiTranslateCustom" },
    { selectId: "setOpenaiSummary", customId: "setOpenaiSummaryCustom" },
    { selectId: "setLocalStt", customId: "setLocalSttCustom" },
    { selectId: "setOllamaModel", customId: "setOllamaModelCustom" },
  ];

  const MODEL_HINTS = {
    "gpt-transcribe": "최신 권장 — 파일 전사 ($0.0045/분)",
    "gpt-live-transcribe": "실시간 스트리밍 전사 ($0.017/분)",
    "whisper-1": "구버전 (2027 초 종료 예정)",
    "gpt-6-luna": "GPT-6 초고속·초저가 — 실시간 번역 추천",
    "gpt-6.1-terra": "GPT-6 명확한 글쓰기 — 미팅 메모 추천",
    "gpt-6.2-sol": "GPT-6 균형형 · 고급 업무",
    "gpt-6.3-astra": "GPT-6 최상위 플래그십",
    "gpt-5.4-nano": "GPT-5.4 경량 · 저지연",
    "gpt-5.4-mini": "GPT-5.4 중급 · 고속",
    "gpt-5.4": "GPT-5.4 플래그십",
    "gpt-5.4-pro": "GPT-5.4 상위 추론",
    "gpt-4o-mini": "구버전 (2027-01 종료 예정)",
    "gpt-4o": "구버전 (2027-01 종료 예정)",
    "gpt-4.1": "구버전 (2027-01 종료 예정)",
    "gpt-4.1-mini": "구버전 (2027-01 종료 예정)",
    tiny: "가장 빠름 · 저사양",
    base: "빠름 · 가벼운 회의",
    small: "균형 기본값",
    medium: "높은 정확도",
    "large-v3-turbo": "최고 정확도 · GPU 권장",
  };

  let ws = null;
  let meetingActive = false;
  let lastLiveMemoMarkdown = "";
  let lastFileExports = null;
  let lastFileStem = "transcript";

  function showNotice(msg) {
    noticeBar.textContent = msg;
    noticeBar.classList.remove("hidden");
  }

  function clearNotice() {
    noticeBar.classList.add("hidden");
    noticeBar.textContent = "";
  }

  function formatSeconds(sec) {
    const total = Math.max(0, Math.floor(sec || 0));
    const m = String(Math.floor(total / 60)).padStart(2, "0");
    const s = String(total % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function speakerLabel(speaker) {
    if (speaker === "me") return { text: "나", cls: "me" };
    if (speaker === "remote") return { text: "상대방", cls: "remote" };
    return speaker ? { text: speaker, cls: "" } : null;
  }

  function appendCaption(container, entry) {
    const empty = container.querySelector(".empty-hint");
    if (empty) empty.remove();

    const seg = entry.segment || entry;
    const item = document.createElement("div");
    item.className = "caption-item";
    if (entry.id !== undefined && entry.id !== null) {
      item.dataset.entryId = String(entry.id);
    }

    const meta = document.createElement("div");
    meta.className = "caption-meta";

    const sp = speakerLabel(seg.speaker || entry.channel);
    if (sp) {
      const tag = document.createElement("span");
      tag.className = `speaker-tag ${sp.cls}`;
      tag.textContent = sp.text;
      meta.appendChild(tag);
    }

    const ts = document.createElement("span");
    ts.textContent = `${formatSeconds(seg.start)} - ${formatSeconds(seg.end)}`;
    meta.appendChild(ts);

    if (seg.language) {
      const lang = document.createElement("span");
      lang.textContent = `[${seg.language}]`;
      meta.appendChild(lang);
    }
    item.appendChild(meta);

    const hasTranslationSlot = Boolean(entry.translated_text || entry.translating);
    const orig = document.createElement("div");
    orig.className = hasTranslationSlot ? "original-text" : "translated-text";
    orig.textContent = seg.text || "";
    item.appendChild(orig);

    if (entry.translated_text) {
      const trans = document.createElement("div");
      trans.className = "translated-text";
      trans.dataset.role = "translation";
      trans.textContent = entry.translated_text;
      item.appendChild(trans);
    } else if (entry.translating) {
      const pending = document.createElement("div");
      pending.className = "translating-hint";
      pending.dataset.role = "translation";
      pending.textContent = "번역 중...";
      item.appendChild(pending);
    }

    container.appendChild(item);
    container.scrollTop = container.scrollHeight;
  }

  function applyIncrementalTranslation(data) {
    if (!data || data.id === undefined || data.id === null) return;
    const item = captionFeed.querySelector(`.caption-item[data-entry-id="${data.id}"]`);
    if (!item) return;

    let transEl = item.querySelector('[data-role="translation"]');
    if (data.translated_text) {
      if (!transEl) {
        transEl = document.createElement("div");
        transEl.dataset.role = "translation";
        item.appendChild(transEl);
      }
      transEl.className = "translated-text";
      transEl.textContent = data.translated_text;
    } else if (transEl) {
      transEl.remove();
      const origEl = item.querySelector(".original-text");
      if (origEl) origEl.className = "translated-text";
    }
    captionFeed.scrollTop = captionFeed.scrollHeight;
  }

  function downloadText(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function formatModelLabel(modelId) {
    const hint = MODEL_HINTS[modelId];
    return hint ? `${modelId} — ${hint}` : modelId;
  }

  function populateModelSelect(selectId, customId, currentValue, groups) {
    const select = document.getElementById(selectId);
    const customInput = document.getElementById(customId);
    if (!select || !customInput) return;

    select.innerHTML = "";
    const seen = new Set();

    groups.forEach((group) => {
      const uniqueItems = (group.items || []).filter((id) => {
        if (!id || seen.has(id)) return false;
        seen.add(id);
        return true;
      });
      if (uniqueItems.length === 0) return;

      const optgroup = document.createElement("optgroup");
      optgroup.label = group.label;
      uniqueItems.forEach((modelId) => {
        const opt = document.createElement("option");
        opt.value = modelId;
        opt.textContent = formatModelLabel(modelId);
        optgroup.appendChild(opt);
      });
      select.appendChild(optgroup);
    });

    const customOpt = document.createElement("option");
    customOpt.value = CUSTOM_MODEL_VALUE;
    customOpt.textContent = "직접 입력...";
    select.appendChild(customOpt);

    if (currentValue && seen.has(currentValue)) {
      select.value = currentValue;
      customInput.value = "";
      customInput.classList.add("hidden");
      customInput.required = false;
    } else {
      select.value = CUSTOM_MODEL_VALUE;
      customInput.value = currentValue || "";
      customInput.classList.remove("hidden");
      customInput.required = true;
    }
  }

  function readModelSelectValue(selectId, customId) {
    const select = document.getElementById(selectId);
    const customInput = document.getElementById(customId);
    if (select.value === CUSTOM_MODEL_VALUE) {
      return customInput.value.trim();
    }
    return select.value.trim();
  }

  MODEL_SELECTORS.forEach(({ selectId, customId }) => {
    const select = document.getElementById(selectId);
    const customInput = document.getElementById(customId);
    if (!select || !customInput) return;
    select.addEventListener("change", () => {
      const isCustom = select.value === CUSTOM_MODEL_VALUE;
      customInput.classList.toggle("hidden", !isCustom);
      customInput.required = isCustom;
      if (isCustom) customInput.focus();
    });
  });

  function renderModelBadge(settings) {
    if (!settings) return;
    const stt = settings.mode === "local" ? settings.local_stt_model : settings.openai_stt_model;
    const tr = settings.mode === "local" ? settings.ollama_model : settings.openai_translate_model;
    const sum = settings.mode === "local" ? settings.ollama_model : settings.openai_summary_model;
    const label = `현재 모델: STT ${stt} · 번역 ${tr} · 메모 ${sum}`;
    modelSummaryBadge.dataset.tooltip = label;
    modelSummaryBadge.setAttribute("aria-label", label);
  }

  function populateSettingsUI(settings, presets, syncTabDefaults = false) {
    if (!settings) return;
    if (presets) {
      const prevOpenaiLiveStt = cachedPresets ? cachedPresets.openai_stt_live : [];
      const prevOpenaiLiveChat = cachedPresets ? cachedPresets.openai_chat_live : [];
      cachedPresets = {
        ...presets,
        openai_stt_live:
          presets.openai_stt_live && presets.openai_stt_live.length
            ? presets.openai_stt_live
            : prevOpenaiLiveStt,
        openai_chat_live:
          presets.openai_chat_live && presets.openai_chat_live.length
            ? presets.openai_chat_live
            : prevOpenaiLiveChat,
      };
    }
    const p = cachedPresets || presets || {};

    populateModelSelect("setOpenaiStt", "setOpenaiSttCustom", settings.openai_stt_model, [
      { label: "추천 STT 모델", items: p.openai_stt_recommended || p.openai_stt || [] },
      { label: "내 OpenAI 계정 실시간 조회 모델", items: p.openai_stt_live || [] },
    ]);
    populateModelSelect("setOpenaiTranslate", "setOpenaiTranslateCustom", settings.openai_translate_model, [
      { label: "추천 번역 LLM", items: p.openai_translate_recommended || p.openai_translate || [] },
      { label: "내 OpenAI 계정 전체 채팅 모델", items: p.openai_chat_live || [] },
    ]);
    populateModelSelect("setOpenaiSummary", "setOpenaiSummaryCustom", settings.openai_summary_model, [
      { label: "추천 미팅 메모 LLM", items: p.openai_summary_recommended || p.openai_summary || [] },
      { label: "내 OpenAI 계정 전체 채팅 모델", items: p.openai_chat_live || [] },
    ]);
    populateModelSelect("setLocalStt", "setLocalSttCustom", settings.local_stt_model, [
      { label: "faster-whisper 로컬 모델", items: p.local_stt || [] },
    ]);
    populateModelSelect("setOllamaModel", "setOllamaModelCustom", settings.ollama_model, [
      { label: "설치된 로컬 Ollama 모델", items: p.ollama_installed || [] },
      { label: "추천 Ollama 모델", items: p.ollama || [] },
    ]);

    document.getElementById("setOllamaUrl").value = settings.ollama_base_url;
    document.getElementById("setMode").value = settings.mode;
    document.getElementById("setPrefer").value = settings.prefer;
    document.getElementById("setSourceLang").value = settings.source_language;
    document.getElementById("setTargetLang").value = settings.target_language;
    document.getElementById("setVadSilence").value = settings.vad_silence_seconds;
    document.getElementById("setVadMaxUtterance").value = settings.vad_max_utterance_seconds;

    const liveChatCount = (p.openai_chat_live || []).length;
    const liveSttCount = (p.openai_stt_live || []).length;
    openaiModelsNote.textContent =
      liveChatCount + liveSttCount > 0
        ? `(계정 모델 ${liveChatCount + liveSttCount}개 로드됨)`
        : "(기본 프리셋 사용 중)";

    const installed = Array.isArray(p.ollama_installed) ? p.ollama_installed : [];
    ollamaStatusNote.textContent = installed.length
      ? `(설치됨 ${installed.length}개)`
      : "(Ollama 미감지)";

    if (syncTabDefaults) {
      document.getElementById("liveMode").value = settings.mode;
      document.getElementById("liveSourceLang").value = settings.source_language;
      document.getElementById("liveTargetLang").value = settings.target_language;
      document.getElementById("fileMode").value = settings.mode;
      document.getElementById("fileSourceLang").value = settings.source_language;
      document.getElementById("fileTargetLang").value = settings.target_language;
    }

    renderModelBadge(settings);
  }

  async function loadSettings(syncTabDefaults = false, probeOpenai = true) {
    try {
      const res = await fetch(`/api/settings?probe_openai=${probeOpenai ? "true" : "false"}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "설정 불러오기 실패");
      populateSettingsUI(data.settings, data.presets, syncTabDefaults);
      settingsStatus.textContent = "적용 중";
    } catch (err) {
      settingsStatus.textContent = "로드 오류";
      showNotice(err.message);
    }
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  function resetLiveViewUI() {
    captionFeed.innerHTML =
      '<p class="empty-hint">회의를 시작하면 인식된 원문과 번역 자막이 실시간으로 표시됩니다.</p>';
    setLiveMemo("");
    liveMemoViewer.textContent = "회의가 종료되면 요약·결정 사항·액션 아이템이 이곳에 생성됩니다.";
    meetingStatus.textContent = "대기 중";
  }

  function resetFileViewUI() {
    const input = document.getElementById("audioFileInput");
    if (input) input.value = "";
    fileResultFeed.innerHTML =
      '<p class="empty-hint">오디오 파일을 선택하고 실행하면 원문 세그먼트와 타임스탬프가 표시됩니다.</p>';
    fileMemoViewer.textContent = "'미팅 메모 함께 생성'을 선택하면 요약 결과가 표시됩니다.";
    fileStatus.textContent = "대기 중";
    lastFileExports = null;
    lastFileStem = "transcript";
    fileExportBtns.forEach((btn) => {
      btn.disabled = true;
    });
    downloadFileMemoBtn.disabled = true;
  }

  // 탭 전환
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.tab) switchTab(btn.dataset.tab);
    });
  });

  // 모델 칩 클릭 시 설정 탭으로 바로 이동
  modelSummaryBadge.addEventListener("click", () => {
    if (document.body.classList.contains("overlay-mode")) {
      setOverlayMode(false);
    }
    switchTab("settings");
  });

  // 화면 초기화 버튼 (실시간 세션 및 파일 화면 상태 리셋)
  resetScreenBtn.addEventListener("click", async () => {
    clearNotice();
    const activeTabBtn = document.querySelector(".tab-btn.active");
    const currentTab = activeTabBtn ? activeTabBtn.dataset.tab : "live";

    if (currentTab === "file") {
      resetFileViewUI();
      showNotice("오디오 파일 변환 화면을 초기화했습니다.");
      return;
    }

    if (meetingActive) {
      showNotice("회의가 진행 중입니다. 먼저 회의를 종료한 뒤 화면을 초기화하세요.");
      return;
    }

    try {
      const res = await fetch("/api/meeting/reset", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "화면 초기화 실패");
      resetLiveViewUI();
      resetFileViewUI();
      showNotice("화면과 세션 기록을 초기화했습니다.");
    } catch (err) {
      showNotice(err.message);
    }
  });

  // 오버레이(자막 전용 미니모드) 토글
  function setOverlayMode(enabled) {
    document.body.classList.toggle("overlay-mode", enabled);
    overlayToggleBtn.classList.toggle("active", enabled);
    const label = enabled ? "전체 화면 복귀" : "자막 미니모드";
    overlayToggleBtn.dataset.tooltip = label;
    overlayToggleBtn.setAttribute("aria-label", label);
  }

  if (new URLSearchParams(window.location.search).get("mode") === "overlay") {
    setOverlayMode(true);
  }

  overlayToggleBtn.addEventListener("click", () => {
    setOverlayMode(!document.body.classList.contains("overlay-mode"));
  });

  // 서버 상태 확인
  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      healthDot.classList.add("ok");
      const apiState = data.openai_configured ? "OpenAI + 로컬 준비됨" : "오프라인 로컬 모드";
      const label = `서버 연결됨 (${data.platform} · ${apiState})`;
      envStatusTooltip.dataset.tooltip = label;
      envStatusTooltip.setAttribute("aria-label", label);
    } catch {
      envStatusTooltip.dataset.tooltip = "서버 연결 실패";
      envStatusTooltip.setAttribute("aria-label", "서버 연결 실패");
    }
  }

  // WebSocket 연결
  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws/meeting`);

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "snapshot" && msg.data) {
        updateMeetingUI(msg.data.active);
        if (Array.isArray(msg.data.entries) && msg.data.entries.length > 0) {
          captionFeed.innerHTML = "";
          msg.data.entries.forEach((entry) => appendCaption(captionFeed, entry));
        }
        if (msg.data.memo && msg.data.memo.markdown) {
          setLiveMemo(msg.data.memo.markdown);
        }
      } else if (msg.type === "segment" && msg.data) {
        appendCaption(captionFeed, msg.data);
      } else if (msg.type === "translation" && msg.data) {
        applyIncrementalTranslation(msg.data);
      } else if (msg.type === "status" && msg.data) {
        updateMeetingUI(Boolean(msg.data.active));
      } else if (msg.type === "stopped" && msg.data) {
        updateMeetingUI(false);
        if (msg.data.memo && msg.data.memo.markdown) {
          setLiveMemo(msg.data.memo.markdown);
        } else if (msg.data.memo_error) {
          showNotice(`미팅 메모 생성 경고: ${msg.data.memo_error}`);
          setLiveMemo("");
          liveMemoViewer.textContent = "미팅 메모 생성 중 오류가 발생했습니다.";
        } else {
          setLiveMemo("");
          liveMemoViewer.textContent = "인식된 발화가 없어 미팅 메모가 생성되지 않았습니다.";
        }
      } else if (msg.type === "reset") {
        updateMeetingUI(false);
        resetLiveViewUI();
      } else if (msg.type === "notice" || msg.type === "error") {
        showNotice(msg.message);
      }
    };

    ws.onclose = () => {
      setTimeout(connectWebSocket, 2000);
    };
  }

  function updateMeetingUI(active) {
    meetingActive = Boolean(active);
    startBtn.disabled = meetingActive;
    stopBtn.disabled = !meetingActive;
    meetingStatus.textContent = meetingActive ? "실시간 녹음 · 번역 중" : "대기 중";
  }

  function setLiveMemo(markdown) {
    lastLiveMemoMarkdown = markdown;
    liveMemoViewer.textContent = markdown;
    copyLiveMemoBtn.disabled = !markdown;
    downloadLiveMemoBtn.disabled = !markdown;
  }

  startBtn.addEventListener("click", async () => {
    clearNotice();
    startBtn.disabled = true;
    try {
      const res = await fetch("/api/meeting/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: document.getElementById("liveTitle").value,
          source: document.getElementById("liveSource").value,
          mode: document.getElementById("liveMode").value,
          language: document.getElementById("liveSourceLang").value || "auto",
          target_language: document.getElementById("liveTargetLang").value || "ko",
          enable_translation: document.getElementById("liveTranslate").checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "회의 시작 실패");
      captionFeed.innerHTML = "";
      liveMemoViewer.textContent = "회의 진행 중... 종료 시 미팅 메모가 자동 생성됩니다.";
      updateMeetingUI(true);
    } catch (err) {
      showNotice(err.message);
      updateMeetingUI(false);
    }
  });

  stopBtn.addEventListener("click", async () => {
    stopBtn.disabled = true;
    meetingStatus.textContent = "종료 및 메모 생성 중...";
    try {
      const res = await fetch("/api/meeting/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ generate_memo: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "회의 종료 실패");
      if (data.memo && data.memo.markdown) {
        setLiveMemo(data.memo.markdown);
      } else if (data.memo_error) {
        showNotice(`미팅 메모 생성 경고: ${data.memo_error}`);
        setLiveMemo("");
        liveMemoViewer.textContent = "미팅 메모 생성 중 오류가 발생했습니다.";
      } else {
        setLiveMemo("");
        liveMemoViewer.textContent = "인식된 발화가 없어 미팅 메모가 생성되지 않았습니다.";
      }
      updateMeetingUI(false);
    } catch (err) {
      showNotice(err.message);
      updateMeetingUI(false);
    }
  });

  clearLiveBtn.addEventListener("click", () => {
    captionFeed.innerHTML = '<p class="empty-hint">화면이 비워졌습니다.</p>';
  });

  copyLiveMemoBtn.addEventListener("click", async () => {
    if (lastLiveMemoMarkdown) {
      await navigator.clipboard.writeText(lastLiveMemoMarkdown);
      showNotice("미팅 메모를 클립보드에 복사했습니다.");
    }
  });

  downloadLiveMemoBtn.addEventListener("click", () => {
    if (lastLiveMemoMarkdown) {
      const title = (document.getElementById("liveTitle").value || "meeting_memo").replace(/\s+/g, "_");
      downloadText(`${title}.md`, lastLiveMemoMarkdown);
    }
  });

  // 파일 변환 제출
  fileForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearNotice();
    const input = document.getElementById("audioFileInput");
    if (!input.files || !input.files[0]) {
      showNotice("오디오 파일을 선택하세요.");
      return;
    }

    const file = input.files[0];
    lastFileStem = file.name.replace(/\.[^.]+$/, "") || "transcript";
    const formData = new FormData();
    formData.append("file", file);
    formData.append("mode", document.getElementById("fileMode").value);
    formData.append("language", document.getElementById("fileSourceLang").value || "auto");
    formData.append("target_language", document.getElementById("fileTargetLang").value || "ko");
    formData.append("translate", String(document.getElementById("fileTranslate").checked));
    formData.append("summarize", String(document.getElementById("fileSummarize").checked));

    fileSubmitBtn.disabled = true;
    fileStatus.textContent = "변환 중...";

    try {
      const res = await fetch("/api/transcribe", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "파일 변환 실패");

      fileResultFeed.innerHTML = "";
      const translations = data.translations || [];
      if (translations.length > 0) {
        translations.forEach((item) => appendCaption(fileResultFeed, item));
      } else if (data.transcript && Array.isArray(data.transcript.segments) && data.transcript.segments.length > 0) {
        data.transcript.segments.forEach((seg) => appendCaption(fileResultFeed, { segment: seg }));
      } else {
        fileResultFeed.innerHTML = `<div class="caption-item">${data.transcript?.text || "(추출된 텍스트 없음)"}</div>`;
      }

      lastFileExports = data.exports || null;
      fileExportBtns.forEach((btn) => {
        btn.disabled = !lastFileExports;
      });

      if (data.memo && data.memo.markdown) {
        fileMemoViewer.textContent = data.memo.markdown;
        downloadFileMemoBtn.disabled = false;
      } else {
        fileMemoViewer.textContent = "미팅 메모가 요청되지 않았습니다.";
        downloadFileMemoBtn.disabled = true;
      }

      if (Array.isArray(data.notices) && data.notices.length > 0) {
        showNotice(data.notices.join(" | "));
      }
      fileStatus.textContent = `완료 (${data.transcript?.provider || ""})`;
    } catch (err) {
      showNotice(err.message);
      fileStatus.textContent = "오류";
    } finally {
      fileSubmitBtn.disabled = false;
    }
  });

  fileExportBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!lastFileExports) return;
      const fmt = btn.dataset.export;
      if (lastFileExports[fmt]) {
        downloadText(`${lastFileStem}.${fmt}`, lastFileExports[fmt]);
      }
    });
  });

  downloadFileMemoBtn.addEventListener("click", () => {
    if (lastFileExports && lastFileExports.markdown) {
      downloadText(`${lastFileStem}_memo.md`, lastFileExports.markdown);
    }
  });

  // 설정 저장 / 초기화 / Ollama 모델 조회
  settingsForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearNotice();
    settingsStatus.textContent = "저장 중...";
    try {
      const payload = {
        openai_stt_model: readModelSelectValue("setOpenaiStt", "setOpenaiSttCustom"),
        openai_translate_model: readModelSelectValue("setOpenaiTranslate", "setOpenaiTranslateCustom"),
        openai_summary_model: readModelSelectValue("setOpenaiSummary", "setOpenaiSummaryCustom"),
        local_stt_model: readModelSelectValue("setLocalStt", "setLocalSttCustom"),
        ollama_base_url: document.getElementById("setOllamaUrl").value.trim(),
        ollama_model: readModelSelectValue("setOllamaModel", "setOllamaModelCustom"),
        mode: document.getElementById("setMode").value,
        prefer: document.getElementById("setPrefer").value,
        source_language: document.getElementById("setSourceLang").value.trim(),
        target_language: document.getElementById("setTargetLang").value.trim(),
        vad_silence_seconds: parseFloat(document.getElementById("setVadSilence").value),
        vad_max_utterance_seconds: parseFloat(document.getElementById("setVadMaxUtterance").value),
      };
      const res = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "설정 저장 실패");
      populateSettingsUI(data.settings, data.presets, true);
      settingsStatus.textContent = "저장 완료 (즉시 적용됨)";
    } catch (err) {
      showNotice(err.message);
      settingsStatus.textContent = "저장 오류";
    }
  });

  resetSettingsBtn.addEventListener("click", async () => {
    clearNotice();
    settingsStatus.textContent = "복원 중...";
    try {
      const res = await fetch("/api/settings/reset", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "기본값 복원 실패");
      populateSettingsUI(data.settings, data.presets, true);
      settingsStatus.textContent = "기본값 복원 완료";
    } catch (err) {
      showNotice(err.message);
      settingsStatus.textContent = "복원 오류";
    }
  });

  refreshModelsBtn.addEventListener("click", async () => {
    settingsStatus.textContent = "OpenAI / Ollama 모델 조회 중...";
    await loadSettings(false, true);
  });

  loadHealth();
  loadSettings(true);
  connectWebSocket();
})();
