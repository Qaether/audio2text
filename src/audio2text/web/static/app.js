(() => {
  const healthDot = document.getElementById("healthDot");
  const envStatusTooltip = document.getElementById("envStatusTooltip");
  const modelSummaryBadge = document.getElementById("modelSummaryBadge");
  const noticeBar = document.getElementById("noticeBar");

  const startBtn = document.getElementById("startMeetingBtn");
  const stopBtn = document.getElementById("stopMeetingBtn");
  const meetingStatus = document.getElementById("meetingStatus");
  const audioMeterWrap = document.getElementById("audioMeterWrap");
  const recordingTimer = document.getElementById("recordingTimer");
  const audioLevelBar = document.getElementById("audioLevelBar");
  const captionFeed = document.getElementById("captionFeed");
  const jumpLatestBtn = document.getElementById("jumpLatestBtn");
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
  const openaiModelsNote = document.getElementById("openaiModelsNote");

  const CUSTOM_VALUE = "__custom__";
  let cachedPresets = null;

  const CUSTOM_SELECTORS = [
    { selectId: "setOpenaiStt", customId: "setOpenaiSttCustom" },
    { selectId: "setOpenaiTranslate", customId: "setOpenaiTranslateCustom" },
    { selectId: "setOpenaiSummary", customId: "setOpenaiSummaryCustom" },
    { selectId: "setSourceLang", customId: "setSourceLangCustom" },
    { selectId: "setTargetLang", customId: "setTargetLangCustom" },
    { selectId: "liveSourceLang", customId: "liveSourceLangCustom" },
    { selectId: "liveTargetLang", customId: "liveTargetLangCustom" },
    { selectId: "liveNoteTemplate", customId: "liveNoteTemplateCustom" },
    { selectId: "fileSourceLang", customId: "fileSourceLangCustom" },
    { selectId: "fileTargetLang", customId: "fileTargetLangCustom" },
    { selectId: "fileNoteTemplate", customId: "fileNoteTemplateCustom" },
  ];

  const MODEL_HINTS = {
    "gpt-transcribe": "Recommended — File STT ($0.0045/min)",
    "gpt-live-transcribe": "Real-time streaming STT ($0.017/min)",
    "whisper-1": "Legacy (retiring early 2027)",
    "gpt-6-luna": "GPT-6 ultra-fast & low-cost — Translation recommended",
    "gpt-6.1-terra": "GPT-6 clear writing — Meeting Notes recommended",
    "gpt-6.2-sol": "GPT-6 balanced flagship",
    "gpt-6.3-astra": "GPT-6 top flagship",
    "gpt-5.4-nano": "GPT-5.4 fast lightweight",
    "gpt-5.4-mini": "GPT-5.4 fast mid-tier",
    "gpt-5.4": "GPT-5.4 flagship",
    "gpt-5.4-pro": "GPT-5.4 advanced reasoning",
    "gpt-4o-mini": "Legacy (retiring Jan 2027)",
    "gpt-4o": "Legacy (retiring Jan 2027)",
    "gpt-4.1": "Legacy (retiring Jan 2027)",
    "gpt-4.1-mini": "Legacy (retiring Jan 2027)",
    tiny: "Fastest · Low resource",
    base: "Fast · Lightweight",
    small: "Balanced default",
    medium: "High accuracy",
    "large-v3-turbo": "Best accuracy · GPU recommended",
  };

  const DEFAULT_LANGUAGE_LABELS = {
    auto: "Auto-detect",
    ko: "Korean (ko)",
    en: "English (en)",
    zh: "Chinese (zh)",
    ja: "Japanese (ja)",
    fr: "French (fr)",
    es: "Spanish (es)",
    de: "German (de)",
  };

  let ws = null;
  let meetingActive = false;
  let liveAutoScroll = true;
  const AUTO_SCROLL_THRESHOLD_PX = 48;
  let lastLiveMemoMarkdown = "";
  let lastFileExports = null;
  let lastFileStem = "transcript";

  function isNearBottom(el) {
    return el.scrollHeight - el.scrollTop - el.clientHeight <= AUTO_SCROLL_THRESHOLD_PX;
  }

  function resetLiveAutoScroll() {
    liveAutoScroll = true;
    if (jumpLatestBtn) {
      jumpLatestBtn.classList.add("hidden");
      jumpLatestBtn.textContent = "\u2193 Latest";
    }
  }

  function scrollFeedIfFollowing(container, hasNewContent = false) {
    if (container !== captionFeed) {
      container.scrollTop = container.scrollHeight;
      return;
    }
    if (liveAutoScroll) {
      container.scrollTop = container.scrollHeight;
    } else if (jumpLatestBtn) {
      jumpLatestBtn.classList.remove("hidden");
      if (hasNewContent) {
        jumpLatestBtn.textContent = "\u2193 New captions";
      }
    }
  }

  if (captionFeed) {
    captionFeed.addEventListener("scroll", () => {
      const atBottom = isNearBottom(captionFeed);
      liveAutoScroll = atBottom;
      if (jumpLatestBtn) {
        jumpLatestBtn.classList.toggle("hidden", atBottom);
        if (atBottom) {
          jumpLatestBtn.textContent = "\u2193 Latest";
        }
      }
    });
  }

  if (jumpLatestBtn) {
    jumpLatestBtn.addEventListener("click", () => {
      resetLiveAutoScroll();
      captionFeed.scrollTo({ top: captionFeed.scrollHeight, behavior: "smooth" });
    });
  }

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
    if (speaker === "me") return { text: "Me", cls: "me" };
    if (speaker === "remote") return { text: "Remote", cls: "remote" };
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
    ts.dataset.role = "timestamp";
    ts.textContent = `${formatSeconds(seg.start)} - ${formatSeconds(seg.end)}`;
    meta.appendChild(ts);

    if (seg.language) {
      const lang = document.createElement("span");
      lang.textContent = `[${seg.language}]`;
      meta.appendChild(lang);
    }
    if (entry.refined) {
      const badge = document.createElement("span");
      badge.className = "refined-badge";
      badge.textContent = "Refined";
      meta.appendChild(badge);
    }
    item.appendChild(meta);

    const hasTranslationSlot = Boolean(entry.translated_text || entry.translating);
    const orig = document.createElement("div");
    orig.dataset.role = "original";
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
      pending.textContent = "Translating...";
      item.appendChild(pending);
    }

    container.appendChild(item);
    scrollFeedIfFollowing(container, true);
  }

  function clearPartialCaption() {
    const existing = captionFeed.querySelector(".partial-caption");
    if (existing) existing.remove();
  }

  function updatePartialCaption(data) {
    if (!data || !data.text) return;
    const empty = captionFeed.querySelector(".empty-hint");
    if (empty) empty.remove();

    let item = captionFeed.querySelector(".partial-caption");
    if (!item) {
      item = document.createElement("div");
      item.className = "caption-item partial-caption";
      const meta = document.createElement("div");
      meta.className = "caption-meta";
      const badge = document.createElement("span");
      badge.className = "live-streaming-badge";
      badge.textContent = "Listening...";
      meta.appendChild(badge);
      const body = document.createElement("div");
      body.className = "original-text";
      body.dataset.role = "partial-text";
      item.appendChild(meta);
      item.appendChild(body);
      captionFeed.appendChild(item);
    }
    const body = item.querySelector('[data-role="partial-text"]');
    if (body) body.textContent = data.text;
    scrollFeedIfFollowing(captionFeed, false);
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
    scrollFeedIfFollowing(captionFeed, false);
  }

  function applyRefinedTranslation(data) {
    if (!data || data.anchor_id === undefined || data.anchor_id === null) return;
    const anchor = captionFeed.querySelector(`.caption-item[data-entry-id="${data.anchor_id}"]`);
    if (!anchor) return;

    if (data.segment) {
      const tsEl = anchor.querySelector('[data-role="timestamp"]');
      if (tsEl) {
        tsEl.textContent = `${formatSeconds(data.segment.start)} - ${formatSeconds(data.segment.end)}`;
      }
      const origEl = anchor.querySelector('[data-role="original"]');
      if (origEl && data.segment.text !== undefined) {
        origEl.textContent = data.segment.text;
        origEl.className = "original-text";
      }
    }

    let transEl = anchor.querySelector('[data-role="translation"]');
    if (data.translated_text) {
      if (!transEl) {
        transEl = document.createElement("div");
        transEl.dataset.role = "translation";
        anchor.appendChild(transEl);
      }
      transEl.className = "translated-text";
      transEl.textContent = data.translated_text;
    }

    const meta = anchor.querySelector(".caption-meta");
    if (meta && !meta.querySelector(".refined-badge")) {
      const badge = document.createElement("span");
      badge.className = "refined-badge";
      badge.textContent = "Refined";
      meta.appendChild(badge);
    }

    if (Array.isArray(data.merged_ids)) {
      data.merged_ids.forEach((mid) => {
        const absorbed = captionFeed.querySelector(`.caption-item[data-entry-id="${mid}"]`);
        if (absorbed) absorbed.remove();
      });
    }
    scrollFeedIfFollowing(captionFeed, false);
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

  function populateGroupedSelect(selectId, customId, currentValue, groups, labelFn) {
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

      const container = group.label ? document.createElement("optgroup") : select;
      if (group.label) {
        container.label = group.label;
      }
      uniqueItems.forEach((itemId) => {
        const opt = document.createElement("option");
        opt.value = itemId;
        opt.textContent = labelFn ? labelFn(itemId) : itemId;
        container.appendChild(opt);
      });
      if (group.label) {
        select.appendChild(container);
      }
    });

    const customOpt = document.createElement("option");
    customOpt.value = CUSTOM_VALUE;
    customOpt.textContent = "Custom...";
    select.appendChild(customOpt);

    if (currentValue && seen.has(currentValue)) {
      select.value = currentValue;
      customInput.value = "";
      customInput.classList.add("hidden");
      customInput.required = false;
    } else {
      select.value = CUSTOM_VALUE;
      customInput.value = currentValue || "";
      customInput.classList.remove("hidden");
      customInput.required = true;
    }
  }

  function readSelectValue(selectId, customId) {
    const select = document.getElementById(selectId);
    const customInput = document.getElementById(customId);
    if (!select) return "";
    if (select.value === CUSTOM_VALUE && customInput) {
      return customInput.value.trim();
    }
    return select.value.trim();
  }

  CUSTOM_SELECTORS.forEach(({ selectId, customId }) => {
    const select = document.getElementById(selectId);
    const customInput = document.getElementById(customId);
    if (!select || !customInput) return;
    select.addEventListener("change", () => {
      const isCustom = select.value === CUSTOM_VALUE;
      customInput.classList.toggle("hidden", !isCustom);
      customInput.required = isCustom;
      if (isCustom) customInput.focus();
    });
  });

  function renderModelBadge(settings) {
    if (!settings) return;
    const label = `Models: STT ${settings.openai_stt_model} · Translate ${settings.openai_translate_model} · Notes ${settings.openai_summary_model} · Target ${settings.target_language}`;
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
    const langLabels = { ...DEFAULT_LANGUAGE_LABELS, ...(p.language_labels || {}) };
    const formatLang = (code) => langLabels[code] || code;
    const sourceLangs = p.source_languages || ["auto", "en", "ko", "ja", "zh", "fr", "es", "de"];
    const targetLangs = p.target_languages || ["ko", "en", "zh", "ja", "fr", "es", "de"];

    populateGroupedSelect("setOpenaiStt", "setOpenaiSttCustom", settings.openai_stt_model, [
      { label: "Recommended STT Models", items: p.openai_stt_recommended || p.openai_stt || [] },
      { label: "Your OpenAI Account Models", items: p.openai_stt_live || [] },
    ], formatModelLabel);
    populateGroupedSelect("setOpenaiTranslate", "setOpenaiTranslateCustom", settings.openai_translate_model, [
      { label: "Recommended Translation LLMs", items: p.openai_translate_recommended || p.openai_translate || [] },
      { label: "Your OpenAI Account Models", items: p.openai_chat_live || [] },
    ], formatModelLabel);
    populateGroupedSelect("setOpenaiSummary", "setOpenaiSummaryCustom", settings.openai_summary_model, [
      { label: "Recommended Meeting Notes LLMs", items: p.openai_summary_recommended || p.openai_summary || [] },
      { label: "Your OpenAI Account Models", items: p.openai_chat_live || [] },
    ], formatModelLabel);

    populateGroupedSelect("setSourceLang", "setSourceLangCustom", settings.source_language, [
      { label: "", items: sourceLangs },
    ], formatLang);
    populateGroupedSelect("setTargetLang", "setTargetLangCustom", settings.target_language, [
      { label: "", items: targetLangs },
    ], formatLang);

    document.getElementById("setVadSilence").value = settings.vad_silence_seconds;
    document.getElementById("setVadMaxUtterance").value = settings.vad_max_utterance_seconds;

    const liveChatCount = (p.openai_chat_live || []).length;
    const liveSttCount = (p.openai_stt_live || []).length;
    openaiModelsNote.textContent =
      liveChatCount + liveSttCount > 0
        ? `(${liveChatCount + liveSttCount} account models loaded)`
        : "(using built-in presets)";

    if (syncTabDefaults) {
      populateGroupedSelect("liveSourceLang", "liveSourceLangCustom", settings.source_language, [
        { label: "", items: sourceLangs },
      ], formatLang);
      populateGroupedSelect("liveTargetLang", "liveTargetLangCustom", settings.target_language, [
        { label: "", items: targetLangs },
      ], formatLang);

      populateGroupedSelect("fileSourceLang", "fileSourceLangCustom", settings.source_language, [
        { label: "", items: sourceLangs },
      ], formatLang);
      populateGroupedSelect("fileTargetLang", "fileTargetLangCustom", settings.target_language, [
        { label: "", items: targetLangs },
      ], formatLang);
    }

    renderModelBadge(settings);
  }

  async function loadSettings(syncTabDefaults = false, probeOpenai = true, forceRefresh = false) {
    try {
      const params = new URLSearchParams({
        probe_openai: probeOpenai ? "true" : "false",
      });
      if (forceRefresh) {
        params.set("force_refresh", "true");
      }
      const res = await fetch(`/api/settings?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load settings");
      populateSettingsUI(data.settings, data.presets, syncTabDefaults);
      settingsStatus.textContent = "Active";
    } catch (err) {
      settingsStatus.textContent = "Load Error";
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
    if (tabName === "history") {
      loadHistory(historySearchInput ? historySearchInput.value : "");
    }
  }

  function resetLiveViewUI() {
    captionFeed.innerHTML =
      '<p class="empty-hint">Start a meeting to view live speech recognition and real-time translations here.</p>';
    resetLiveAutoScroll();
    setLiveMemo("");
    liveMemoViewer.textContent =
      "Structured summary, key points, decisions, and action items will appear here when the meeting ends.";
    meetingStatus.textContent = "Idle";
  }

  function resetFileViewUI() {
    const input = document.getElementById("audioFileInput");
    if (input) input.value = "";
    fileResultFeed.innerHTML =
      '<p class="empty-hint">Choose an audio file and start transcription to see timestamped segments here.</p>';
    fileMemoViewer.textContent =
      'Enable "Generate Meeting Notes" to create a structured Markdown summary.';
    fileStatus.textContent = "Idle";
    lastFileExports = null;
    lastFileStem = "transcript";
    fileExportBtns.forEach((btn) => {
      btn.disabled = true;
    });
    downloadFileMemoBtn.disabled = true;
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.tab) switchTab(btn.dataset.tab);
    });
  });

  modelSummaryBadge.addEventListener("click", () => {
    if (document.body.classList.contains("overlay-mode")) {
      setOverlayMode(false);
    }
    switchTab("settings");
  });

  resetScreenBtn.addEventListener("click", async () => {
    clearNotice();
    const activeTabBtn = document.querySelector(".tab-btn.active");
    const currentTab = activeTabBtn ? activeTabBtn.dataset.tab : "live";

    if (currentTab === "file") {
      resetFileViewUI();
      showNotice("Audio file view has been reset.");
      return;
    }

    if (meetingActive) {
      showNotice("A meeting is currently active. Stop the meeting before resetting.");
      return;
    }

    try {
      const res = await fetch("/api/meeting/reset", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Reset failed");
      resetLiveViewUI();
      resetFileViewUI();
      showNotice("Screen and session history have been reset.");
    } catch (err) {
      showNotice(err.message);
    }
  });

  function setOverlayMode(enabled) {
    document.body.classList.toggle("overlay-mode", enabled);
    overlayToggleBtn.classList.toggle("active", enabled);
    const label = enabled ? "Exit Mini Mode" : "Mini Caption Mode";
    overlayToggleBtn.dataset.tooltip = label;
    overlayToggleBtn.setAttribute("aria-label", label);
  }

  if (new URLSearchParams(window.location.search).get("mode") === "overlay") {
    setOverlayMode(true);
  }

  overlayToggleBtn.addEventListener("click", () => {
    setOverlayMode(!document.body.classList.contains("overlay-mode"));
  });

  const DEFAULT_NOTE_TEMPLATES = [
    { id: "standard", label: "Standard Meeting" },
    { id: "daily_standup", label: "Daily Standup" },
    { id: "project_sync", label: "Project Sync" },
    { id: "client_call", label: "Client / Sales Call" },
    { id: "lecture", label: "Lecture / Study" },
  ];

  function populateNoteTemplateSelects(templates) {
    const list = Array.isArray(templates) && templates.length > 0 ? templates : DEFAULT_NOTE_TEMPLATES;
    const ids = list.map((t) => t.id);
    const labelMap = {};
    list.forEach((t) => {
      labelMap[t.id] = t.label || t.id;
    });
    const labelFn = (id) => labelMap[id] || id;
    populateGroupedSelect("liveNoteTemplate", "liveNoteTemplateCustom", "standard", [{ label: "", items: ids }], labelFn);
    populateGroupedSelect("fileNoteTemplate", "fileNoteTemplateCustom", "standard", [{ label: "", items: ids }], labelFn);
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      healthDot.classList.add("ok");
      const apiState = data.openai_configured ? "OpenAI Ready" : "OPENAI_API_KEY Missing";
      const label = `Connected (${data.platform} · ${apiState})`;
      envStatusTooltip.dataset.tooltip = label;
      envStatusTooltip.setAttribute("aria-label", label);
      populateNoteTemplateSelects(data.note_templates);
    } catch {
      envStatusTooltip.dataset.tooltip = "Server unreachable";
      envStatusTooltip.setAttribute("aria-label", "Server unreachable");
      populateNoteTemplateSelects(DEFAULT_NOTE_TEMPLATES);
    }
  }

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws/meeting`);

    ws.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.type === "snapshot" && msg.data) {
        updateMeetingUI(msg.data.active);
        if (Array.isArray(msg.data.entries) && msg.data.entries.length > 0) {
          captionFeed.innerHTML = "";
          msg.data.entries.forEach((entry) => appendCaption(captionFeed, entry));
        }
        if (msg.data.memo && msg.data.memo.markdown) {
          setLiveMemo(msg.data.memo.markdown);
        }
      } else if (msg.type === "level" && msg.data) {
        updateAudioLevel(msg.data.level);
      } else if (msg.type === "partial" && msg.data) {
        updatePartialCaption(msg.data);
      } else if (msg.type === "segment" && msg.data) {
        clearPartialCaption();
        appendCaption(captionFeed, msg.data);
      } else if (msg.type === "translation" && msg.data) {
        applyIncrementalTranslation(msg.data);
      } else if (msg.type === "refine" && msg.data) {
        applyRefinedTranslation(msg.data);
      } else if (msg.type === "status" && msg.data) {
        updateMeetingUI(Boolean(msg.data.active));
      } else if (msg.type === "stopped" && msg.data) {
        clearPartialCaption();
        updateMeetingUI(false);
        if (msg.data.memo && msg.data.memo.markdown) {
          setLiveMemo(msg.data.memo.markdown);
        } else if (msg.data.memo_error) {
          showNotice(`Meeting notes warning: ${msg.data.memo_error}`);
          setLiveMemo("");
          liveMemoViewer.textContent = "Failed to generate meeting notes.";
        } else {
          setLiveMemo("");
          liveMemoViewer.textContent = "No speech detected; meeting notes were not generated.";
        }
      } else if (msg.type === "reset") {
        updateMeetingUI(false);
        resetLiveViewUI();
      } else if (msg.type === "notice" || msg.type === "error") {
        showNotice(msg.message);
      }
    };

    ws.onerror = () => {
      showNotice("WebSocket connection error. Reconnecting...");
    };

    ws.onclose = () => {
      setTimeout(connectWebSocket, 2000);
    };
  }

  let recordingTimerHandle = null;
  let recordingStartMs = 0;
  let levelDecayTimer = null;

  function updateAudioLevel(level) {
    if (!audioLevelBar) return;
    const pct = Math.max(0, Math.min(100, Math.round((Number(level) || 0) * 100)));
    audioLevelBar.style.width = `${pct}%`;
    if (levelDecayTimer) clearTimeout(levelDecayTimer);
    levelDecayTimer = setTimeout(() => {
      if (audioLevelBar) audioLevelBar.style.width = "0%";
    }, 350);
  }

  function setRecordingTimerActive(active) {
    if (recordingTimerHandle) {
      clearInterval(recordingTimerHandle);
      recordingTimerHandle = null;
    }
    if (!audioMeterWrap || !recordingTimer) return;
    if (active) {
      if (!recordingStartMs) recordingStartMs = Date.now();
      audioMeterWrap.classList.remove("hidden");
      const tick = () => {
        const sec = Math.max(0, Math.floor((Date.now() - recordingStartMs) / 1000));
        recordingTimer.textContent = formatSeconds(sec);
      };
      tick();
      recordingTimerHandle = setInterval(tick, 1000);
    } else {
      recordingStartMs = 0;
      audioMeterWrap.classList.add("hidden");
      recordingTimer.textContent = "00:00";
      if (audioLevelBar) audioLevelBar.style.width = "0%";
    }
  }

  function updateMeetingUI(active) {
    meetingActive = Boolean(active);
    startBtn.disabled = meetingActive;
    stopBtn.disabled = !meetingActive;
    meetingStatus.textContent = meetingActive ? "Recording & Translating..." : "Idle";
    setRecordingTimerActive(meetingActive);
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
        const speakerCount = parseInt(document.getElementById("liveSpeakerCount").value, 10) || 1;
        const eagernessByCount = speakerCount <= 1 ? "low" : speakerCount === 2 ? "auto" : "high";
        const res = await fetch("/api/meeting/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: document.getElementById("liveTitle").value,
            note_template: readSelectValue("liveNoteTemplate", "liveNoteTemplateCustom") || "standard",
            source: document.getElementById("liveSource").value,
            speaker_count: speakerCount,
            vad_eagerness: eagernessByCount,
            language: readSelectValue("liveSourceLang", "liveSourceLangCustom") || "auto",
            target_language: readSelectValue("liveTargetLang", "liveTargetLangCustom") || "ko",
            enable_translation: document.getElementById("liveTranslate").checked,
          }),
        });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to start meeting");
      captionFeed.innerHTML = "";
      resetLiveAutoScroll();
      liveMemoViewer.textContent = "Meeting in progress... Notes will be generated automatically when stopped.";
      updateMeetingUI(true);
    } catch (err) {
      showNotice(err.message);
      updateMeetingUI(false);
    }
  });

  stopBtn.addEventListener("click", async () => {
    stopBtn.disabled = true;
    meetingStatus.textContent = "Stopping & generating notes...";
    try {
      const res = await fetch("/api/meeting/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          generate_memo: true,
          note_template: readSelectValue("liveNoteTemplate", "liveNoteTemplateCustom") || "standard",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to stop meeting");
      if (data.memo && data.memo.markdown) {
        setLiveMemo(data.memo.markdown);
      } else if (data.memo_error) {
        showNotice(`Meeting notes warning: ${data.memo_error}`);
        setLiveMemo("");
        liveMemoViewer.textContent = "Failed to generate meeting notes.";
      } else {
        setLiveMemo("");
        liveMemoViewer.textContent = "No speech detected; meeting notes were not generated.";
      }
      updateMeetingUI(false);
    } catch (err) {
      showNotice(err.message);
      updateMeetingUI(false);
    }
  });

  clearLiveBtn.addEventListener("click", () => {
    captionFeed.innerHTML = '<p class="empty-hint">Caption feed cleared.</p>';
    resetLiveAutoScroll();
  });

  copyLiveMemoBtn.addEventListener("click", async () => {
    if (!lastLiveMemoMarkdown) return;
    try {
      await navigator.clipboard.writeText(lastLiveMemoMarkdown);
      showNotice("Meeting notes copied to clipboard.");
    } catch {
      showNotice("Failed to copy to clipboard. Check browser clipboard permissions.");
    }
  });

  downloadLiveMemoBtn.addEventListener("click", () => {
    if (lastLiveMemoMarkdown) {
      const title = (document.getElementById("liveTitle").value || "meeting_notes").replace(/\s+/g, "_");
      downloadText(`${title}.md`, lastLiveMemoMarkdown);
    }
  });

  fileForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearNotice();
    const input = document.getElementById("audioFileInput");
    if (!input.files || !input.files[0]) {
      showNotice("Please select an audio file.");
      return;
    }

    const file = input.files[0];
    lastFileStem = file.name.replace(/\.[^.]+$/, "") || "transcript";
    const formData = new FormData();
    formData.append("file", file);
    formData.append("language", readSelectValue("fileSourceLang", "fileSourceLangCustom") || "auto");
    formData.append("target_language", readSelectValue("fileTargetLang", "fileTargetLangCustom") || "ko");
    formData.append("translate", String(document.getElementById("fileTranslate").checked));
    formData.append("summarize", String(document.getElementById("fileSummarize").checked));
    formData.append("note_template", readSelectValue("fileNoteTemplate", "fileNoteTemplateCustom") || "standard");
    const diarizeEnabled = document.getElementById("fileDiarize").checked;
    formData.append("diarize", String(diarizeEnabled));
    const numSpeakersVal = document.getElementById("fileNumSpeakers").value;
    if (diarizeEnabled && numSpeakersVal) {
      formData.append("num_speakers", numSpeakersVal);
    }

    fileSubmitBtn.disabled = true;
    fileStatus.textContent = "Transcribing...";

    try {
      const res = await fetch("/api/transcribe", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Transcription failed");

      fileResultFeed.innerHTML = "";
      const translations = data.translations || [];
      if (translations.length > 0) {
        translations.forEach((item) => appendCaption(fileResultFeed, item));
      } else if (data.transcript && Array.isArray(data.transcript.segments) && data.transcript.segments.length > 0) {
        data.transcript.segments.forEach((seg) => appendCaption(fileResultFeed, { segment: seg }));
      } else {
        const fallbackItem = document.createElement("div");
        fallbackItem.className = "caption-item";
        fallbackItem.textContent = data.transcript?.text || "(No speech detected)";
        fileResultFeed.appendChild(fallbackItem);
      }

      lastFileExports = data.exports || null;
      fileExportBtns.forEach((btn) => {
        btn.disabled = !lastFileExports;
      });

      if (data.memo && data.memo.markdown) {
        fileMemoViewer.textContent = data.memo.markdown;
        downloadFileMemoBtn.disabled = false;
      } else {
        fileMemoViewer.textContent = "Meeting notes were not requested.";
        downloadFileMemoBtn.disabled = true;
      }

      if (Array.isArray(data.notices) && data.notices.length > 0) {
        showNotice(data.notices.join(" | "));
      }
      const diaInfo = data.diarization
        ? ` · ${data.diarization.num_speakers} speaker(s)`
        : "";
      fileStatus.textContent = `Done (${data.transcript?.provider || ""}${diaInfo})`;
    } catch (err) {
      showNotice(err.message);
      fileStatus.textContent = "Error";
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
      downloadText(`${lastFileStem}_notes.md`, lastFileExports.markdown);
    }
  });

  settingsForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearNotice();
    settingsStatus.textContent = "Saving...";
    try {
      const payload = {
        openai_stt_model: readSelectValue("setOpenaiStt", "setOpenaiSttCustom"),
        openai_translate_model: readSelectValue("setOpenaiTranslate", "setOpenaiTranslateCustom"),
        openai_summary_model: readSelectValue("setOpenaiSummary", "setOpenaiSummaryCustom"),
        source_language: readSelectValue("setSourceLang", "setSourceLangCustom"),
        target_language: readSelectValue("setTargetLang", "setTargetLangCustom"),
        vad_silence_seconds: parseFloat(document.getElementById("setVadSilence").value),
        vad_max_utterance_seconds: parseFloat(document.getElementById("setVadMaxUtterance").value),
      };
      const res = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to save settings");
      populateSettingsUI(data.settings, data.presets, true);
      settingsStatus.textContent = "Saved (applied immediately)";
    } catch (err) {
      showNotice(err.message);
      settingsStatus.textContent = "Save Error";
    }
  });

  resetSettingsBtn.addEventListener("click", async () => {
    clearNotice();
    settingsStatus.textContent = "Restoring defaults...";
    try {
      const res = await fetch("/api/settings/reset", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to restore defaults");
      populateSettingsUI(data.settings, data.presets, true);
      settingsStatus.textContent = "Defaults restored";
    } catch (err) {
      showNotice(err.message);
      settingsStatus.textContent = "Reset Error";
    }
  });

  const historySearchInput = document.getElementById("historySearchInput");
  const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
  const historyList = document.getElementById("historyList");
  const historyDetailTitle = document.getElementById("historyDetailTitle");
  const historyDetailMeta = document.getElementById("historyDetailMeta");
  const historyExportBtns = document.querySelectorAll("[data-history-export]");
  const deleteHistoryBtn = document.getElementById("deleteHistoryBtn");
  const historySpeakerBar = document.getElementById("historySpeakerBar");
  const historySpeakerInputs = document.getElementById("historySpeakerInputs");
  const applySpeakerRenameBtn = document.getElementById("applySpeakerRenameBtn");
  const historyTranscriptFeed = document.getElementById("historyTranscriptFeed");
  const historyMemoViewer = document.getElementById("historyMemoViewer");

  let activeHistoryRecord = null;

  function renderHistoryDetail(record) {
    activeHistoryRecord = record;
    if (!record) {
      historyDetailTitle.textContent = "Select a saved meeting";
      historyDetailMeta.textContent = "";
      historySpeakerBar.classList.add("hidden");
      historyTranscriptFeed.innerHTML =
        '<p class="empty-hint">Choose a meeting from the left list to view its transcript, translations, and speakers.</p>';
      historyMemoViewer.textContent = "Meeting notes for the selected archive will appear here.";
      historyExportBtns.forEach((btn) => {
        btn.disabled = true;
      });
      deleteHistoryBtn.disabled = true;
      return;
    }

    historyDetailTitle.textContent = record.title || "Untitled Meeting";
    const metaParts = [
      record.source_type === "file" ? "Audio File" : "Live Meeting",
      (record.created_at || "").replace("T", " ").replace("Z", " UTC"),
      record.language ? `Lang: ${record.language}` : "",
    ].filter(Boolean);
    historyDetailMeta.textContent = metaParts.join(" · ");

    const exportsMap = record.exports || {};
    historyExportBtns.forEach((btn) => {
      const fmt = btn.dataset.historyExport;
      btn.disabled = !exportsMap[fmt];
    });
    deleteHistoryBtn.disabled = false;

    const speakers = Array.isArray(record.speakers) ? record.speakers : [];
    historySpeakerInputs.innerHTML = "";
    if (speakers.length > 0) {
      historySpeakerBar.classList.remove("hidden");
      speakers.forEach((spk) => {
        const chip = document.createElement("label");
        chip.className = "speaker-rename-chip";
        const span = document.createElement("span");
        span.textContent = `${spk} →`;
        const input = document.createElement("input");
        input.type = "text";
        input.value = spk;
        input.dataset.originalSpeaker = spk;
        chip.appendChild(span);
        chip.appendChild(input);
        historySpeakerInputs.appendChild(chip);
      });
    } else {
      historySpeakerBar.classList.add("hidden");
    }

    historyTranscriptFeed.innerHTML = "";
    const translations = Array.isArray(record.translations) ? record.translations : [];
    const segments = record.transcript && Array.isArray(record.transcript.segments) ? record.transcript.segments : [];
    if (translations.length > 0) {
      translations.forEach((item) => appendCaption(historyTranscriptFeed, item));
    } else if (segments.length > 0) {
      segments.forEach((seg) => appendCaption(historyTranscriptFeed, { segment: seg }));
    } else {
      const fallback = document.createElement("div");
      fallback.className = "caption-item";
      fallback.textContent = record.transcript?.text || "(No transcript segments)";
      historyTranscriptFeed.appendChild(fallback);
    }

    if (record.memo && record.memo.markdown) {
      historyMemoViewer.textContent = record.memo.markdown;
    } else {
      historyMemoViewer.textContent = "No meeting notes were saved for this record.";
    }
  }

  async function openHistoryRecord(recordId) {
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(recordId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load meeting record");
      renderHistoryDetail(data);
      historyList.querySelectorAll(".history-item").forEach((el) => {
        el.classList.toggle("active", el.dataset.recordId === recordId);
      });
    } catch (err) {
      showNotice(err.message);
    }
  }

  async function loadHistory(query = "") {
    try {
      const params = new URLSearchParams();
      if (query && query.trim()) params.set("q", query.trim());
      const res = await fetch(`/api/history${params.toString() ? `?${params.toString()}` : ""}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load meeting history");

      const items = Array.isArray(data.items) ? data.items : [];
      historyList.innerHTML = "";
      if (items.length === 0) {
        const empty = document.createElement("p");
        empty.className = "empty-hint";
        empty.textContent = query
          ? "No saved meetings match your search."
          : "No saved meetings yet. Completed live meetings and audio transcriptions are archived here automatically.";
        historyList.appendChild(empty);
        return;
      }

      items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-item";
        btn.dataset.recordId = item.id;
        if (activeHistoryRecord && activeHistoryRecord.id === item.id) {
          btn.classList.add("active");
        }

        const titleEl = document.createElement("div");
        titleEl.className = "history-item-title";
        titleEl.textContent = item.title;

        const metaEl = document.createElement("div");
        metaEl.className = "history-item-meta";
        const typeSpan = document.createElement("span");
        const spkCount = Array.isArray(item.speakers) && item.speakers.length ? ` · ${item.speakers.length} spk` : "";
        typeSpan.textContent = `${item.source_type === "file" ? "File" : "Live"}${spkCount}`;
        const dateSpan = document.createElement("span");
        dateSpan.textContent = (item.created_at || "").slice(0, 16).replace("T", " ");
        metaEl.appendChild(typeSpan);
        metaEl.appendChild(dateSpan);

        btn.appendChild(titleEl);
        btn.appendChild(metaEl);

        if (item.preview) {
          const prevEl = document.createElement("div");
          prevEl.className = "history-item-preview";
          prevEl.textContent = item.preview;
          btn.appendChild(prevEl);
        }

        btn.addEventListener("click", () => openHistoryRecord(item.id));
        historyList.appendChild(btn);
      });
    } catch (err) {
      showNotice(err.message);
    }
  }

  refreshHistoryBtn.addEventListener("click", () => {
    loadHistory(historySearchInput.value);
  });

  let historySearchTimer = null;
  historySearchInput.addEventListener("input", () => {
    if (historySearchTimer) clearTimeout(historySearchTimer);
    historySearchTimer = setTimeout(() => loadHistory(historySearchInput.value), 200);
  });

  applySpeakerRenameBtn.addEventListener("click", async () => {
    if (!activeHistoryRecord) return;
    const mapping = {};
    historySpeakerInputs.querySelectorAll("input[data-original-speaker]").forEach((inp) => {
      const orig = inp.dataset.originalSpeaker;
      const next = inp.value.trim();
      if (orig && next && orig !== next) {
        mapping[orig] = next;
      }
    });
    if (Object.keys(mapping).length === 0) {
      showNotice("Edit at least one speaker name before applying.");
      return;
    }
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(activeHistoryRecord.id)}/speakers`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mapping }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to rename speakers");
      renderHistoryDetail(data);
      loadHistory(historySearchInput.value);
      showNotice("Speaker names updated and saved.");
    } catch (err) {
      showNotice(err.message);
    }
  });

  deleteHistoryBtn.addEventListener("click", async () => {
    if (!activeHistoryRecord) return;
    const targetId = activeHistoryRecord.id;
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(targetId)}`, { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to delete record");
      renderHistoryDetail(null);
      loadHistory(historySearchInput.value);
      showNotice("Saved meeting deleted.");
    } catch (err) {
      showNotice(err.message);
    }
  });

  historyExportBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!activeHistoryRecord || !activeHistoryRecord.exports) return;
      const fmt = btn.dataset.historyExport;
      const content = activeHistoryRecord.exports[fmt];
      if (!content) return;
      const stem = (activeHistoryRecord.title || "meeting").replace(/\s+/g, "_");
      const ext = fmt === "markdown" ? "md" : fmt;
      downloadText(`${stem}.${ext}`, content);
    });
  });

  refreshModelsBtn.addEventListener("click", async () => {
    settingsStatus.textContent = "Refreshing OpenAI models...";
    await loadSettings(false, true, true);
  });

  loadHealth();
  loadSettings(true);
  connectWebSocket();
})();
