/* ============================================================
   WLIB — Frontend Application Controller
   ============================================================ */

(() => {
  "use strict";

  const state = {
    config: null,
    articles: [],
    filteredArticles: [],
    activeArticle: null,
    activeTab: "preview",
    isGenerating: false,
    activeJobId: null,
    eventSource: null,
    timerInterval: null,
    liveStartMs: 0,
    liveSections: [],
    liveCompletedIds: new Set(),
    originalMarkdown: "",
  };

  const els = {
    html: document.documentElement,
    sidebar: document.getElementById("sidebar"),
    sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
    brandHomeLink: document.getElementById("brandHomeLink"),
    newDraftBtn: document.getElementById("newDraftBtn"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    themeIconSun: document.getElementById("themeIconSun"),
    themeIconMoon: document.getElementById("themeIconMoon"),
    dotGroq: document.getElementById("dotGroq"),
    dotTavily: document.getElementById("dotTavily"),
    dotUnsplash: document.getElementById("dotUnsplash"),
    modelTag: document.getElementById("modelTag"),

    generateForm: document.getElementById("generateForm"),
    topicInput: document.getElementById("topicInput"),
    researchModeSelect: document.getElementById("researchModeSelect"),
    toneSelect: document.getElementById("toneSelect"),
    enableImagesToggle: document.getElementById("enableImagesToggle"),
    imageCountWrap: document.getElementById("imageCountWrap"),
    maxImagesSelect: document.getElementById("maxImagesSelect"),
    generateBtn: document.getElementById("generateBtn"),
    generateBtnText: document.getElementById("generateBtnText"),

    libraryCount: document.getElementById("libraryCount"),
    librarySearch: document.getElementById("librarySearch"),
    libraryList: document.getElementById("libraryList"),

    emptyView: document.getElementById("emptyView"),
    liveView: document.getElementById("liveView"),
    articleView: document.getElementById("articleView"),

    liveStatusPill: document.getElementById("liveStatusPill"),
    liveStatusText: document.getElementById("liveStatusText"),
    liveTimer: document.getElementById("liveTimer"),
    liveTopicTitle: document.getElementById("liveTopicTitle"),
    pipelineStepper: document.getElementById("pipelineStepper"),
    stepRouteDetail: document.getElementById("stepRouteDetail"),
    stepResearchDetail: document.getElementById("stepResearchDetail"),
    stepOutlineDetail: document.getElementById("stepOutlineDetail"),
    stepWriteDetail: document.getElementById("stepWriteDetail"),
    stepPublishDetail: document.getElementById("stepPublishDetail"),
    liveSectionsBadge: document.getElementById("liveSectionsBadge"),
    liveSectionsList: document.getElementById("liveSectionsList"),
    liveActivityFeed: document.getElementById("liveActivityFeed"),
    liveSourcesBlock: document.getElementById("liveSourcesBlock"),
    liveSourcesList: document.getElementById("liveSourcesList"),
    liveErrorBanner: document.getElementById("liveErrorBanner"),

    articleTitle: document.getElementById("articleTitle"),
    articleMeta: document.getElementById("articleMeta"),
    copyMdBtn: document.getElementById("copyMdBtn"),
    downloadMdLink: document.getElementById("downloadMdLink"),
    downloadHtmlLink: document.getElementById("downloadHtmlLink"),
    openHtmlLink: document.getElementById("openHtmlLink"),
    deleteArticleBtn: document.getElementById("deleteArticleBtn"),

    tabPreview: document.getElementById("tabPreview"),
    tabMarkdown: document.getElementById("tabMarkdown"),
    tabSources: document.getElementById("tabSources"),
    articlePaper: document.getElementById("articlePaper"),

    markdownEditor: document.getElementById("markdownEditor"),
    unsavedBadge: document.getElementById("unsavedBadge"),
    revertMdBtn: document.getElementById("revertMdBtn"),
    saveMdBtn: document.getElementById("saveMdBtn"),

    planOverview: document.getElementById("planOverview"),
    planOutlineList: document.getElementById("planOutlineList"),
    evidenceCountBadge: document.getElementById("evidenceCountBadge"),
    evidenceList: document.getElementById("evidenceList"),
    mediaCountBadge: document.getElementById("mediaCountBadge"),
    mediaList: document.getElementById("mediaList"),

    toast: document.getElementById("toast"),
  };

  // ============================================================
  // UTILITIES
  // ============================================================

  let toastTimer = null;
  function showToast(message) {
    els.toast.textContent = message;
    els.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.toast.classList.add("hidden");
    }, 2600);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDate(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return iso;
    return date.toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
      year: "numeric",
    });
  }

  function formatClock(ms) {
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const secs = String(totalSec % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }

  function extractDomain(url) {
    try {
      return new URL(url).hostname.replace(/^www\./, "");
    } catch {
      return url || "";
    }
  }

  function shortModelName(model) {
    if (!model) return "Groq";
    const parts = String(model).split("/");
    return parts[parts.length - 1];
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  // ============================================================
  // THEME & NAVIGATION
  // ============================================================

  function applyTheme(theme) {
    els.html.setAttribute("data-theme", theme);
    localStorage.setItem("wlib_theme", theme);
    const isDark = theme === "dark";
    els.themeIconSun.classList.toggle("hidden", !isDark);
    els.themeIconMoon.classList.toggle("hidden", isDark);
  }

  function initTheme() {
    const saved = localStorage.getItem("wlib_theme");
    applyTheme(saved === "dark" ? "dark" : "light");
  }

  function setWorkspaceView(viewName) {
    els.emptyView.classList.toggle("hidden", viewName !== "empty");
    els.liveView.classList.toggle("hidden", viewName !== "live");
    els.articleView.classList.toggle("hidden", viewName !== "article");
  }

  function setArticleTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    els.tabPreview.classList.toggle("hidden", tabName !== "preview");
    els.tabMarkdown.classList.toggle("hidden", tabName !== "markdown");
    els.tabSources.classList.toggle("hidden", tabName !== "sources");
  }

  function closeMobileSidebar() {
    els.sidebar.classList.remove("open");
  }

  // ============================================================
  // CONFIG & LIBRARY
  // ============================================================

  async function loadConfig() {
    try {
      const cfg = await apiJson("/api/config");
      state.config = cfg;
      els.modelTag.textContent = shortModelName(cfg.model);
      els.dotGroq.className = "dot dot-ok";
      els.dotTavily.className = `dot ${cfg.tavily_available ? "dot-ok" : "dot-off"}`;
      els.dotUnsplash.className = `dot ${cfg.unsplash_available ? "dot-ok" : "dot-off"}`;

      if (!cfg.unsplash_available) {
        els.enableImagesToggle.checked = false;
        els.enableImagesToggle.disabled = true;
      } else {
        els.enableImagesToggle.checked = Boolean(cfg.default_enable_images);
      }

      if (cfg.default_max_images) {
        els.maxImagesSelect.value = String(Math.min(4, Math.max(1, cfg.default_max_images)));
      }
      syncImageCountState();
    } catch (err) {
      showToast(err.message);
    }
  }

  function syncImageCountState() {
    const enabled = els.enableImagesToggle.checked && !els.enableImagesToggle.disabled;
    els.imageCountWrap.classList.toggle("disabled", !enabled);
  }

  async function loadArticles(selectId = null) {
    try {
      const data = await apiJson("/api/articles");
      state.articles = data.articles || [];
      filterAndRenderLibrary();

      if (selectId) {
        await openArticle(selectId);
      } else if (!state.activeArticle && !state.isGenerating) {
        if (state.articles.length > 0) {
          await openArticle(state.articles[0].id);
        } else {
          setWorkspaceView("empty");
        }
      }
    } catch (err) {
      els.libraryList.innerHTML = `<div class="library-empty">${escapeHtml(err.message)}</div>`;
    }
  }

  function filterAndRenderLibrary() {
    const q = els.librarySearch.value.trim().toLowerCase();
    state.filteredArticles = q
      ? state.articles.filter(
          (a) =>
            a.title.toLowerCase().includes(q) ||
            a.topic.toLowerCase().includes(q)
        )
      : state.articles;

    els.libraryCount.textContent = String(state.articles.length);

    if (state.filteredArticles.length === 0) {
      els.libraryList.innerHTML = q
        ? `<div class="library-empty">No matching articles.</div>`
        : `<div class="library-empty">No articles yet. Enter a topic above to generate one.</div>`;
      return;
    }

    const activeId = state.activeArticle?.id;
    els.libraryList.innerHTML = state.filteredArticles
      .map((item) => {
        const isActive = item.id === activeId;
        const photoLabel = item.image_count === 1 ? "1 photo" : `${item.image_count} photos`;
        return `
          <button type="button" class="library-item ${isActive ? "active" : ""}" data-id="${escapeHtml(item.id)}" role="listitem">
            <div class="library-item-title">${escapeHtml(item.title)}</div>
            <div class="library-item-meta">
              <span>${escapeHtml(formatDate(item.created_at))}</span>
              <span>·</span>
              <span>${item.word_count.toLocaleString()} words</span>
              ${item.image_count > 0 ? `<span>·</span><span>${photoLabel}</span>` : ""}
            </div>
          </button>
        `;
      })
      .join("");
  }

  // ============================================================
  // ARTICLE VIEWER & EDITOR
  // ============================================================

  async function openArticle(articleId) {
    try {
      const detail = await apiJson(`/api/articles/${encodeURIComponent(articleId)}`);
      state.activeArticle = detail;
      state.originalMarkdown = detail.markdown;

      renderArticle(detail);
      filterAndRenderLibrary();
      setWorkspaceView("article");
      closeMobileSidebar();
    } catch (err) {
      showToast(err.message);
    }
  }

  function renderArticle(article) {
    els.articleTitle.textContent = article.title;

    const metaParts = [
      `${article.word_count.toLocaleString()} words`,
      `${article.reading_minutes} min read`,
    ];
    if (article.image_count > 0) {
      metaParts.push(article.image_count === 1 ? "1 photo" : `${article.image_count} photos`);
    }
    if (article.created_at) {
      metaParts.push(formatDate(article.created_at));
    }
    els.articleMeta.innerHTML = metaParts
      .map((part) => `<span>${escapeHtml(part)}</span>`)
      .join("<span>·</span>");

    const encodedId = encodeURIComponent(article.id);
    els.downloadMdLink.href = `/api/articles/${encodedId}/download/md`;
    els.downloadHtmlLink.href = `/api/articles/${encodedId}/download/html`;
    els.openHtmlLink.href = `/api/articles/${encodedId}/download/html?view=1`;

    els.articlePaper.innerHTML = article.html_body || "<p>No content available.</p>";

    // Ensure external links inside preview open safely in a new tab.
    els.articlePaper.querySelectorAll("a[href^='http']").forEach((a) => {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    });

    els.markdownEditor.value = article.markdown || "";
    updateEditorDirtyState();

    renderSourcesAndPlan(article.metadata || {});
  }

  function renderSourcesAndPlan(meta) {
    const plan = meta.plan || {};
    const routing = meta.routing || {};
    const tasks = Array.isArray(plan.tasks) ? plan.tasks : [];

    const chips = [];
    if (meta.audience) chips.push(`<span class="meta-chip"><strong>Audience</strong> ${escapeHtml(meta.audience)}</span>`);
    if (meta.tone) chips.push(`<span class="meta-chip"><strong>Tone</strong> ${escapeHtml(meta.tone)}</span>`);
    if (routing.mode) chips.push(`<span class="meta-chip"><strong>Mode</strong> ${escapeHtml(routing.mode)}</span>`);
    if (meta.duration_seconds) chips.push(`<span class="meta-chip"><strong>Generated</strong> ${meta.duration_seconds}s</span>`);
    els.planOverview.innerHTML = chips.join("");

    if (tasks.length === 0) {
      els.planOutlineList.innerHTML = `<li class="muted-placeholder">No section outline recorded.</li>`;
    } else {
      els.planOutlineList.innerHTML = tasks
        .map((task, idx) => `
          <li class="outline-item">
            <div class="outline-item-head">
              <span class="outline-item-title">${idx + 1}. ${escapeHtml(task.title || "Section")}</span>
              ${task.target_words ? `<span class="outline-words">${task.target_words} words</span>` : ""}
            </div>
            ${task.goal ? `<div class="outline-goal">${escapeHtml(task.goal)}</div>` : ""}
          </li>
        `)
        .join("");
    }

    const evidence = Array.isArray(meta.evidence) ? meta.evidence : [];
    els.evidenceCountBadge.textContent = String(evidence.length);
    if (evidence.length === 0) {
      els.evidenceList.innerHTML = `<div class="muted-placeholder">No external web sources used.</div>`;
    } else {
      els.evidenceList.innerHTML = evidence
        .map((src) => `
          <div class="evidence-item">
            <a class="evidence-title" href="${escapeHtml(src.url || "#")}" target="_blank" rel="noopener noreferrer">
              ${escapeHtml(src.title || src.url || "Source")}
            </a>
            <div class="evidence-domain">${escapeHtml(extractDomain(src.url))}</div>
          </div>
        `)
        .join("");
    }

    const images = Array.isArray(meta.retrieved_images) ? meta.retrieved_images : [];
    els.mediaCountBadge.textContent = String(images.length);
    if (images.length === 0) {
      els.mediaList.innerHTML = `<div class="muted-placeholder">No photographs included.</div>`;
    } else {
      els.mediaList.innerHTML = images
        .map((img) => `
          <div class="media-item">
            <img class="media-thumb" src="${escapeHtml(img.image_url || "")}" alt="${escapeHtml(img.query || "Photo")}" loading="lazy" />
            <div class="media-info">
              <div class="media-query">${escapeHtml(img.query || "Unsplash photo")}</div>
              <div class="media-credit">
                Photo by <a href="${escapeHtml(img.photographer_url || "#")}" target="_blank" rel="noopener noreferrer">${escapeHtml(img.photographer || "Photographer")}</a>
                on <a href="${escapeHtml(img.photo_page || "#")}" target="_blank" rel="noopener noreferrer">Unsplash</a>
              </div>
            </div>
          </div>
        `)
        .join("");
    }
  }

  function updateEditorDirtyState() {
    const dirty = els.markdownEditor.value !== state.originalMarkdown;
    els.unsavedBadge.classList.toggle("hidden", !dirty);
    els.revertMdBtn.classList.toggle("hidden", !dirty);
    els.saveMdBtn.disabled = !dirty;
  }

  async function saveMarkdownEdits() {
    if (!state.activeArticle) return;
    els.saveMdBtn.disabled = true;
    els.saveMdBtn.textContent = "Saving...";
    try {
      const updated = await apiJson(
        `/api/articles/${encodeURIComponent(state.activeArticle.id)}`,
        {
          method: "PUT",
          body: JSON.stringify({ markdown: els.markdownEditor.value }),
        }
      );
      state.activeArticle = updated;
      state.originalMarkdown = updated.markdown;
      renderArticle(updated);
      await loadArticles(updated.id);
      showToast("Saved and rebuilt HTML");
    } catch (err) {
      showToast(err.message);
    } finally {
      els.saveMdBtn.textContent = "Save & Rebuild HTML";
      updateEditorDirtyState();
    }
  }

  async function deleteActiveArticle() {
    if (!state.activeArticle) return;
    const title = state.activeArticle.title;
    if (!window.confirm(`Delete "${title}"? This removes the saved files from output/.`)) {
      return;
    }

    try {
      const deletedId = state.activeArticle.id;
      await apiJson(`/api/articles/${encodeURIComponent(deletedId)}`, { method: "DELETE" });
      state.activeArticle = null;
      await loadArticles();
      showToast("Article deleted");
    } catch (err) {
      showToast(err.message);
    }
  }

  // ============================================================
  // LIVE GENERATION PIPELINE
  // ============================================================

  function resetLiveView(topic) {
    state.liveSections = [];
    state.liveCompletedIds = new Set();

    els.liveTopicTitle.textContent = topic;
    els.liveStatusPill.className = "live-pill";
    els.liveStatusText.textContent = "Running";
    els.liveTimer.textContent = "00:00";
    els.liveErrorBanner.classList.add("hidden");
    els.liveErrorBanner.textContent = "";

    els.liveSectionsBadge.textContent = "0 / 0";
    els.liveSectionsList.innerHTML = `<div class="muted-placeholder">Waiting for editorial outline...</div>`;
    els.liveActivityFeed.innerHTML = "";
    els.liveSourcesBlock.classList.add("hidden");
    els.liveSourcesList.innerHTML = "";

    const stepDetails = {
      route: "Analyzing topic",
      research: "Pending",
      outline: "Pending",
      write: "Pending",
      publish: "Pending",
    };

    els.pipelineStepper.querySelectorAll(".step").forEach((el) => {
      const key = el.dataset.step;
      el.classList.remove("active", "done");
      if (key === "route") el.classList.add("active");
    });

    els.stepRouteDetail.textContent = stepDetails.route;
    els.stepResearchDetail.textContent = stepDetails.research;
    els.stepOutlineDetail.textContent = stepDetails.outline;
    els.stepWriteDetail.textContent = stepDetails.write;
    els.stepPublishDetail.textContent = stepDetails.publish;
  }

  function setStepState(stepKey, mode, detailText) {
    const el = els.pipelineStepper.querySelector(`.step[data-step="${stepKey}"]`);
    if (!el) return;
    el.classList.remove("active", "done");
    if (mode === "active") el.classList.add("active");
    if (mode === "done") el.classList.add("done");
    const detailEl = el.querySelector(".step-detail");
    if (detailEl && detailText) detailEl.textContent = detailText;
  }

  function appendActivity(timestamp, message) {
    const row = document.createElement("div");
    row.className = "activity-row";
    row.innerHTML = `
      <span class="activity-time">${escapeHtml(timestamp || "--:--:--")}</span>
      <span class="activity-msg">${escapeHtml(message)}</span>
    `;
    els.liveActivityFeed.prepend(row);
  }

  function renderLiveSections() {
    const total = state.liveSections.length;
    const done = state.liveCompletedIds.size;
    els.liveSectionsBadge.textContent = `${done} / ${total}`;

    if (total === 0) return;

    els.liveSectionsList.innerHTML = state.liveSections
      .map((sec, idx) => {
        const isDone = state.liveCompletedIds.has(sec.id);
        return `
          <div class="section-row">
            <div class="section-row-left">
              <span class="section-num">${idx + 1}</span>
              <span class="section-row-title">${escapeHtml(sec.title)}</span>
            </div>
            <span class="section-state ${isDone ? "done" : "writing"}">
              ${isDone ? "Done" : "Writing"}
            </span>
          </div>
        `;
      })
      .join("");
  }

  function startLiveTimer() {
    stopLiveTimer();
    state.liveStartMs = Date.now();
    state.timerInterval = setInterval(() => {
      els.liveTimer.textContent = formatClock(Date.now() - state.liveStartMs);
    }, 500);
  }

  function stopLiveTimer() {
    if (state.timerInterval) {
      clearInterval(state.timerInterval);
      state.timerInterval = null;
    }
  }

  function setGeneratingLock(running) {
    state.isGenerating = running;
    els.generateBtn.disabled = running;
    els.generateBtnText.textContent = running ? "Generating..." : "Generate Article";
  }

  function closeEventSource() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  async function startGeneration(e) {
    e.preventDefault();
    if (state.isGenerating) return;

    const topic = els.topicInput.value.trim();
    if (!topic) {
      els.topicInput.focus();
      return;
    }

    setGeneratingLock(true);
    resetLiveView(topic);
    setWorkspaceView("live");
    startLiveTimer();
    closeMobileSidebar();

    try {
      const payload = {
        topic,
        research_mode: els.researchModeSelect.value,
        tone: els.toneSelect.value,
        enable_images: els.enableImagesToggle.checked,
        max_images: Number(els.maxImagesSelect.value || 3),
      };

      const job = await apiJson("/api/generate", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      state.activeJobId = job.job_id;
      listenToJobEvents(job.job_id);
    } catch (err) {
      stopLiveTimer();
      setGeneratingLock(false);
      els.liveStatusPill.className = "live-pill is-error";
      els.liveStatusText.textContent = "Failed";
      els.liveErrorBanner.textContent = err.message;
      els.liveErrorBanner.classList.remove("hidden");
    }
  }

  function listenToJobEvents(jobId) {
    closeEventSource();
    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    state.eventSource = es;

    const handleEvent = (rawEvent) => {
      const ev = JSON.parse(rawEvent.data);
      const data = ev.data || {};
      const ts = ev.timestamp;

      switch (ev.type) {
        case "started":
          appendActivity(ts, `Started pipeline for "${data.topic}"`);
          break;

        case "router": {
          const needs = Boolean(data.needs_research);
          setStepState("route", "done", needs ? "Web search" : "Closed-book");
          if (needs) {
            setStepState("research", "active", "Searching web...");
            appendActivity(ts, `Routing selected web research (${(data.queries || []).length} queries)`);
          } else {
            setStepState("research", "done", "Skipped");
            setStepState("outline", "active", "Planning sections...");
            appendActivity(ts, "Routing selected closed-book synthesis");
          }
          break;
        }

        case "research": {
          const count = data.count || 0;
          setStepState("research", "done", `${count} sources`);
          setStepState("outline", "active", "Planning sections...");
          appendActivity(ts, `Collected ${count} web references`);

          const sources = data.sources || [];
          if (sources.length > 0) {
            els.liveSourcesBlock.classList.remove("hidden");
            els.liveSourcesList.innerHTML = sources
              .slice(0, 6)
              .map(
                (s) => `
                  <li>
                    <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">
                      ${escapeHtml(s.title || extractDomain(s.url))}
                    </a>
                  </li>
                `
              )
              .join("");
          }
          break;
        }

        case "orchestrator": {
          const tasks = data.tasks || [];
          state.liveSections = tasks;
          renderLiveSections();
          setStepState("outline", "done", `${tasks.length} sections`);
          setStepState("write", "active", `0 / ${tasks.length} drafted`);
          if (data.blog_title) {
            els.liveTopicTitle.textContent = data.blog_title;
          }
          appendActivity(ts, `Editorial outline ready (${tasks.length} sections)`);
          break;
        }

        case "writer_done": {
          if (data.id !== undefined) {
            state.liveCompletedIds.add(data.id);
          }
          renderLiveSections();
          const doneCount = data.completed_count || state.liveCompletedIds.size;
          const totalCount = data.total_count || state.liveSections.length;
          setStepState("write", "active", `${doneCount} / ${totalCount} drafted`);
          appendActivity(ts, `Drafted section: ${data.title}`);
          if (totalCount > 0 && doneCount >= totalCount) {
            setStepState("write", "done", `${doneCount} sections`);
            setStepState("publish", "active", "Editing article...");
          }
          break;
        }

        case "reducer":
          setStepState("write", "done", `${state.liveSections.length} sections`);
          setStepState("publish", "active", "Assembling & media...");
          appendActivity(ts, "Compiled coherent draft");
          break;

        case "image_planner":
          setStepState("publish", "active", `Searching ${data.count || 0} photos...`);
          appendActivity(ts, `Planned ${data.count || 0} Unsplash photo queries`);
          break;

        case "image_generator":
          setStepState("publish", "active", `Added ${data.count || 0} photos`);
          appendActivity(ts, `Inserted ${data.count || 0} Unsplash photographs`);
          break;

        case "completed":
          setStepState("publish", "done", "Published");
          els.liveStatusPill.className = "live-pill is-done";
          els.liveStatusText.textContent = "Completed";
          appendActivity(ts, `Published (${data.word_count} words in ${data.duration_seconds}s)`);
          stopLiveTimer();
          closeEventSource();
          setGeneratingLock(false);
          setTimeout(async () => {
            await loadArticles(data.article_id);
            setArticleTab("preview");
            showToast("Article published");
          }, 600);
          break;

        case "error":
          els.liveStatusPill.className = "live-pill is-error";
          els.liveStatusText.textContent = "Error";
          els.liveErrorBanner.textContent = data.message || "Generation failed.";
          els.liveErrorBanner.classList.remove("hidden");
          appendActivity(ts, `Error: ${data.message || "Generation failed"}`);
          stopLiveTimer();
          closeEventSource();
          setGeneratingLock(false);
          break;
      }
    };

    [
      "started",
      "router",
      "research",
      "orchestrator",
      "writer_done",
      "reducer",
      "image_planner",
      "image_generator",
      "completed",
      "error",
    ].forEach((eventName) => {
      es.addEventListener(eventName, handleEvent);
    });

    es.onerror = () => {
      if (state.isGenerating) {
        // EventSource will retry automatically unless closed; check snapshot if needed.
      }
    };
  }

  // ============================================================
  // EVENT BINDINGS
  // ============================================================

  function bindEvents() {
    els.themeToggleBtn.addEventListener("click", () => {
      const next = els.html.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });

    els.sidebarToggleBtn.addEventListener("click", () => {
      els.sidebar.classList.toggle("open");
    });

    els.newDraftBtn.addEventListener("click", () => {
      if (state.isGenerating) return;
      state.activeArticle = null;
      filterAndRenderLibrary();
      setWorkspaceView("empty");
      els.topicInput.focus();
      closeMobileSidebar();
    });

    els.brandHomeLink.addEventListener("click", (e) => {
      e.preventDefault();
      if (!state.isGenerating && state.articles.length > 0) {
        openArticle(state.articles[0].id);
      } else if (!state.isGenerating) {
        setWorkspaceView("empty");
      }
    });

    els.enableImagesToggle.addEventListener("change", syncImageCountState);
    els.generateForm.addEventListener("submit", startGeneration);

    els.topicInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        els.generateForm.requestSubmit();
      }
    });

    document.querySelectorAll(".topic-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        els.topicInput.value = chip.dataset.topic || "";
        els.topicInput.focus();
      });
    });

    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        els.topicInput.value = card.dataset.topic || "";
        els.topicInput.focus();
      });
    });

    els.librarySearch.addEventListener("input", filterAndRenderLibrary);

    els.libraryList.addEventListener("click", (e) => {
      const btn = e.target.closest(".library-item");
      if (!btn || state.isGenerating) return;
      openArticle(btn.dataset.id);
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setArticleTab(btn.dataset.tab));
    });

    els.copyMdBtn.addEventListener("click", async () => {
      if (!state.activeArticle) return;
      try {
        await navigator.clipboard.writeText(els.markdownEditor.value);
        showToast("Markdown copied");
      } catch {
        showToast("Clipboard unavailable");
      }
    });

    els.markdownEditor.addEventListener("input", updateEditorDirtyState);

    els.revertMdBtn.addEventListener("click", () => {
      els.markdownEditor.value = state.originalMarkdown;
      updateEditorDirtyState();
    });

    els.saveMdBtn.addEventListener("click", saveMarkdownEdits);
    els.deleteArticleBtn.addEventListener("click", deleteActiveArticle);
  }

  // ============================================================
  // INIT
  // ============================================================

  async function init() {
    initTheme();
    bindEvents();
    await loadConfig();
    await loadArticles();
  }

  init();
})();
