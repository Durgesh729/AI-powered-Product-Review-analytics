const SESSION_ID = "default";
let currentAnalysis = null;
let lastInsightsMarkdown = "";

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
function escapeHtml(val) {
    if (val === null || val === undefined) return "";
    return String(val)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function renderSimpleMarkdown(md) {
    const safe = escapeHtml(md || "");
    const lines = safe.split("\n");
    let html = "";
    let listStack = [];

    const closeListsTo = (targetDepth) => {
        while (listStack.length > targetDepth) {
            const tag = listStack.pop();
            html += `</${tag}>`;
        }
    };

    for (const rawLine of lines) {
        const indent = rawLine.search(/\S/);
        const line = rawLine.trim();

        if (line.startsWith("#### ")) {
            closeListsTo(0);
            html += `<h4>${formatInline(line.slice(5))}</h4>`;
        } else if (line.startsWith("### ")) {
            closeListsTo(0);
            html += `<h3>${formatInline(line.slice(4))}</h3>`;
        } else if (line.startsWith("## ")) {
            closeListsTo(0);
            html += `<h2>${formatInline(line.slice(3))}</h2>`;
        } else if (line === "---" || line === "***") {
            closeListsTo(0);
            html += `<hr class="report-divider" />`;
        } else if (line.startsWith("&gt; ")) {
            closeListsTo(0);
            html += `<blockquote>${formatInline(line.slice(5))}</blockquote>`;
        } else if (/^[-*]\s+/.test(line)) {
            const depth = indent >= 2 ? 2 : 1;
            if (listStack.length > depth) {
                closeListsTo(depth);
            }
            while (listStack.length < depth) {
                html += "<ul>";
                listStack.push("ul");
            }
            html += `<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`;
        } else if (/^\d+\.\s+/.test(line)) {
            const depth = indent >= 2 ? 2 : 1;
            if (listStack.length > depth) {
                closeListsTo(depth);
            }
            while (listStack.length < depth) {
                html += "<ol>";
                listStack.push("ol");
            }
            html += `<li>${formatInline(line.replace(/^\d+\.\s+/, ""))}</li>`;
        } else if (line === "") {
            closeListsTo(0);
        } else {
            closeListsTo(0);
            html += `<p>${formatInline(line)}</p>`;
        }
    }
    closeListsTo(0);
    return html;
}

function formatInline(text) {
    return text
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function showLoader(text) {
    document.getElementById("global-loader-text").innerText = text || "Processing...";
    document.getElementById("global-loader").classList.remove("hidden");
    document.getElementById("global-error").classList.add("hidden");
}

function hideLoader() {
    document.getElementById("global-loader").classList.add("hidden");
}

function showError(msg) {
    const box = document.getElementById("global-error");
    box.innerText = msg;
    box.classList.remove("hidden");
}

function toggleSidebar() {
    document.getElementById("sidebar").classList.toggle("open");
}

function enterWorkspace(targetTab = "overview") {
    const landing = document.getElementById("landing-view");
    const workspace = document.getElementById("workspace-view");

    const activateWorkspace = () => {
        if (landing) {
            landing.classList.add("hidden");
            landing.classList.remove("is-leaving");
        }
        if (workspace) {
            workspace.classList.remove("hidden");
        }
        const navBtn = document.querySelector(`.nav-item[data-tab="${targetTab}"]`);
        switchTab(targetTab, navBtn);
        window.scrollTo({ top: 0, behavior: "smooth" });
        if (!currentAnalysis) {
            runDatasetAnalysis();
        }
    };

    if (landing && !landing.classList.contains("hidden")) {
        landing.classList.add("is-leaving");
        setTimeout(activateWorkspace, 240);
    } else {
        activateWorkspace();
    }
}

function returnToLanding() {
    const landing = document.getElementById("landing-view");
    const workspace = document.getElementById("workspace-view");
    if (workspace) workspace.classList.add("hidden");
    if (landing) landing.classList.remove("hidden", "is-leaving");
    window.scrollTo({ top: 0, behavior: "smooth" });
}

function initInteractiveHoverEffects() {
    // Spotlight glow tracking on capability cards
    document.querySelectorAll(".feature-card").forEach(card => {
        card.addEventListener("mousemove", (e) => {
            const rect = card.getBoundingClientRect();
            card.style.setProperty("--mx", `${e.clientX - rect.left}px`);
            card.style.setProperty("--my", `${e.clientY - rect.top}px`);
        });
    });

    // Subtle 3D perspective tilt on hero dashboard preview
    const preview = document.getElementById("hero-preview-card");
    if (preview) {
        preview.addEventListener("mousemove", (e) => {
            const rect = preview.getBoundingClientRect();
            const px = (e.clientX - rect.left) / rect.width - 0.5;
            const py = (e.clientY - rect.top) / rect.height - 0.5;
            preview.style.transform = `rotateX(${(-py * 5).toFixed(2)}deg) rotateY(${(px * 6).toFixed(2)}deg) translateY(-6px)`;
        });
        preview.addEventListener("mouseleave", () => {
            preview.style.transform = "";
        });
    }
}

function switchTab(tabId, btnEl) {
    document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    if (btnEl) btnEl.classList.add("active");
    const panel = document.getElementById(`tab-${tabId}`);
    if (panel) panel.classList.add("active");
    document.getElementById("sidebar").classList.remove("open");
    if (tabId === "rag" && currentAnalysis) {
        warmRagIndexStatus();
    }
}

function getLlmConfigPayload() {
    const provEl = document.getElementById("llm-provider");
    const keyEl = document.getElementById("llm-api-key");
    const modelEl = document.getElementById("llm-model");
    if (!provEl) return {};
    return {
        llm_provider: provEl.value,
        llm_api_key: keyEl ? (keyEl.value.trim() || null) : null,
        llm_model: modelEl ? (modelEl.value.trim() || null) : null,
    };
}

function sentimentBadge(sent) {
    const s = String(sent || "Neutral");
    return `<span class="badge badge-${escapeHtml(s.toLowerCase())}">${escapeHtml(s)}</span>`;
}

function priorityBadge(p) {
    const v = String(p || "Low");
    return `<span class="badge badge-${escapeHtml(v.toLowerCase())}">${escapeHtml(v)}</span>`;
}

function buildHtmlTable(columns, rows, formatters = {}) {
    if (!rows || rows.length === 0) {
        return `<div class="muted-text">No records available to display.</div>`;
    }
    const thead = "<tr>" + columns.map(c => `<th>${escapeHtml(c.label)}</th>`).join("") + "</tr>";
    const tbody = rows.map(row => {
        const tds = columns.map(c => {
            const raw = row[c.key];
            const content = formatters[c.key] ? formatters[c.key](raw, row) : escapeHtml(raw ?? "—");
            return `<td>${content}</td>`;
        }).join("");
        return `<tr>${tds}</tr>`;
    }).join("");
    return `<table><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// Initialization & Dataset Loading
// ---------------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", async () => {
    initInteractiveHoverEffects();
    await loadBootstrapMetadata();
});

async function loadBootstrapMetadata() {
    const resp = await fetch("/api/datasets/samples");
    const data = await resp.json();

    const sampleSel = document.getElementById("sample-select");
    sampleSel.innerHTML = (data.samples || []).map(s =>
        `<option value="${escapeHtml(s.key)}">${escapeHtml(s.key)}</option>`
    ).join("");
}

function onSourceModeChange() {
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    document.getElementById("sample-picker-box").classList.toggle("hidden", mode !== "sample");
    document.getElementById("upload-picker-box").classList.toggle("hidden", mode !== "upload");
}

function buildDatasetFormData() {
    const fd = new FormData();
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    const maxRows = document.getElementById("max-rows-select").value;
    fd.append("max_rows", maxRows);
    fd.append("session_id", SESSION_ID);

    if (mode === "upload") {
        const fileInput = document.getElementById("csv-upload");
        if (fileInput.files.length > 0) {
            fd.append("file", fileInput.files[0]);
        }
    } else {
        fd.append("sample_key", document.getElementById("sample-select").value);
    }
    return fd;
}

// ---------------------------------------------------------------------------
// Main Dataset Analysis Pipeline
// ---------------------------------------------------------------------------
async function runDatasetAnalysis() {
    const mode = document.querySelector('input[name="sourceMode"]:checked').value;
    if (mode === "upload" && document.getElementById("csv-upload").files.length === 0) {
        showError("Please choose a CSV file to upload.");
        return;
    }

    showLoader("Running ingestion, sentiment classification, ABSA, and complaint/topic extraction...");
    try {
        const fd = buildDatasetFormData();
        fd.append("drop_duplicates", "true");
        fd.append("include_transformer", "false");
        fd.append("rag_warmup", "true");

        const resp = await fetch("/api/dataset/analyze", { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Dataset analysis failed.");
            return;
        }
        currentAnalysis = data;
        renderAllDatasetViews(data);

        // Reset downstream dataset-dependent panels
        lastInsightsMarkdown = "";
        resetInsightsEmptyState();
        document.getElementById("download-insights-btn").classList.add("hidden");
        document.getElementById("chat-history").innerHTML = `<div class="muted-text">Dataset updated. Ask a question about the newly loaded reviews.</div>`;
    } catch (err) {
        showError("Failed to analyze dataset: " + err.message);
    } finally {
        hideLoader();
    }
}

function renderAllDatasetViews(data) {
    const stats = data.ingestion.dataset_stats || {};
    const sent = data.sentiment.summary || {};

    document.getElementById("dataset-meta-bar").innerHTML =
        `<strong>${escapeHtml(data.source_name)}</strong> • ` +
        `<strong>${data.ingestion.clean_rows}</strong> reviews • ` +
        `<strong>${stats.unique_products || 1}</strong> products` +
        (stats.date_range ? ` • ${escapeHtml(stats.date_range)}` : "");

    const dlBtn = document.getElementById("download-analyzed-btn");
    dlBtn.href = `/api/download/${encodeURIComponent(data.download_filename)}`;
    dlBtn.classList.remove("hidden");

    // Overview KPIs
    document.getElementById("kpi-total").innerText = sent.total_reviews ?? 0;
    document.getElementById("kpi-raw").innerText = `Raw: ${data.ingestion.raw_rows} (dedup: ${data.ingestion.duplicates_removed})`;
    document.getElementById("kpi-rating").innerText = stats.avg_rating != null ? `${stats.avg_rating} ★` : "N/A";
    document.getElementById("kpi-words").innerText = `Avg words: ${stats.avg_word_count ?? 0}`;
    document.getElementById("kpi-pos").innerText = `${sent.positive_pct ?? 0}%`;
    document.getElementById("kpi-pos-cnt").innerText = `${sent.positive_count ?? 0} reviews`;
    document.getElementById("kpi-neg").innerText = `${sent.negative_pct ?? 0}%`;
    document.getElementById("kpi-neg-cnt").innerText = `${sent.negative_count ?? 0} reviews`;
    document.getElementById("kpi-neu").innerText = `${sent.neutral_pct ?? 0}%`;
    document.getElementById("kpi-neu-cnt").innerText = `${sent.neutral_count ?? 0} reviews`;

    // Overview Charts & Tables
    renderAspectBars("overview-aspect-chart", (data.aspects.summary || []).slice(0, 7));
    renderComplaintBars("overview-complaint-chart", (data.complaints.summary || []).slice(0, 7));

    document.getElementById("preprocessing-log-table").innerHTML = buildHtmlTable(
        [
            { key: "step", label: "Operation" },
            { key: "rows_before", label: "Rows Before" },
            { key: "rows_after", label: "Rows After" },
            { key: "details", label: "Details" },
        ],
        data.ingestion.operations_log || []
    );

    // Tab 2: Sentiment Analysis
    renderSentimentDistChart("sentiment-dist-chart", sent);
    renderRatingStackedChart("sentiment-rating-chart", data.sentiment.by_rating || []);
    renderTrendSvgChart("sentiment-trend-chart", data.sentiment.trends || []);
    renderReviewsTable();

    // Tab 3: Aspect Analysis
    renderAspectBars("aspect-main-chart", data.aspects.summary || []);
    renderAspectHighlights(data.aspects);
    document.getElementById("aspect-stats-table").innerHTML = buildHtmlTable(
        [
            { key: "aspect", label: "Aspect" },
            { key: "total_mentions", label: "Mentions" },
            { key: "positive_count", label: "Positive" },
            { key: "neutral_count", label: "Neutral" },
            { key: "negative_count", label: "Negative" },
            { key: "positive_pct", label: "Pos %" },
            { key: "negative_pct", label: "Neg %" },
            { key: "net_sentiment_score", label: "Net Score" },
        ],
        data.aspects.summary || []
    );

    // Tab 4: Customer Complaints
    renderComplaintBars("complaints-bar-chart", data.complaints.summary || []);
    document.getElementById("complaints-table").innerHTML = buildHtmlTable(
        [
            { key: "complaint", label: "Complaint Theme" },
            { key: "category", label: "Category" },
            { key: "count", label: "Count" },
            { key: "pct_of_reviews", label: "% Reviews" },
            { key: "negative_share_pct", label: "Neg Share %" },
            { key: "priority", label: "Priority" },
            { key: "sample_evidence", label: "Sample Evidence" },
        ],
        data.complaints.summary || [],
        { priority: v => priorityBadge(v) }
    );
}

// ---------------------------------------------------------------------------
// Pure-SVG & HTML Charts (Dark Nova Theme, Responsive)
// ---------------------------------------------------------------------------
function renderSentimentDistChart(elId, summary) {
    const el = document.getElementById(elId);
    const items = [
        { label: "Positive", count: summary.positive_count || 0, pct: summary.positive_pct || 0, color: "#22C55E" },
        { label: "Neutral", count: summary.neutral_count || 0, pct: summary.neutral_pct || 0, color: "#F59E0B" },
        { label: "Negative", count: summary.negative_count || 0, pct: summary.negative_pct || 0, color: "#F43F5E" },
    ];
    const maxVal = Math.max(1, ...items.map(i => i.count));
    const bars = items.map((item, idx) => {
        const barH = Math.round((item.count / maxVal) * 140);
        const x = 40 + idx * 120;
        const y = 165 - barH;
        return `
            <rect x="${x}" y="${y}" width="64" height="${barH}" rx="8" fill="${item.color}" opacity="0.9">
                <title>${item.label}: ${item.count} (${item.pct}%)</title>
            </rect>
            <text x="${x + 32}" y="${y - 8}" text-anchor="middle" font-size="12" font-weight="700" fill="#F8FAFC">${item.count}</text>
            <text x="${x + 32}" y="185" text-anchor="middle" font-size="12" font-weight="600" fill="#CBD5E1">${item.label}</text>
            <text x="${x + 32}" y="200" text-anchor="middle" font-size="11" fill="#94A3B8">${item.pct}%</text>
        `;
    }).join("");
    el.innerHTML = `<svg viewBox="0 0 380 212" style="width:100%;max-width:420px;height:auto;">${bars}</svg>`;
}

function renderRatingStackedChart(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No numeric star ratings present in this dataset.</div>`;
        return;
    }
    el.innerHTML = rows.map(r => {
        const tot = Math.max(1, (r.Positive || 0) + (r.Neutral || 0) + (r.Negative || 0));
        const pW = ((r.Positive || 0) / tot * 100).toFixed(1);
        const uW = ((r.Neutral || 0) / tot * 100).toFixed(1);
        const nW = ((r.Negative || 0) / tot * 100).toFixed(1);
        return `
            <div class="bar-row">
                <strong>${escapeHtml(r.star_bucket)}</strong>
                <div class="bar-track" title="+${r.Positive || 0} / ~${r.Neutral || 0} / -${r.Negative || 0}">
                    <div class="bar-seg" style="width:${pW}%;background:#22C55E;"></div>
                    <div class="bar-seg" style="width:${uW}%;background:#F59E0B;"></div>
                    <div class="bar-seg" style="width:${nW}%;background:#F43F5E;"></div>
                </div>
                <span class="muted-text">${tot} rev</span>
            </div>
        `;
    }).join("");
}

function renderTrendSvgChart(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length < 2) {
        el.innerHTML = `<div class="muted-text">Insufficient timestamped periods for a temporal trend chart.</div>`;
        return;
    }
    const w = 680, h = 215, padL = 42, padR = 20, padT = 18, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxY = Math.max(1, ...rows.flatMap(r => [r.Positive || 0, r.Neutral || 0, r.Negative || 0]));

    const buildCoords = (key) => rows.map((r, i) => {
        const x = padL + (i / Math.max(1, rows.length - 1)) * plotW;
        const y = padT + plotH - ((r[key] || 0) / maxY) * plotH;
        return { x, y };
    });

    const buildPath = (key) => buildCoords(key)
        .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
        .join(" ");

    const posCoords = buildCoords("Positive");
    const posArea = posCoords.length
        ? `${buildPath("Positive")} L${posCoords[posCoords.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)} L${posCoords[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} Z`
        : "";

    const xLabels = [0, Math.floor((rows.length - 1) / 2), rows.length - 1]
        .filter((v, i, a) => a.indexOf(v) === i)
        .map(idx => {
            const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
            return `<text x="${x}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#94A3B8">${escapeHtml(rows[idx].period)}</text>`;
        }).join("");

    el.innerHTML = `
        <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;">
            <defs>
                <linearGradient id="trendPosGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.34"/>
                    <stop offset="100%" stop-color="#22D3EE" stop-opacity="0.0"/>
                </linearGradient>
            </defs>
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.2)"/>
            <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.2)"/>
            <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" font-size="11" fill="#94A3B8">${maxY}</text>
            <text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" font-size="11" fill="#94A3B8">0</text>
            ${posArea ? `<path d="${posArea}" fill="url(#trendPosGrad)"/>` : ""}
            <path d="${buildPath("Positive")}" fill="none" stroke="#22D3EE" stroke-width="2.6"/>
            <path d="${buildPath("Neutral")}" fill="none" stroke="#F59E0B" stroke-width="2"/>
            <path d="${buildPath("Negative")}" fill="none" stroke="#F43F5E" stroke-width="2.4"/>
            ${xLabels}
        </svg>
        <div class="muted-text" style="margin-top:0.35rem;">
            <span style="color:#22D3EE;font-weight:700;">● Positive</span> &nbsp;
            <span style="color:#F59E0B;font-weight:700;">● Neutral</span> &nbsp;
            <span style="color:#F43F5E;font-weight:700;">● Negative</span>
        </div>
    `;
}

function renderAspectBars(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No product aspects detected in this sample.</div>`;
        return;
    }
    const maxMentions = Math.max(1, ...rows.map(r => r.total_mentions || 0));
    el.innerHTML = rows.map(r => {
        const scale = (r.total_mentions / maxMentions) * 100;
        const tot = Math.max(1, r.total_mentions);
        const posW = ((r.positive_count / tot) * scale).toFixed(1);
        const neuW = ((r.neutral_count / tot) * scale).toFixed(1);
        const negW = ((r.negative_count / tot) * scale).toFixed(1);
        return `
            <div class="bar-row">
                <span>${escapeHtml(r.aspect)}</span>
                <div class="bar-track" title="+${r.positive_count} / ~${r.neutral_count} / -${r.negative_count}">
                    <div class="bar-seg" style="width:${posW}%;background:#22C55E;"></div>
                    <div class="bar-seg" style="width:${neuW}%;background:#F59E0B;"></div>
                    <div class="bar-seg" style="width:${negW}%;background:#F43F5E;"></div>
                </div>
                <span class="muted-text">${r.total_mentions} (${r.positive_pct}%+)</span>
            </div>
        `;
    }).join("");
}

function renderComplaintBars(elId, rows) {
    const el = document.getElementById(elId);
    if (!rows || rows.length === 0) {
        el.innerHTML = `<div class="muted-text">No recurring complaints matched in this sample.</div>`;
        return;
    }
    const maxCnt = Math.max(1, ...rows.map(r => r.count || 0));
    el.innerHTML = rows.map(r => {
        const w = ((r.count / maxCnt) * 100).toFixed(1);
        const color = r.priority === "High" ? "#F43F5E" : (r.priority === "Medium" ? "#F59E0B" : "#38BDF8");
        return `
            <div class="bar-row">
                <span>${escapeHtml(r.complaint)}</span>
                <div class="bar-track">
                    <div class="bar-seg" style="width:${w}%;background:${color};"></div>
                </div>
                <span class="muted-text">${r.count} (${escapeHtml(r.priority)})</span>
            </div>
        `;
    }).join("");
}

function renderAspectHighlights(aspects) {
    const appEl = document.getElementById("aspect-appreciated-list");
    const critEl = document.getElementById("aspect-criticized-list");
    const app = aspects.top_appreciated || [];
    const crit = aspects.top_criticized || [];

    appEl.innerHTML = app.length
        ? app.map(i => `<div class="alert alert-ok"><strong>${escapeHtml(i.aspect)}</strong>: ${i.positive_count}/${i.total_mentions} positive (${i.positive_pct}%)</div>`).join("")
        : `<div class="muted-text">No positively rated aspects highlighted.</div>`;

    critEl.innerHTML = crit.length
        ? crit.map(i => `<div class="alert alert-error"><strong>${escapeHtml(i.aspect)}</strong>: ${i.negative_count}/${i.total_mentions} negative (${i.negative_pct}%)</div>`).join("")
        : `<div class="muted-text">No negatively rated aspects highlighted.</div>`;
}

// ---------------------------------------------------------------------------
// Tab 2: Single-Review Inspector & Table
// ---------------------------------------------------------------------------
function setSingleSample(txt) {
    document.getElementById("single-review-input").value = txt;
}

async function analyzeSingleReview() {
    const text = document.getElementById("single-review-input").value.trim();
    if (!text) {
        alert("Please enter a review text.");
        return;
    }
    const outBox = document.getElementById("single-review-output");
    outBox.classList.remove("hidden");
    outBox.innerHTML = `<div class="muted-text">Analyzing review...</div>`;

    try {
        const resp = await fetch("/api/predict/single", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text, include_transformer: true }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            outBox.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail || "Error")}</div>`;
            return;
        }
        if (!data.is_valid_domain) {
            outBox.innerHTML = `<div class="alert alert-warn"><strong>${escapeHtml(data.domain_status)}:</strong> ${escapeHtml(data.domain_message)}</div>`;
            return;
        }
        const probs = data.probabilities || {};
        const lex = data.lexicon_baseline || {};
        const hyb = data.hybrid || null;
        const tr = data.transformer;
        outBox.innerHTML = `
            ${hyb ? `<div class="alert alert-ok" style="margin-bottom:0.85rem;"><strong>Calibrated Hybrid Verdict (ML + Lexicon):</strong> ${sentimentBadge(hyb.sentiment)} <span class="muted-text">(${hyb.confidence}% fusion confidence)</span></div>` : ""}
            <div class="two-col">
                <div class="kpi-card">
                    <div class="kpi-label">TF-IDF + Logistic Regression (Raw ML)</div>
                    <div style="margin:0.4rem 0;">${sentimentBadge(data.sentiment)} <strong>${data.predicted_class_probability}%</strong> <span class="muted-text">(Model Class Prob.)</span></div>
                    <div class="muted-text">Positive: ${probs.Positive || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-pos" style="width:${probs.Positive || 0}%"></div></div>
                    <div class="muted-text" style="margin-top:0.35rem;">Neutral: ${probs.Neutral || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-neu" style="width:${probs.Neutral || 0}%"></div></div>
                    <div class="muted-text" style="margin-top:0.35rem;">Negative: ${probs.Negative || 0}%</div>
                    <div class="prob-bar-wrap"><div class="prob-bar bar-neg" style="width:${probs.Negative || 0}%"></div></div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">${escapeHtml(lex.backend || "Lexicon Baseline")}</div>
                    <div style="margin:0.4rem 0;">${sentimentBadge(lex.sentiment)}</div>
                    <div class="muted-text">Compound Polarity Score: <code>${lex.compound_score}</code></div>
                    ${tr ? `<hr style="margin:0.7rem 0;border:none;border-top:1px solid rgba(148,163,184,0.16);"/><div class="kpi-label">${escapeHtml(tr.model_name)}</div><div style="margin-top:0.3rem;">${sentimentBadge(tr.sentiment)} ${tr.probability != null ? `(${tr.probability}%)` : ""}</div>` : ""}
                </div>
            </div>
        `;
    } catch (err) {
        outBox.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
    }
}

function renderReviewsTable() {
    if (!currentAnalysis) return;
    const filter = document.getElementById("sentiment-filter").value;
    const allRows = currentAnalysis.reviews_preview || [];
    const hasGroundTruth = allRows.some(r => Boolean(r.ground_truth_sentiment));
    const matchWrap = document.getElementById("sentiment-match-wrap");
    const matchChk = document.getElementById("sentiment-match-rating");
    const infoEl = document.getElementById("reviews-filter-info");

    if (matchWrap) {
        matchWrap.classList.toggle("hidden", !hasGroundTruth);
    }

    let rows = allRows;
    let hiddenConflicts = 0;

    if (filter !== "ALL") {
        const predictedMatches = allRows.filter(r => r.predicted_sentiment === filter);
        if (hasGroundTruth && matchChk && matchChk.checked) {
            // Show only rows aligned with star rating / ground truth so Neutral/Negative/Positive never mix
            rows = predictedMatches.filter(r => !r.ground_truth_sentiment || r.ground_truth_sentiment === filter);
            hiddenConflicts = predictedMatches.length - rows.length;
            if (rows.length === 0) {
                // Fallback to ground-truth matches if text model didn't match any in that class
                rows = allRows.filter(r => r.ground_truth_sentiment === filter);
                hiddenConflicts = 0;
            }
        } else {
            rows = predictedMatches;
        }

        // Prioritize rows where Lexicon also agrees and confidence is highest
        rows = rows.slice().sort((a, b) => {
            const aLex = a.vader_sentiment === filter ? 1 : 0;
            const bLex = b.vader_sentiment === filter ? 1 : 0;
            if (bLex !== aLex) return bLex - aLex;
            return (b.predicted_class_probability || 0) - (a.predicted_class_probability || 0);
        });
    }

    const totalMatched = rows.length;
    const displayRows = rows.slice(0, 150);

    if (infoEl) {
        if (filter === "ALL") {
            infoEl.innerText = `Showing ${displayRows.length} of ${totalMatched} analyzed reviews.`;
        } else {
            const conflictNote = hiddenConflicts > 0
                ? ` (${hiddenConflicts} reviews with conflicting star ratings hidden — uncheck "Match Star Rating / Ground Truth" to inspect disagreements)`
                : "";
            infoEl.innerText = `Showing ${displayRows.length} of ${totalMatched} ${filter} reviews${conflictNote}.`;
        }
    }

    document.getElementById("reviews-sentiment-table").innerHTML = buildHtmlTable(
        [
            { key: "review_id", label: "ID" },
            { key: "rating", label: "Rating" },
            { key: "predicted_sentiment", label: "Sentiment" },
            { key: "predicted_class_probability", label: "Confidence %" },
            { key: "vader_sentiment", label: "Lexicon" },
            { key: "vader_compound_score", label: "Compound" },
            { key: "review_text", label: "Review Text" },
        ],
        displayRows,
        {
            predicted_sentiment: v => sentimentBadge(v),
            vader_sentiment: v => sentimentBadge(v),
            review_text: v => escapeHtml(String(v || "").slice(0, 200)),
        }
    );
}

// ---------------------------------------------------------------------------
// Tab 3: Single-Review ABSA Tester
// ---------------------------------------------------------------------------
async function runSingleABSA() {
    const text = document.getElementById("absa-single-input").value.trim();
    if (!text) return;
    const outEl = document.getElementById("absa-single-output");
    outEl.innerHTML = `<div class="muted-text">Extracting aspects...</div>`;

    const resp = await fetch("/api/absa/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            text,
            use_llm: false,
            ...getLlmConfigPayload(),
        }),
    });
    const data = await resp.json();
    if (!resp.ok) {
        outEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail)}</div>`;
        return;
    }
    outEl.innerHTML =
        `<div class="muted-text" style="margin-bottom:0.4rem;">Mode: <strong>${escapeHtml(data.mode)}</strong></div>` +
        buildHtmlTable(
            [
                { key: "aspect", label: "Aspect Category" },
                { key: "sub_aspect", label: "Sub-Aspect" },
                { key: "sentiment", label: "Sentiment" },
                { key: "score", label: "Clause Score" },
                { key: "clause", label: "Evidence Clause" },
            ],
            data.aspects || [],
            { sentiment: v => sentimentBadge(v) }
        );
}

// ---------------------------------------------------------------------------
// Tab 5: AI Insights (Single Evidence-Grounded Executive Report)
// ---------------------------------------------------------------------------
function resetInsightsEmptyState() {
    const container = document.getElementById("insights-markdown");
    if (!container) return;
    container.innerHTML = `
        <div class="insights-empty-state">
            <div class="insights-empty-icon">✦</div>
            <h3>Generate Executive Report</h3>
            <p class="muted-text">Click <strong>Generate AI Insights</strong> to synthesize sentiment, strengths, complaints, and action items.</p>
        </div>
    `;
}

function formatInsightInline(rawText) {
    let html = formatInline(escapeHtml(rawText || ""));
    // Highlight [REV-xxxxx] citations as clean subtle chips
    html = html.replace(/\[(REV-\d+)\]/gi, `<span class="rev-cite" title="Verified Review Citation">$1</span>`);
    // Style inline double-quoted review snippets cleanly (preserving inner quotes & entities)
    html = html.replace(/&quot;((?:(?!(?:&quot;[.,;)\n]|&quot;$))[^\n]){8,280}?)&quot;(?=[.,;)\n]|$)/g, `<span class="insight-quote">“$1”</span>`);
    return html;
}

function renderInsightMarkdownFallback(bodyText) {
    const safe = escapeHtml(bodyText || "");
    const lines = safe.split("\n");
    let html = "";
    let listStack = [];

    const closeListsTo = (targetDepth) => {
        while (listStack.length > targetDepth) {
            html += `</${listStack.pop()}>`;
        }
    };
    const enhance = (escaped) => {
        let out = formatInline(escaped);
        out = out.replace(/\[(REV-\d+)\]/gi, `<span class="rev-cite" title="Verified Review Citation">$1</span>`);
        out = out.replace(/&quot;((?:(?!(?:&quot;[.,;)\n]|&quot;$))[^\n]){8,280}?)&quot;(?=[.,;)\n]|$)/g, `<span class="insight-quote">“$1”</span>`);
        return out;
    };

    for (const rawLine of lines) {
        const indent = rawLine.search(/\S/);
        const line = rawLine.trim();
        if (line.startsWith("#### ")) {
            closeListsTo(0);
            html += `<h4>${enhance(line.slice(5))}</h4>`;
        } else if (line.startsWith("&gt; ")) {
            closeListsTo(0);
            html += `<blockquote>${enhance(line.slice(5))}</blockquote>`;
        } else if (/^[-*]\s+/.test(line)) {
            const depth = indent >= 2 ? 2 : 1;
            if (listStack.length > depth) closeListsTo(depth);
            while (listStack.length < depth) {
                html += "<ul>";
                listStack.push("ul");
            }
            html += `<li>${enhance(line.replace(/^[-*]\s+/, ""))}</li>`;
        } else if (/^\d+\.\s+/.test(line)) {
            const depth = indent >= 2 ? 2 : 1;
            if (listStack.length > depth) closeListsTo(depth);
            while (listStack.length < depth) {
                html += "<ol>";
                listStack.push("ol");
            }
            html += `<li>${enhance(line.replace(/^\d+\.\s+/, ""))}</li>`;
        } else if (line === "") {
            closeListsTo(0);
        } else {
            closeListsTo(0);
            html += `<p>${enhance(line)}</p>`;
        }
    }
    closeListsTo(0);
    return html;
}

function getInsightPriorityPill(text) {
    const m = String(text || "").match(/\b(High|Medium|Low)\s+Priority\b/i);
    if (!m) return "";
    const level = m[1].charAt(0).toUpperCase() + m[1].slice(1).toLowerCase();
    return `<span class="badge badge-${level.toLowerCase()}">${level} Priority</span>`;
}

function renderInsightSectionBody(secNum, bodyText) {
    const trimmed = (bodyText || "").trim();
    if (!trimmed) return `<p class="muted-text">No details available for this section.</p>`;

    // Section 2: Overall Customer Sentiment -> compact visual breakdown bar + prose
    if (secNum === 2) {
        let barHtml = "";
        const s = currentAnalysis?.sentiment?.summary;
        if (s && s.total_reviews > 0) {
            barHtml = `
                <div class="insight-sentiment-strip">
                    <div class="insight-sentiment-track" title="Positive ${s.positive_pct}% | Neutral ${s.neutral_pct}% | Negative ${s.negative_pct}%">
                        <div class="seg-pos" style="width:${s.positive_pct}%"></div>
                        <div class="seg-neu" style="width:${s.neutral_pct}%"></div>
                        <div class="seg-neg" style="width:${s.negative_pct}%"></div>
                    </div>
                    <div class="insight-sentiment-legend">
                        <span><i class="dot dot-pos"></i> Positive <strong>${s.positive_pct}%</strong> (${s.positive_count})</span>
                        <span><i class="dot dot-neu"></i> Neutral <strong>${s.neutral_pct}%</strong> (${s.neutral_count})</span>
                        <span><i class="dot dot-neg"></i> Negative <strong>${s.negative_pct}%</strong> (${s.negative_count})</span>
                    </div>
                </div>
            `;
        }
        return barHtml + `<div class="insight-prose">${renderInsightMarkdownFallback(trimmed)}</div>`;
    }

    // Section 3 & 4: Strengths & Weaknesses -> clean list flow inside single report
    if (secNum === 3 || secNum === 4) {
        const isPos = secNum === 3;
        const lines = trimmed.split("\n");
        const bulletLines = [];
        const extraLines = [];
        for (const l of lines) {
            const t = l.trim();
            if (/^[-*]\s+/.test(t)) {
                bulletLines.push(t.replace(/^[-*]\s+/, ""));
            } else if (t) {
                extraLines.push(t);
            }
        }
        if (bulletLines.length > 0) {
            const listHtml = bulletLines.map(item => `<li>${formatInsightInline(item)}</li>`).join("");
            const extraHtml = extraLines.length
                ? `<div class="report-quote-line ${isPos ? "quote-pos" : "quote-neg"}">${extraLines.map(p => `<p>${formatInsightInline(p)}</p>`).join("")}</div>`
                : "";
            return `<ul class="report-clean-list ${isPos ? "list-pos" : "list-neg"}">${listHtml}</ul>${extraHtml}`;
        }
        return `<div class="insight-prose">${renderInsightMarkdownFallback(trimmed)}</div>`;
    }

    // Section 5: Recurring Customer Complaints -> prose + clean priority bullets inside single report
    if (secNum === 5) {
        const blocks = trimmed.split(/\n\n+/);
        let html = "";
        for (const blk of blocks) {
            const lines = blk.split("\n").map(l => l.trim()).filter(Boolean);
            const allBullets = lines.length > 0 && lines.every(l => /^[-*]\s+/.test(l));
            if (allBullets) {
                html += `<ul class="report-clean-list list-warn">` + lines.map(l => {
                    const clean = l.replace(/^[-*]\s+/, "");
                    const cm = clean.match(/^\*\*([^(]+?)\s*\((High|Medium|Low)\s+Priority\):\*\*\s*([\s\S]+)$/i);
                    if (cm) {
                        const [, cmpTitle, prio, cmpDesc] = cm;
                        const pLevel = prio.charAt(0).toUpperCase() + prio.slice(1).toLowerCase();
                        return `<li><strong>${escapeHtml(cmpTitle.trim())}</strong> <span class="badge badge-${pLevel.toLowerCase()}">${pLevel} Priority</span> — ${formatInsightInline(cmpDesc.trim())}</li>`;
                    }
                    return `<li>${formatInsightInline(clean)}</li>`;
                }).join("") + `</ul>`;
            } else if (lines.length === 1 && /^\*Note:/i.test(lines[0])) {
                html += `<div class="report-inline-note">${formatInsightInline(lines[0])}</div>`;
            } else {
                html += `<div class="insight-prose">${renderInsightMarkdownFallback(blk)}</div>`;
            }
        }
        return html;
    }

    // Section 6: Aspect-Based Analysis -> clean unified list flow (not split into category cards)
    if (secNum === 6) {
        const blocks = trimmed.split(/\n\n+/);
        const aspectItems = [];
        const trailingNotes = [];

        for (const blk of blocks) {
            const b = blk.trim();
            if (/^\*Coverage Limitation:/i.test(b) || /^Coverage Limitation:/i.test(b)) {
                trailingNotes.push(b);
                continue;
            }
            const m = b.match(/^\*\*([^*]+)\*\*\s+received\s+\*\*(\d+)\s+mentions\*\*\s+and\s+leans\s+\*\*([^*]+)\*\*\s*\((\d+(?:\.\d+)?)%\s+positive\s+vs\.\s+(\d+(?:\.\d+)?)%\s+negative\)[,.]?\s*([\s\S]*)$/i);
            if (m) {
                const [, title, mentions, tone, posPct, negPct, rest] = m;
                const toneLower = tone.toLowerCase();
                const toneCls = toneLower.includes("positive") ? "tone-pos" : (toneLower.includes("negative") ? "tone-neg" : "tone-neu");
                const cleanRest = rest.replace(/^[,.\s]+/, "");
                aspectItems.push(`
                    <li>
                        <strong>${escapeHtml(title)}</strong>
                        <span class="tone-pill ${toneCls}">${escapeHtml(tone)}</span>
                        <span class="report-metric-inline">(${escapeHtml(mentions)} mentions • ${escapeHtml(posPct)}% positive, ${escapeHtml(negPct)}% negative)</span>
                        — ${formatInsightInline(cleanRest)}
                    </li>
                `);
            } else {
                trailingNotes.push(b);
            }
        }

        if (aspectItems.length > 0) {
            const notesHtml = trailingNotes.map(n =>
                /Coverage Limitation/i.test(n)
                    ? `<div class="report-inline-note">${formatInsightInline(n)}</div>`
                    : `<div class="insight-prose">${renderInsightMarkdownFallback(n)}</div>`
            ).join("");
            return `<ul class="report-clean-list list-aspect">${aspectItems.join("")}</ul>${notesHtml}`;
        }
        return `<div class="insight-prose">${renderInsightMarkdownFallback(trimmed)}</div>`;
    }

    // Section 7: Business Recommendations -> clean numbered/bulleted action list inside single report
    if (secNum === 7) {
        const blocks = trimmed.split(/\n(?=[-*]\s+\*\*)/);
        const recItems = [];
        for (const blk of blocks) {
            const lines = blk.split("\n").map(l => l.trim()).filter(Boolean);
            if (!lines.length || !/^[-*]\s+\*\*/.test(lines[0])) {
                recItems.push(`<div class="insight-prose">${renderInsightMarkdownFallback(blk)}</div>`);
                continue;
            }
            const headerRaw = lines[0].replace(/^[-*]\s+/, "");
            const titleMatch = headerRaw.match(/^\*\*([^*]+)\*\*(.*)$/);
            const fullHeader = titleMatch ? titleMatch[1] : headerRaw.replace(/\*\*/g, "");
            const parenMatch = fullHeader.match(/^(.+?)\s*\(([^)]+)\)\s*$/);
            const actionTitle = parenMatch ? parenMatch[1].trim() : fullHeader.trim();
            const metaText = parenMatch ? parenMatch[2].trim() : "";
            const prioPill = getInsightPriorityPill(metaText || fullHeader);
            const hasCitesInBody = lines.slice(1).some(l => /REV-\d+/i.test(l));
            let cleanMeta = metaText.replace(/\b(?:High|Medium|Low)\s+Priority\s*[—–-]?\s*/i, "").trim();
            if (hasCitesInBody) {
                cleanMeta = cleanMeta.replace(/;\s*e\.g\.,[\s\S]*$/i, "").trim();
            }

            const subRows = [];
            for (const sub of lines.slice(1)) {
                const subClean = sub.replace(/^[-*]\s+/, "");
                const pm = subClean.match(/^\*(Problem Identified|Identified Problem|Why It Matters|Suggested Action):\*\s*(.+)$/i)
                    || subClean.match(/^\*\*(Problem Identified|Identified Problem|Why It Matters|Suggested Action):\*\*\s*(.+)$/i);
                if (pm) {
                    const label = pm[1];
                    const val = pm[2];
                    const lowerL = label.toLowerCase();
                    const tagCls = lowerL.includes("problem") ? "tag-problem" : (lowerL.includes("matter") ? "tag-why" : "tag-action");
                    const shortLbl = lowerL.includes("problem") ? "Problem Identified" : (lowerL.includes("matter") ? "Why It Matters" : "Suggested Action");
                    subRows.push(`
                        <div class="report-rec-line">
                            <span class="report-rec-tag ${tagCls}">${shortLbl}:</span>
                            <span>${formatInsightInline(val)}</span>
                        </div>
                    `);
                } else {
                    subRows.push(`<div class="report-rec-line">${formatInsightInline(subClean)}</div>`);
                }
            }

            recItems.push(`
                <div class="report-rec-item">
                    <div class="report-rec-title">
                        <strong>${escapeHtml(actionTitle)}</strong>
                        ${prioPill}
                        ${cleanMeta ? `<span class="report-metric-inline">(${formatInsightInline(cleanMeta)})</span>` : ""}
                    </div>
                    <div class="report-rec-details">${subRows.join("")}</div>
                </div>
            `);
        }
        return `<div class="report-rec-stack">${recItems.join("")}</div>`;
    }

    // Section 8: Final Conclusion -> subtle concluding highlight at bottom of the single report
    if (secNum === 8) {
        return `<div class="report-conclusion-box insight-prose">${renderInsightMarkdownFallback(trimmed)}</div>`;
    }

    return `<div class="insight-prose">${renderInsightMarkdownFallback(trimmed)}</div>`;
}

function renderExecutiveInsightsReport(markdown) {
    const container = document.getElementById("insights-markdown");
    const dlBtn = document.getElementById("download-insights-btn");

    const lines = String(markdown || "").split("\n");
    const preambleLines = [];
    const sections = [];
    let currentSec = null;

    for (const line of lines) {
        const hdr = line.trim().match(/^#{2,3}\s+(?:(\d+)\.\s+)?(.+)$/);
        if (hdr) {
            if (currentSec) sections.push(currentSec);
            const num = hdr[1] ? parseInt(hdr[1], 10) : (sections.length + 1);
            currentSec = { num, title: hdr[2].trim(), lines: [] };
        } else if (currentSec) {
            currentSec.lines.push(line);
        } else {
            preambleLines.push(line);
        }
    }
    if (currentSec) sections.push(currentSec);

    dlBtn.classList.remove("hidden");

    // Only keep genuine Insufficient Sample Size notice (never local-template fallback disclaimer)
    let noticesHtml = "";
    const preambleText = preambleLines.join("\n").trim();
    if (preambleText) {
        const preBlocks = preambleText.split(/\n\n+/);
        for (const pb of preBlocks) {
            const cleaned = pb.replace(/^>\s*/gm, "").trim();
            if (!cleaned) continue;
            if (/Insufficient Sample Size/i.test(cleaned)) {
                noticesHtml += `<div class="alert alert-warn" style="margin-bottom:1.1rem;">${formatInsightInline(cleaned)}</div>`;
            }
        }
    }

    // Integrated document header inside the 1 unified report
    let docHeaderHtml = `
        <header class="unified-report-header">
            <div>
                <div class="unified-report-kicker">Evidence-Grounded Executive Report</div>
                <h2 class="unified-report-title">Customer Feedback &amp; Product Insights Report</h2>
            </div>
    `;
    if (currentAnalysis?.sentiment?.summary) {
        const sent = currentAnalysis.sentiment.summary;
        const stats = currentAnalysis.ingestion?.dataset_stats || {};
        docHeaderHtml += `
            <div class="unified-report-meta">
                <span><strong>Dataset:</strong> ${escapeHtml(currentAnalysis.source_name || "Analyzed Reviews")}</span>
                ${stats.date_range ? `<span>•</span><span><strong>Period:</strong> ${escapeHtml(stats.date_range)}</span>` : ""}
            </div>
            <div class="unified-report-kpis">
                <span><strong>${sent.total_reviews ?? 0}</strong> Reviews</span>
                <span>Avg Rating: <strong>${stats.avg_rating != null ? `${stats.avg_rating} ★` : "N/A"}</strong></span>
                <span class="text-pos">Positive: <strong>${sent.positive_pct ?? 0}%</strong></span>
                <span class="text-neg">Negative: <strong>${sent.negative_pct ?? 0}%</strong></span>
                <span class="text-neu">Neutral: <strong>${sent.neutral_pct ?? 0}%</strong></span>
            </div>
        `;
    }
    docHeaderHtml += `</header>`;

    if (sections.length === 0) {
        container.innerHTML = `
            <article class="unified-report-doc">
                ${docHeaderHtml}
                ${noticesHtml}
                <div class="insight-prose">${renderInsightMarkdownFallback(markdown)}</div>
            </article>
        `;
        return;
    }

    const sectionsHtml = sections.map(sec => `
        <section class="unified-report-section">
            <h3 class="report-sec-heading">
                <span class="report-sec-num">${sec.num}</span>
                <span>${escapeHtml(sec.title)}</span>
            </h3>
            <div class="report-sec-content">${renderInsightSectionBody(sec.num, sec.lines.join("\n"))}</div>
        </section>
    `).join("");

    container.innerHTML = `
        <article class="unified-report-doc">
            ${docHeaderHtml}
            ${noticesHtml}
            <div class="unified-report-body">${sectionsHtml}</div>
        </article>
    `;
}

function downloadInsightsReport() {
    if (!lastInsightsMarkdown) return;
    const reportEl = document.getElementById("insights-markdown");
    const bodyHtml = reportEl ? reportEl.innerHTML : "";
    const rawName = (currentAnalysis?.source_name || "customer_reviews")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .slice(0, 40);
    const filename = `executive_insights_${rawName || "report"}.html`;

    const standaloneHtml = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Executive AI Insights Report</title>
<style>
  :root { --primary: #2563EB; --border: #E2E8F0; --text: #0F172A; --muted: #64748B; --pos: #16A34A; --neg: #DC2626; --neu: #D97706; --pos-bg: #DCFCE7; --neg-bg: #FEE2E2; --neu-bg: #FEF3C7; }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Inter, sans-serif; }
  body { background: #F8FAFC; color: var(--text); padding: 2rem 1.25rem; line-height: 1.6; }
  .unified-report-doc { max-width: 960px; margin: 0 auto; background: #FFFFFF; border: 1px solid var(--border); border-radius: 14px; padding: 2rem 2.25rem; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05); }
  .unified-report-header { border-bottom: 2px solid var(--border); padding-bottom: 1.1rem; margin-bottom: 1.5rem; }
  .unified-report-kicker { font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); margin-bottom: 0.25rem; }
  .unified-report-title { font-size: 1.48rem; font-weight: 800; color: var(--text); }
  .unified-report-meta { display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.86rem; color: var(--muted); margin-top: 0.4rem; }
  .unified-report-kpis { display: flex; flex-wrap: wrap; gap: 1.15rem; margin-top: 0.8rem; padding: 0.65rem 0.9rem; background: #F8FAFC; border: 1px solid var(--border); border-radius: 8px; font-size: 0.88rem; }
  .text-pos { color: var(--pos); } .text-neg { color: var(--neg); } .text-neu { color: var(--neu); }
  .unified-report-section { margin-bottom: 1.65rem; padding-bottom: 1.35rem; border-bottom: 1px solid #F1F5F9; }
  .unified-report-section:last-child { margin-bottom: 0; padding-bottom: 0; border-bottom: none; }
  .report-sec-heading { display: flex; align-items: center; gap: 0.6rem; font-size: 1.12rem; font-weight: 700; color: #0F172A; margin-bottom: 0.8rem; }
  .report-sec-num { display: inline-flex; align-items: center; justify-content: center; width: 25px; height: 25px; border-radius: 7px; background: #EFF6FF; color: #1D4ED8; font-size: 0.82rem; font-weight: 800; }
  .insight-prose { font-size: 0.96rem; line-height: 1.74; color: #1E293B; }
  .insight-prose p { margin-bottom: 0.75rem; } .insight-prose p:last-child { margin-bottom: 0; }
  .insight-sentiment-strip { background: #F8FAFC; border: 1px solid var(--border); border-radius: 10px; padding: 0.8rem 1rem; margin-bottom: 0.95rem; }
  .insight-sentiment-track { height: 11px; border-radius: 999px; overflow: hidden; display: flex; background: #E2E8F0; }
  .seg-pos { background: var(--pos); } .seg-neu { background: var(--neu); } .seg-neg { background: var(--neg); }
  .insight-sentiment-legend { display: flex; flex-wrap: wrap; gap: 1.1rem; margin-top: 0.5rem; font-size: 0.84rem; color: #334155; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.3rem; }
  .dot-pos { background: var(--pos); } .dot-neu { background: var(--neu); } .dot-neg { background: var(--neg); }
  .report-clean-list { margin-left: 1.25rem; display: flex; flex-direction: column; gap: 0.6rem; font-size: 0.95rem; line-height: 1.68; color: #1E293B; }
  .report-clean-list.list-pos li::marker { color: var(--pos); }
  .report-clean-list.list-neg li::marker { color: var(--neg); }
  .report-clean-list.list-warn li::marker { color: var(--neu); }
  .report-clean-list.list-aspect li::marker { color: var(--primary); }
  .report-quote-line { margin-top: 0.8rem; padding: 0.65rem 0.95rem; border-left: 3px solid var(--border); background: #F8FAFC; border-radius: 0 8px 8px 0; font-size: 0.91rem; color: #334155; line-height: 1.65; }
  .report-quote-line.quote-pos { border-left-color: var(--pos); }
  .report-quote-line.quote-neg { border-left-color: var(--neg); }
  .report-inline-note { margin-top: 0.85rem; padding: 0.65rem 0.9rem; background: #F8FAFC; border-left: 3px solid #94A3B8; font-size: 0.86rem; color: #475569; border-radius: 0 6px 6px 0; }
  .report-metric-inline { color: var(--muted); font-size: 0.87rem; }
  .badge { display: inline-block; padding: 0.14rem 0.58rem; border-radius: 999px; font-size: 0.74rem; font-weight: 700; vertical-align: middle; }
  .badge-high { background: var(--neg-bg); color: #B91C1C; } .badge-medium { background: var(--neu-bg); color: #B45309; } .badge-low { background: #DBEAFE; color: #1D4ED8; }
  .tone-pill { display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 0.14rem 0.52rem; border-radius: 999px; text-transform: capitalize; margin: 0 0.2rem; }
  .tone-pill.tone-pos { background: var(--pos-bg); color: #15803D; } .tone-pill.tone-neg { background: var(--neg-bg); color: #B91C1C; } .tone-pill.tone-neu { background: var(--neu-bg); color: #B45309; }
  .rev-cite { display: inline-block; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.74rem; font-weight: 700; background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; padding: 0.04rem 0.38rem; border-radius: 5px; }
  .insight-quote { background: #F8FAFC; color: #334155; font-style: italic; padding: 0.04rem 0.3rem; border-radius: 4px; border-bottom: 1px solid #CBD5E1; }
  .report-rec-stack { display: flex; flex-direction: column; gap: 0.95rem; }
  .report-rec-item { padding: 0.75rem 1rem; border-left: 3px solid var(--primary); background: #FAFCFF; border-radius: 0 8px 8px 0; }
  .report-rec-title { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; font-size: 0.97rem; margin-bottom: 0.45rem; color: #0F172A; }
  .report-rec-details { display: flex; flex-direction: column; gap: 0.3rem; font-size: 0.92rem; line-height: 1.62; color: #1E293B; }
  .report-rec-tag { font-weight: 700; margin-right: 0.25rem; }
  .tag-problem { color: #B91C1C; } .tag-why { color: #B45309; } .tag-action { color: #1D4ED8; }
  .report-conclusion-box { background: #F8FAFF; border: 1px solid #DBEAFE; border-left: 4px solid var(--primary); border-radius: 8px; padding: 1rem 1.15rem; }
  .alert-warn { background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; padding: 0.8rem 1rem; border-radius: 8px; }
  @media print { body { background: #FFFFFF; padding: 0; } .unified-report-doc { box-shadow: none; border: none; padding: 0; } }
</style>
</head>
<body>${bodyHtml}</body>
</html>`;

    const blob = new Blob([standaloneHtml], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function generateInsights() {
    showLoader("Generating Evidence-Grounded Executive Report...");
    try {
        const resp = await fetch("/api/insights/summarize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: SESSION_ID,
                prompt_key: "v3_evidence (Recommended)",
                ...getLlmConfigPayload(),
            }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showError(data.detail || "Could not generate insights.");
            return;
        }
        const sum = data.summary;
        lastInsightsMarkdown = sum.summary_markdown || "";
        renderExecutiveInsightsReport(lastInsightsMarkdown);
    } catch (err) {
        showError(err.message);
    } finally {
        hideLoader();
    }
}

// ---------------------------------------------------------------------------
// Tab 6: RAG Chatbot
// ---------------------------------------------------------------------------
async function warmRagIndexStatus() {
    try {
        await fetch("/api/rag/warmup", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: SESSION_ID }),
        });
    } catch (_) {}
}

function askSampleQuestion(q) {
    document.getElementById("rag-question-input").value = q;
    askRagQuestion();
}

async function askRagQuestion() {
    const inp = document.getElementById("rag-question-input");
    const question = inp.value.trim();
    if (!question) return;
    inp.value = "";

    const chatBox = document.getElementById("chat-history");
    if (chatBox.querySelector(".muted-text") && chatBox.children.length === 1) {
        chatBox.innerHTML = "";
    }
    chatBox.innerHTML += `<div class="chat-msg chat-user"><strong>You:</strong> ${escapeHtml(question)}</div>`;
    const pendingId = "pending-" + Date.now();
    chatBox.innerHTML += `<div id="${pendingId}" class="chat-msg chat-assistant muted-text">Searching reviews & preparing answer...</div>`;
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        const resp = await fetch("/api/rag/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: SESSION_ID, question, top_k: 6, ...getLlmConfigPayload() }),
        });
        const data = await resp.json();
        const pendingEl = document.getElementById(pendingId);
        if (!resp.ok) {
            pendingEl.innerHTML = `<div class="alert alert-error">${escapeHtml(data.detail || "RAG error")}</div>`;
            return;
        }

        const evHtml = (data.retrieved_evidence || []).map(ev => `
            <div class="evidence-card">
                <strong>[${escapeHtml(ev.review_id)}]</strong> ${sentimentBadge(ev.sentiment)}
                <span class="muted-text">Similarity: <code>${ev.similarity_score}</code></span>
                <div style="margin-top:0.25rem;">${escapeHtml(ev.text)}</div>
            </div>
        `).join("");

        pendingEl.className = "chat-msg chat-assistant";
        pendingEl.innerHTML = `
            <div class="markdown-body">${renderSimpleMarkdown(data.answer)}</div>
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-top:0.55rem;">
                ${evHtml ? `<details style="flex:1;"><summary class="section-summary">🔎 View Supporting Reviews (${data.retrieved_evidence.length})</summary>${evHtml}</details>` : "<span></span>"}
                <span class="muted-text" style="font-size:0.75rem;">${escapeHtml(data.mode)}</span>
            </div>
        `;
        chatBox.scrollTop = chatBox.scrollHeight;
    } catch (err) {
        document.getElementById(pendingId).innerText = "Error: " + err.message;
    }
}
