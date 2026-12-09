/* LiveClaim Modular Frontend Core (zero dependencies, shared across all UI themes).
 * Preserves exact trace contents, proportional timestamps, EN/ES translations,
 * YouTube IFrame API sync, byte-exact citation indicators, and Model & Telemetry view.
 */
(function (global) {
  "use strict";

  const PUBLISHER_NAMES = {
    "bls.gov": "Bureau of Labor Statistics",
    "bea.gov": "Bureau of Economic Analysis",
    "federalreserve.gov": "Federal Reserve",
    "fred.stlouisfed.org": "FRED (St. Louis Fed)",
    "stlouisfed.org": "St. Louis Fed",
    "fbi.gov": "FBI",
    "defense.gov": "U.S. Dept. of Defense",
    "sigar.mil": "SIGAR (U.S. Inspector General)",
    "cdc.gov": "CDC",
    "cms.gov": "CMS",
    "medicaid.gov": "Medicaid.gov",
    "census.gov": "U.S. Census Bureau",
    "cbo.gov": "Congressional Budget Office",
    "congress.gov": "Congress.gov",
    "sec.gov": "U.S. SEC",
    "eia.gov": "U.S. Energy Information Admin.",
    "ustr.gov": "U.S. Trade Representative",
    "who.int": "World Health Organization",
    "imf.org": "IMF",
    "worldbank.org": "World Bank",
    "oecd.org": "OECD",
    "ec.europa.eu": "European Commission",
    "eurostat.ec.europa.eu": "Eurostat",
    "ecb.europa.eu": "European Central Bank",
    "ine.es": "INE (España)",
    "bde.es": "Banco de España",
    "seg-social.es": "Seguridad Social",
    "sepe.es": "SEPE",
    "hacienda.gob.es": "Ministerio de Hacienda",
    "agenciatributaria.es": "Agencia Tributaria",
    "airef.es": "AIReF",
    "poderjudicial.es": "CGPJ (Poder Judicial)",
    "ree.es": "Red Eléctrica (REE)",
    "boe.es": "BOE",
    "congreso.es": "Congreso de los Diputados",
    "mivau.gob.es": "Ministerio de Vivienda",
    "interior.gob.es": "Ministerio del Interior",
    "planderecuperacion.gob.es": "Plan de Recuperación",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "efe.com": "Agencia EFE",
    "europapress.es": "Europa Press",
    "bbc.com": "BBC News",
    "kff.org": "KFF",
    "pewresearch.org": "Pew Research Center",
    "brookings.edu": "Brookings Institution",
    "taxfoundation.org": "Tax Foundation",
    "crfb.org": "CRFB",
    "funcas.es": "Funcas",
    "pbs.org": "PBS NewsHour",
    "npr.org": "NPR",
    "rtve.es": "RTVE",
    "cnbc.com": "CNBC",
    "nytimes.com": "The New York Times",
    "wsj.com": "The Wall Street Journal",
    "washingtonpost.com": "The Washington Post",
    "ft.com": "Financial Times",
    "economist.com": "The Economist",
    "elpais.com": "El País",
    "elmundo.es": "El Mundo",
    "abc.es": "ABC",
    "lavanguardia.com": "La Vanguardia",
    "newtral.es": "Newtral",
    "maldita.es": "Maldita.es",
    "chequeado.com": "Chequeado",
  };

  const OFFICIAL_DOMAINS = [
    "bls.gov", "bea.gov", "federalreserve.gov", "fred.stlouisfed.org", "stlouisfed.org", "fbi.gov",
    "defense.gov", "sigar.mil", "cdc.gov", "cms.gov", "medicaid.gov", "census.gov",
    "cbo.gov", "congress.gov", "sec.gov", "eia.gov", "ustr.gov", "who.int",
    "imf.org", "worldbank.org", "oecd.org", "ec.europa.eu", "eurostat.ec.europa.eu",
    "ecb.europa.eu", "ine.es", "bde.es", "seg-social.es", "sepe.es",
    "hacienda.gob.es", "agenciatributaria.es", "airef.es", "poderjudicial.es",
    "ree.es", "boe.es", "congreso.es", "mivau.gob.es", "interior.gob.es",
    "planderecuperacion.gob.es",
  ];

  const CLIP_LABELS = {
    "es_debate_29n_2026": "1 · Spain Debate (29-N)",
    "abc_debate_balanced_2024": "2 · US Debate",
    "fomc_powell_2025_03_19": "3 · FOMC Briefing",
  };

  const CLIP_COVERAGE = {
    "es_debate_29n_2026": "12 sampled turns from 98-min broadcast (10:18–72:44)",
    "abc_debate_balanced_2024": "14 sampled turns from 105-min broadcast (05:05–75:51)",
    "fomc_powell_2025_03_19": "11 consecutive turns from opening briefing (00:12–03:39)",
  };

  const RATE_H200_PER_SEC = 0.0011;
  const RATE_TAVILY_PER_QUERY = 0.01;
  const RATE_FIRECRAWL_SCRAPE = 0.004;
  const RATE_WHITECIRCLE_CHK = 0.0005;
  const RATE_WHISPER_PER_MIN = 0.006;

  function esc(s) {
    return String(s || "").replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function cleanDisplayQuote(q) {
    return String(q || "")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1");
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0");
  }

  function fmtTimecode(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0") + ":00";
  }

  function hostFromUrl(url) {
    try {
      return new URL(url).hostname.replace(/^www\./, "").toLowerCase();
    } catch {
      return "";
    }
  }

  function isOfficialSource(url) {
    const h = hostFromUrl(url);
    if (!h) return false;
    if (h.endsWith(".gov") || h.endsWith(".mil") || h.endsWith(".gob.es") || h.endsWith(".europa.eu")) return true;
    return OFFICIAL_DOMAINS.some(function (d) { return h === d || h.endsWith("." + d); });
  }

  function publisherLabel(url) {
    const h = hostFromUrl(url);
    if (!h) return "Source";
    const entries = Object.entries(PUBLISHER_NAMES);
    for (let i = 0; i < entries.length; i++) {
      const dom = entries[i][0];
      const label = entries[i][1];
      if (h === dom || h.endsWith("." + dom)) return label;
    }
    return h;
  }

  function verdictText(verdict) {
    if (verdict === "REFUTED") return "FALSE";
    if (verdict === "CONFLICTING") return "DISPUTED";
    if (verdict === "SUPPORTED") return "TRUE";
    if (verdict === "UNVERIFIABLE") return "UNVERIFIED";
    return verdict || "UNVERIFIED";
  }

  function verdictSymbol(verdict) {
    if (verdict === "REFUTED") return "✕";
    if (verdict === "CONFLICTING") return "!";
    if (verdict === "SUPPORTED") return "✓";
    return "?";
  }

  function stanceText(stance) {
    if (stance === "REFUTES") return "Contradicts claim";
    if (stance === "SUPPORTS") return "Supports claim";
    return stance || "Context";
  }

  function clipHasTranslations(clip) {
    return Boolean(clip && (clip.turns || []).some(function (it) { return it.turn && it.turn.text_en; }));
  }

  function computeDotPositions(clip, claims, minGap) {
    const start = Number(clip.clip_start_s ?? 0);
    const end = Math.max(start + 1, Number(clip.clip_end_s ?? (start + 100)));
    const span = end - start;
    const minP = 3;
    const maxP = 97;
    const gap = typeof minGap === "number" ? minGap : 2.4;
    const pos = claims.map(function (fc) {
      const frac = Math.max(0, Math.min(1, (fc.startS - start) / span));
      return minP + frac * (maxP - minP);
    });
    for (let i = 1; i < pos.length; i++) {
      if (pos[i] - pos[i - 1] < gap) pos[i] = pos[i - 1] + gap;
    }
    if (pos.length && pos[pos.length - 1] > maxP) {
      pos[pos.length - 1] = maxP;
      for (let i = pos.length - 2; i >= 0; i--) {
        if (pos[i + 1] - pos[i] < gap) pos[i] = pos[i + 1] - gap;
      }
      if (pos[0] < minP) {
        pos[0] = minP;
        for (let i = 1; i < pos.length; i++) {
          pos[i] = Math.max(pos[i], pos[i - 1] + 1.4);
        }
      }
    }
    return pos;
  }

  function groupEvidenceBySource(verif) {
    const srcById = {};
    (verif.retrieved_sources || []).forEach(function (s) { srcById[s.source_id] = s; });
    const grouped = [];
    const bySid = {};
    (verif.annotated_evidence || []).forEach(function (ev) {
      const sid = ev.source_id || "S?";
      if (!bySid[sid]) {
        bySid[sid] = { source_id: sid, src: srcById[sid] || null, quotes: [] };
        grouped.push(bySid[sid]);
      }
      bySid[sid].quotes.push(ev);
    });
    return grouped;
  }

  function computeTelemetryStats(clips) {
    let turnsTotal = 0, skipTurns = 0, checkTurns = 0, pledgesFiltered = 0;
    let totalVerifs = 0, shownVerifs = 0, refuted = 0, supported = 0, conflicting = 0, unv = 0;
    let exactVerifs = 0, wcClean = 0, wcCalls = 0;
    let consultedUrls = 0, keptUniqueSources = 0, firecrawlScrapes = 0, tavilySnippets = 0, queryCount = 0;
    let triageMsSum = 0, verifyMsSum = 0, wcMsSum = 0, retrievalMsSum = 0;
    const domainCounts = {};
    const rows = [];

    clips.forEach(function (c) {
      (c.turns || []).forEach(function (item) {
        const t = item.turn || {};
        turnsTotal += 1;
        triageMsSum += Number(item.triage_ms || 0);
        pledgesFiltered += (item.filtered_pledges || []).length;
        if (item.action === "CHECK") checkTurns += 1;
        else skipTurns += 1;
        if (Number(item.whitecircle_ms || 0) > 0) wcMsSum += Number(item.whitecircle_ms || 0);

        (item.verifications || []).forEach(function (v) {
          totalVerifs += 1;
          const vf = v.verification || {};
          const vd = vf.verdict || "UNVERIFIABLE";
          if (vd === "REFUTED") refuted += 1;
          else if (vd === "SUPPORTED") supported += 1;
          else if (vd === "CONFLICTING") conflicting += 1;
          else unv += 1;

          if (vd !== "UNVERIFIABLE") shownVerifs += 1;
          if (v.all_quotes_byte_exact) exactVerifs += 1;
          if (v.whitecircle_flagged === false) wcClean += 1;
          if (v.whitecircle_flagged !== null && v.whitecircle_flagged !== undefined) wcCalls += 1;

          verifyMsSum += Number(v.verify_ms || 0);
          retrievalMsSum += Number(v.retrieval_ms || 0);

          const srcs = v.retrieved_sources || [];
          const citedIds = new Set((v.annotated_evidence || []).map(function (e) { return e.source_id; }));
          consultedUrls += srcs.length;
          keptUniqueSources += citedIds.size;
          const queries = (v.claim && v.claim.search_queries) || [];
          queryCount += Math.max(1, Math.min(3, queries.length || 2));

          srcs.forEach(function (s) {
            if (s.retrieval_backend === "firecrawl") firecrawlScrapes += 1;
            else tavilySnippets += 1;
            const h = hostFromUrl(s.url);
            if (h && citedIds.has(s.source_id)) domainCounts[h] = (domainCounts[h] || 0) + 1;
          });

          rows.push({
            clipTitle: CLIP_LABELS[c.clip_id] || c.clip_id,
            timestamp: t.timestamp || "00:00",
            speaker: t.speaker || "",
            verdict: vd,
            claim: (v.claim || {}).atomic_claim || "",
            queries: queries,
            verifyMs: Number(v.verify_ms || 0),
            retrievalMs: Number(v.retrieval_ms || 0),
            srcs: srcs,
            citedIds: citedIds,
          });
        });
      });
    });

    const totalGpuSec = (triageMsSum + verifyMsSum) / 1000;
    const gpuCost = totalGpuSec * RATE_H200_PER_SEC;
    const tavilyCost = queryCount * RATE_TAVILY_PER_QUERY;
    const firecrawlCost = firecrawlScrapes * RATE_FIRECRAWL_SCRAPE;
    const wcCost = wcCalls * RATE_WHITECIRCLE_CHK;
    const totalCost = gpuCost + tavilyCost + firecrawlCost + wcCost;
    const savedBySkip = skipTurns * ((2 * RATE_TAVILY_PER_QUERY) + (3 * RATE_FIRECRAWL_SCRAPE));

    return {
      clipCount: clips.length,
      turnsTotal: turnsTotal,
      skipTurns: skipTurns,
      checkTurns: checkTurns,
      pledgesFiltered: pledgesFiltered,
      totalVerifs: totalVerifs,
      shownVerifs: shownVerifs,
      refuted: refuted,
      supported: supported,
      conflicting: conflicting,
      unv: unv,
      exactVerifs: exactVerifs,
      wcClean: wcClean,
      wcCalls: wcCalls,
      consultedUrls: consultedUrls,
      keptUniqueSources: keptUniqueSources,
      firecrawlScrapes: firecrawlScrapes,
      tavilySnippets: tavilySnippets,
      queryCount: queryCount,
      meanTriageMs: triageMsSum / Math.max(1, turnsTotal),
      meanVerifyMs: verifyMsSum / Math.max(1, totalVerifs),
      meanRetrievalMs: retrievalMsSum / Math.max(1, totalVerifs),
      meanWcMs: wcMsSum / Math.max(1, checkTurns),
      totalGpuSec: totalGpuSec,
      gpuCost: gpuCost,
      tavilyCost: tavilyCost,
      firecrawlCost: firecrawlCost,
      wcCost: wcCost,
      totalCost: totalCost,
      savedBySkip: savedBySkip,
      topDomains: Object.entries(domainCounts).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 8),
      rows: rows,
    };
  }

  function renderSourceCards(v, useEn, opts) {
    const mode = (opts && opts.sourceStyle) || "card";
    const grouped = groupEvidenceBySource(v);
    if (!grouped.length) {
      return '<div class="lc-empty-sources">No verbatim passage matched threshold.</div>';
    }
    return grouped.map(function (grp, gIdx) {
      const src = grp.src;
      const pub = src ? publisherLabel(src.url) : "Source";
      const officialTag = src && isOfficialSource(src.url) ? '<span class="lc-official-tag">Official Data</span>' : "";
      const pubDate = src && src.published_date && src.published_date !== "unknown"
        ? " · " + src.published_date.slice(0, 10)
        : "";
      const srcTitle = src ? ((useEn && src.title_en) ? src.title_en : src.title) : "";
      const backend = (src && src.retrieval_backend) || "web";
      const refNum = mode === "footnote" ? '<span class="lc-fn-num">[' + (gIdx + 1) + "]</span>" : "";

      const quotesHtml = grp.quotes.map(function (ev) {
        const hasEnQ = useEn && ev.quote_en && ev.quote_en !== ev.quote;
        const mainQ = hasEnQ ? ev.quote_en : ev.quote;
        const exactLabel = ev.byte_exact
          ? (hasEnQ ? "✓ Verbatim (ES source)" : "✓ Verbatim")
          : "⚠ Non-exact";
        return (
          '<div class="lc-quote-row">' +
            '<div class="lc-quote-meta">' +
              '<span class="lc-stance ' + esc(ev.stance) + '">' + esc(stanceText(ev.stance)) + "</span>" +
              '<span class="lc-exact ' + (ev.byte_exact ? "" : "non-exact") + '">' + exactLabel + "</span>" +
            "</div>" +
            '<p class="lc-source-quote">“' + esc(cleanDisplayQuote(mainQ)) + '”</p>' +
            (hasEnQ ? '<div class="lc-source-orig">Original ES: “' + esc(cleanDisplayQuote(ev.quote)) + '”</div>' : "") +
          "</div>"
        );
      }).join("");

      return (
        '<div class="lc-source-item">' +
          '<div class="lc-source-top">' +
            '<div class="lc-source-pub-wrap">' + refNum + '<span class="lc-publisher">' + esc(pub) + "</span>" + officialTag + '<span class="lc-pub-date">' + esc(pubDate) + "</span></div>" +
            '<span class="lc-backend">' + esc(backend) + "</span>" +
          "</div>" +
          (src ? '<a class="lc-source-link" href="' + esc(src.url) + '" target="_blank" rel="noreferrer">' + esc(srcTitle) + " ↗</a>" : "") +
          quotesHtml +
        "</div>"
      );
    }).join("");
  }

  function defaultRenderCard(ctx) {
    const fc = ctx.fc;
    const useEn = ctx.useEn;
    const opts = ctx.opts || {};
    const t = fc.item.turn || {};
    const v = fc.verif;
    const vf = v.verification || {};
    const verdict = vf.verdict || "UNVERIFIABLE";
    const claimObj = v.claim || {};
    const spokenDisplay = useEn && claimObj.speaker_quote_en ? claimObj.speaker_quote_en : claimObj.speaker_quote;
    const spokenCaption = useEn && claimObj.speaker_quote_en && claimObj.speaker_quote_en !== claimObj.speaker_quote
      ? '<span class="lc-trans-caption">Original ES: “' + esc(claimObj.speaker_quote) + '”</span>'
      : "";

    const evidenceBoxHtml = vf.concise_correction
      ? (
        '<div class="lc-correction ' + esc(verdict) + '">' +
          "<strong>" + (verdict === "REFUTED" ? "What the evidence shows" : "Evidence note") + "</strong>" +
          "<div>" + esc(vf.concise_correction) + "</div>" +
        "</div>"
      )
      : (
        opts.showSupportedNote && verdict === "SUPPORTED"
          ? '<div class="lc-correction SUPPORTED"><strong>Verified by retrieved records</strong><div>Cited source passages corroborate the exact figure or statement without contradiction.</div></div>'
          : ""
      );

    const evRows = renderSourceCards(v, useEn, opts);
    const allConsulted = (v.retrieved_sources || []).map(function (s) {
      const tTitle = (useEn && s.title_en) ? s.title_en : s.title;
      return (
        "<li>" +
          "<strong>" + esc(publisherLabel(s.url)) + "</strong>: " +
          '<a href="' + esc(s.url) + '" target="_blank" rel="noreferrer">' + esc(tTitle) + " ↗</a> " +
          '<span class="lc-muted">(' + esc(s.retrieval_backend || "web") + ")</span>" +
        "</li>"
      );
    }).join("");

    const safetyNote = v.whitecircle_flagged === false ? "Passed" : (v.whitecircle_flagged === true ? "Flagged" : "N/A");
    const verifySec = ((Number(v.verify_ms || 0) + Number(fc.item.triage_ms || 0)) / 1000).toFixed(2);
    const retSec = (Number(v.retrieval_ms || 0) / 1000).toFixed(1);

    if (opts.cardLayout === "diff") {
      return (
        '<div class="lc-verdict-row">' +
          '<span class="lc-verdict-stamp ' + esc(verdict) + '"><span class="lc-sym">' + verdictSymbol(verdict) + "</span> " + esc(verdictText(verdict)) + "</span>" +
          '<span class="lc-claim-who">' + esc(t.speaker) + ' · <span class="lc-mono">' + esc(t.timestamp) + "</span></span>" +
        "</div>" +
        '<div class="lc-diff-grid">' +
          '<div class="lc-diff-col lc-diff-claim">' +
            '<div class="lc-eyebrow">What Was Claimed</div>' +
            '<h2 class="lc-claim-headline">' + esc(claimObj.atomic_claim) + "</h2>" +
            (spokenDisplay ? '<blockquote class="lc-spoken">“' + esc(spokenDisplay) + '”' + spokenCaption + "</blockquote>" : "") +
            evidenceBoxHtml +
          "</div>" +
          '<div class="lc-diff-col lc-diff-evidence">' +
            '<div class="lc-eyebrow">Verified Record (' + groupEvidenceBySource(v).length + " sources cited)</div>" +
            '<div class="lc-source-list">' + evRows + "</div>" +
          "</div>" +
        "</div>" +
        '<div class="lc-reader-footer">' +
          '<div class="lc-meta-line">Gemma-4 26B SMPO · Compute ' + verifySec + "s · Retrieval " + retSec + "s · White Circle: " + safetyNote + "</div>" +
          "<details><summary>Inspect all " + (v.retrieved_sources || []).length + " consulted URLs &amp; raw timing</summary>" +
          '<ul class="lc-consulted-list">' + allConsulted + "</ul></details>" +
        "</div>"
      );
    }

    return (
      '<div class="lc-verdict-row">' +
        '<span class="lc-verdict-stamp ' + esc(verdict) + '"><span class="lc-sym">' + verdictSymbol(verdict) + "</span> " + esc(verdictText(verdict)) + "</span>" +
        '<span class="lc-claim-who">' + esc(t.speaker) + ' · <span class="lc-mono">' + esc(t.timestamp) + "</span></span>" +
      "</div>" +
      '<h2 class="lc-claim-headline">' + esc(claimObj.atomic_claim) + "</h2>" +
      (spokenDisplay ? '<blockquote class="lc-spoken">“' + esc(spokenDisplay) + '”' + spokenCaption + "</blockquote>" : "") +
      evidenceBoxHtml +
      '<div class="lc-eyebrow">Sources Cited (' + groupEvidenceBySource(v).length + ")</div>" +
      '<div class="lc-source-list">' + evRows + "</div>" +
      '<div class="lc-reader-footer">' +
        '<div class="lc-meta-line">Gemma-4 26B SMPO · Compute ' + verifySec + "s · Retrieval " + retSec + "s · White Circle: " + safetyNote + "</div>" +
        "<details><summary>Inspect all " + (v.retrieved_sources || []).length + " consulted URLs &amp; raw timing</summary>" +
        '<ul class="lc-consulted-list">' + allConsulted + "</ul></details>" +
      "</div>"
    );
  }

  function defaultRenderTelemetry(videoBundle, telemetryScope, onScopeChange) {
    const selectedClips = telemetryScope === "all"
      ? videoBundle.clips
      : videoBundle.clips.filter(function (c) { return c.clip_id === telemetryScope; });
    const st = computeTelemetryStats(selectedClips.length ? selectedClips : videoBundle.clips);

    const scopeBtns = [
      '<button class="lc-scope-btn ' + (telemetryScope === "all" ? "active" : "") + '" data-scope="all">All ' + videoBundle.clips.length + " Broadcasts</button>",
    ].concat(videoBundle.clips.map(function (c) {
      return '<button class="lc-scope-btn ' + (telemetryScope === c.clip_id ? "active" : "") + '" data-scope="' + esc(c.clip_id) + '">' + esc(CLIP_LABELS[c.clip_id] || c.clip_id) + "</button>";
    })).join("");

    const retentionPct = st.consultedUrls ? Math.round((st.keptUniqueSources / st.consultedUrls) * 100) : 0;
    const skipSavingsPct = st.turnsTotal ? Math.round((st.skipTurns / st.turnsTotal) * 100) : 0;
    const exactPct = st.totalVerifs ? ((st.exactVerifs / st.totalVerifs) * 100).toFixed(1) : "0.0";
    const wcPct = st.totalVerifs ? ((st.wcClean / st.totalVerifs) * 100).toFixed(1) : "0.0";
    const costPerClaim = st.totalVerifs ? (st.totalCost / st.totalVerifs) : 0;
    const projOneHour = (40 * costPerClaim) + (60 * RATE_WHISPER_PER_MIN);
    const maxLat = Math.max(1, st.meanRetrievalMs, st.meanVerifyMs, st.meanTriageMs, st.meanWcMs);

    const rowsHtml = st.rows.map(function (r) {
      const domTags = r.srcs.map(function (s) {
        const h = hostFromUrl(s.url);
        const kept = r.citedIds.has(s.source_id);
        const pdate = s.published_date && s.published_date !== "unknown" ? " · " + esc(s.published_date.slice(0, 10)) : "";
        return (
          '<div class="lc-src-log-row">' +
            '<span class="' + (kept ? "lc-tag-kept" : "lc-tag-dropped") + '">' + (kept ? "KEPT &amp; CITED" : "CONSULTED") + "</span> " +
            "<strong>" + esc(publisherLabel(s.url)) + "</strong> " +
            '<span class="lc-muted">(' + esc(h) + " · " + esc(s.retrieval_backend || "web") + pdate + ")</span> — " +
            '<a href="' + esc(s.url) + '" target="_blank" rel="noreferrer">' + esc((s.title_en || s.title || "").slice(0, 88)) + " ↗</a>" +
          "</div>"
        );
      }).join("");

      return (
        "<tr>" +
          '<td class="lc-mono lc-nowrap">' + esc(r.clipTitle.split("·")[0].trim()) + " · " + esc(r.timestamp) + "</td>" +
          '<td><span class="lc-verdict-stamp lc-stamp-sm ' + esc(r.verdict) + '">' + esc(verdictText(r.verdict)) + "</span></td>" +
          "<td>" +
            '<div class="lc-log-claim"><strong>' + esc(r.speaker) + ":</strong> " + esc(r.claim) + "</div>" +
            "<details><summary>" + r.srcs.length + " consulted → " + r.citedIds.size + " kept (" + r.queries.length + " queries)</summary>" +
              '<div class="lc-log-detail">' +
                '<div class="lc-log-queries"><strong>Queries:</strong> ' + r.queries.map(function (q) { return "<code>" + esc(q) + "</code>"; }).join(" · ") + "</div>" +
                domTags +
              "</div>" +
            "</details>" +
          "</td>" +
          '<td class="lc-mono lc-nowrap">' + (r.verifyMs / 1000).toFixed(2) + "s GPU<br/>" + (r.retrievalMs / 1000).toFixed(1) + "s I/O</td>" +
        "</tr>"
      );
    }).join("");

    return {
      html: (
        '<div class="lc-tech-toolbar">' +
          '<h2 class="lc-tech-title">Architecture, Latency &amp; Source Telemetry</h2>' +
          '<div class="lc-scope-bar" id="telemetryScopeBar">' + scopeBtns + "</div>" +
        "</div>" +
        '<div class="lc-tech-grid">' +
          '<div class="lc-tech-card">' +
            "<h3>Model &amp; Halo Post-Training</h3>" +
            '<p class="lc-tech-desc">Base model <code>google/gemma-4-26B-A4B-it</code> (MoE: 26B total, 4B active) fine-tuned with <strong>Halo 1.3.0 Stage-1 SFT + Stage-2 SMPO</strong> (EP=2 LoRA, vLLM on Modal H200).</p>' +
            '<div class="lc-kpi-grid">' +
              '<div class="lc-kpi"><div class="lc-kpi-val">0.7478 → 0.8993</div><div class="lc-kpi-lbl">Canonical 3-seed pass rate (+15.15 pp, 341 rows)</div></div>' +
              '<div class="lc-kpi"><div class="lc-kpi-val">0.9567 / 1.000</div><div class="lc-kpi-lbl">GSM8K retention · Format-IF (0/341 fences)</div></div>' +
            "</div>" +
            '<div class="lc-pipe-flow">' +
              '<div class="lc-pipe-step"><strong>1 · Stream</strong>Whisper ASR or live captions into speaker turns</div>' +
              '<div class="lc-pipe-step"><strong>2 · Mode 1</strong><code>SKIP</code> vs <code>CHECK</code> + queries</div>' +
              '<div class="lc-pipe-step"><strong>3 · Fetch</strong>Tavily + Firecrawl (1 URL/domain)</div>' +
              '<div class="lc-pipe-step"><strong>4 · Mode 2</strong>Verdict + verbatim check + White Circle</div>' +
            "</div>" +
          "</div>" +
          '<div class="lc-tech-card">' +
            "<h3>Real-Time Latency Profile (" + st.turnsTotal + " turns · " + st.totalVerifs + " claims)</h3>" +
            '<p class="lc-tech-desc">Model compute runs in real time (~1.6s–2.0s per step); wall-clock delay is dominated by external Tavily + Firecrawl web scraping.</p>' +
            '<div class="lc-bar-row"><div class="lc-bar-head"><span>Mode-1 Triage (GPU / turn)</span><strong class="lc-mono">' + st.meanTriageMs.toFixed(0) + ' ms</strong></div><div class="lc-bar-track"><div class="lc-bar-fill gpu" style="width:' + Math.max(4, (st.meanTriageMs / maxLat) * 100).toFixed(1) + '%"></div></div></div>' +
            '<div class="lc-bar-row"><div class="lc-bar-head"><span>Mode-2 Verify (GPU / claim)</span><strong class="lc-mono">' + st.meanVerifyMs.toFixed(0) + ' ms</strong></div><div class="lc-bar-track"><div class="lc-bar-fill gpu" style="width:' + Math.max(4, (st.meanVerifyMs / maxLat) * 100).toFixed(1) + '%"></div></div></div>' +
            '<div class="lc-bar-row"><div class="lc-bar-head"><span>White Circle Guard (/ turn)</span><strong class="lc-mono">' + st.meanWcMs.toFixed(0) + ' ms</strong></div><div class="lc-bar-track"><div class="lc-bar-fill guard" style="width:' + Math.max(3, (st.meanWcMs / maxLat) * 100).toFixed(1) + '%"></div></div></div>' +
            '<div class="lc-bar-row"><div class="lc-bar-head"><span>External Retrieval I/O (/ claim)</span><strong class="lc-mono">' + (st.meanRetrievalMs / 1000).toFixed(1) + ' s</strong></div><div class="lc-bar-track"><div class="lc-bar-fill io" style="width:100%"></div></div></div>' +
          "</div>" +
          '<div class="lc-tech-card">' +
            "<h3>Source Funnel &amp; Selection Guardrails</h3>" +
            '<div class="lc-kpi-grid">' +
              '<div class="lc-kpi"><div class="lc-kpi-val">' + st.consultedUrls + " → " + st.keptUniqueSources + '</div><div class="lc-kpi-lbl">Consulted URLs → Cited Unique (' + retentionPct + "% kept)</div></div>" +
              '<div class="lc-kpi"><div class="lc-kpi-val">' + st.firecrawlScrapes + " / " + st.tavilySnippets + '</div><div class="lc-kpi-lbl">Firecrawl full scrapes vs Tavily snippets</div></div>' +
              '<div class="lc-kpi"><div class="lc-kpi-val">' + st.exactVerifs + "/" + st.totalVerifs + " (" + exactPct + '%)</div><div class="lc-kpi-lbl">Deterministic byte-exact quote grounding</div></div>' +
              '<div class="lc-kpi"><div class="lc-kpi-val">' + st.wcClean + "/" + st.totalVerifs + " (" + wcPct + '%)</div><div class="lc-kpi-lbl">White Circle policy clean verifications</div></div>' +
            "</div>" +
            '<div class="lc-rule-pills">' +
              '<span class="lc-rule-pill">Skip turns filtered: ' + st.skipTurns + "/" + st.turnsTotal + " (" + skipSavingsPct + "%)</span>" +
              '<span class="lc-rule-pill">Future pledges dropped: ' + st.pledgesFiltered + "</span>" +
              '<span class="lc-rule-pill">Max 1 URL per root domain</span>' +
              '<span class="lc-rule-pill">0 social / YouTube aggregators</span>' +
              '<span class="lc-rule-pill">No gov PR self-citations</span>' +
              '<span class="lc-rule-pill">Event-year freshness filter</span>' +
              '<span class="lc-rule-pill">Pre-event causal cutoff (end_date in live_stream.py)</span>' +
            "</div>" +
          "</div>" +
          '<div class="lc-tech-card">' +
            "<h3>Estimated Search &amp; Compute Spend (Unit Economics)</h3>" +
            '<p class="lc-tech-desc">Transparent estimate derived from measured trace call counts and standard public API rates.</p>' +
            '<div class="lc-table-wrap"><table class="lc-table">' +
              "<thead><tr><th>Component</th><th>Measured Volume</th><th>Assumed Rate</th><th>Est. Spend</th></tr></thead>" +
              "<tbody>" +
                "<tr><td>Modal H200 GPU</td><td>" + st.totalGpuSec.toFixed(1) + "s compute</td><td>$" + RATE_H200_PER_SEC.toFixed(4) + '/s</td><td class="lc-mono">$' + st.gpuCost.toFixed(3) + "</td></tr>" +
                "<tr><td>Tavily queries</td><td>~" + st.queryCount + " queries</td><td>$" + RATE_TAVILY_PER_QUERY.toFixed(3) + '/query</td><td class="lc-mono">$' + st.tavilyCost.toFixed(3) + "</td></tr>" +
                "<tr><td>Firecrawl scrapes</td><td>" + st.firecrawlScrapes + " full pages</td><td>$" + RATE_FIRECRAWL_SCRAPE.toFixed(3) + '/page</td><td class="lc-mono">$' + st.firecrawlCost.toFixed(3) + "</td></tr>" +
                "<tr><td>White Circle audit</td><td>" + st.wcCalls + " API checks</td><td>$" + RATE_WHITECIRCLE_CHK.toFixed(4) + '/check</td><td class="lc-mono">$' + st.wcCost.toFixed(3) + "</td></tr>" +
                "<tr><td><strong>Total across scope</strong></td><td><strong>" + st.totalVerifs + " claims (" + st.shownVerifs + " shown)</strong></td><td><strong>$" + costPerClaim.toFixed(3) + ' / claim</strong></td><td class="lc-mono"><strong>$' + st.totalCost.toFixed(2) + "</strong></td></tr>" +
              "</tbody>" +
            "</table></div>" +
            '<p class="lc-tech-desc" style="margin-top:10px;">Mode-1 <code>SKIP</code> saved ~<strong>$' + st.savedBySkip.toFixed(2) + "</strong> across " + st.skipTurns + " skipped turns. A live 60-min broadcast (~40 claims + Whisper $0.006/min) costs ~<strong>$" + projOneHour.toFixed(2) + "</strong>.</p>" +
          "</div>" +
        "</div>" +
        '<div class="lc-tech-card" style="margin-top:18px;">' +
          "<h3>Per-Claim Retrieval &amp; Source Selection Log (" + st.rows.length + " claims inspected)</h3>" +
          '<p class="lc-tech-desc">Expand any claim to compare all consulted candidate URLs against the cited subset.</p>' +
          '<div class="lc-table-wrap"><table class="lc-table lc-inspector-table">' +
            "<thead><tr><th>Clip · Time</th><th>Verdict</th><th>Claim &amp; Retrieved vs Kept Sources</th><th>Latency</th></tr></thead>" +
            "<tbody>" + rowsHtml + "</tbody>" +
          "</table></div>" +
        "</div>"
      ),
      bind: function (host) {
        host.querySelectorAll("#telemetryScopeBar button").forEach(function (btn) {
          btn.onclick = function () { onScopeChange(btn.dataset.scope || "all"); };
        });
      },
    };
  }

  function init(opts) {
    opts = opts || {};
    const params = new URLSearchParams(global.location.search);
    let videoBundle = null;
    let activeClipIdx = Math.max(0, parseInt(params.get("clip") || "0", 10) || 0);
    let activeView = params.get("view") === "telemetry" ? "telemetry" : "demo";
    let telemetryScope = "all";
    let showEnglishTranslation = params.get("lang") !== "es";
    let verdictFilter = "ALL";
    let flatClaims = [];
    let dotPositions = [];
    let abstainedCount = 0;
    let initialClaimParam = params.has("claim") ? parseInt(params.get("claim"), 10) : null;
    let pinnedClaimIdx = null;
    let lastReaderKey = "";
    let lastTrackKey = "";
    let lastListKey = "";
    let ytPlayer = null;
    let ytReady = false;
    let ytPollTimer = null;
    let simTimer = null;
    let currentTimeSec = 0;

    function byId(id) { return document.getElementById(id); }

    function syncUrlState() {
      try {
        const u = new URL(global.location.href);
        u.searchParams.set("clip", String(activeClipIdx));
        const ai = activeClaimIndex();
        if (ai >= 0) u.searchParams.set("claim", String(ai));
        u.searchParams.set("view", activeView);
        u.searchParams.set("lang", showEnglishTranslation ? "en" : "es");
        global.history.replaceState(null, "", u.pathname + u.search);
      } catch {}
    }

    function getActiveClip() {
      if (!videoBundle || !videoBundle.clips || !videoBundle.clips.length) return null;
      if (activeClipIdx >= videoBundle.clips.length) activeClipIdx = 0;
      return videoBundle.clips[activeClipIdx];
    }

    function buildFlatClaims(clip) {
      const out = [];
      let omitted = 0;
      (clip.turns || []).forEach(function (item, turnIdx) {
        const t = item.turn || {};
        (item.verifications || []).forEach(function (verif, verifIdx) {
          const vd = (verif.verification || {}).verdict || "UNVERIFIABLE";
          if (vd === "UNVERIFIABLE") {
            omitted += 1;
            return;
          }
          out.push({
            turnIdx: turnIdx,
            verifIdx: verifIdx,
            verdict: vd,
            startS: Number(t.start_s ?? 0),
            endS: Number(t.end_s ?? (Number(t.start_s ?? 0) + 10)),
            item: item,
            verif: verif,
          });
        });
      });
      abstainedCount = omitted;
      return out;
    }

    function activeClaimIndex() {
      if (!flatClaims.length) return -1;
      if (pinnedClaimIdx !== null && flatClaims[pinnedClaimIdx]) return pinnedClaimIdx;
      let latest = 0;
      flatClaims.forEach(function (fc, idx) {
        if (currentTimeSec >= fc.startS - 0.5) latest = idx;
      });
      return latest;
    }

    function stopSimClock() {
      if (simTimer) {
        clearInterval(simTimer);
        simTimer = null;
        const btn = byId("simPlayBtn");
        if (btn) btn.classList.remove("active");
      }
    }

    function seekToSec(sec) {
      stopSimClock();
      currentTimeSec = sec;
      if (ytPlayer && ytReady && typeof ytPlayer.seekTo === "function") {
        ytPlayer.seekTo(sec, true);
        ytPlayer.playVideo();
      }
      renderUI();
    }

    function selectFlatClaim(idx, shouldSeek) {
      if (idx < 0 || idx >= flatClaims.length) return;
      pinnedClaimIdx = idx;
      if (shouldSeek) seekToSec(flatClaims[idx].startS);
      else renderUI();
    }

    function renderSummaryStrip() {
      const strip = byId("clipSummaryStrip");
      if (!strip) return;
      let f = 0, d = 0, tr = 0;
      flatClaims.forEach(function (fc) {
        if (fc.verdict === "REFUTED") f += 1;
        else if (fc.verdict === "CONFLICTING") d += 1;
        else if (fc.verdict === "SUPPORTED") tr += 1;
      });
      strip.innerHTML =
        '<span class="lc-sum-chip REFUTED"><strong>' + f + "</strong> FALSE</span>" +
        '<span class="lc-sum-chip CONFLICTING"><strong>' + d + "</strong> DISPUTED</span>" +
        '<span class="lc-sum-chip SUPPORTED"><strong>' + tr + "</strong> TRUE</span>" +
        (abstainedCount > 0 ? '<span class="lc-sum-chip UNVERIFIABLE"><strong>' + abstainedCount + "</strong> OMITTED</span>" : "");
    }

    function renderTrack(clip, activeIdx) {
      const start = Number(clip.clip_start_s ?? 0);
      const end = Math.max(start + 1, Number(clip.clip_end_s ?? (start + 100)));
      const span = end - start;
      const frac = Math.max(0, Math.min(1, (currentTimeSec - start) / span));
      const pct = pinnedClaimIdx !== null && activeIdx >= 0 && dotPositions[activeIdx] !== undefined
        ? dotPositions[activeIdx]
        : (3 + frac * 94);
      const fill = byId("trackFill");
      if (fill) fill.style.width = pct + "%";

      const trackKey = activeClipIdx + ":" + activeIdx + ":" + verdictFilter;
      if (trackKey === lastTrackKey) return;
      lastTrackKey = trackKey;

      const dotsHost = byId("trackDots");
      if (!dotsHost) return;
      dotsHost.innerHTML = "";
      flatClaims.forEach(function (fc, idx) {
        const p = dotPositions[idx] !== undefined ? dotPositions[idx] : 50;
        const dimmed = verdictFilter !== "ALL" && fc.verdict !== verdictFilter;
        const btn = document.createElement("button");
        btn.className = "dot " + esc(fc.verdict) + (idx === activeIdx ? " selected" : "") + (dimmed ? " dimmed" : "");
        btn.style.left = p + "%";
        btn.title = (fc.item.turn || {}).timestamp + " · " + verdictText(fc.verdict) + " — " + ((fc.verif.claim || {}).atomic_claim || "");
        btn.onclick = function (e) {
          e.stopPropagation();
          selectFlatClaim(idx, true);
        };
        dotsHost.appendChild(btn);
      });
    }

    function renderOptionalLists(activeIdx) {
      const listKey = activeClipIdx + ":" + activeIdx + ":" + verdictFilter;
      if (listKey === lastListKey) return;
      lastListKey = listKey;

      const idxList = byId("claimIndexList");
      if (idxList) {
        idxList.innerHTML = "";
        flatClaims.forEach(function (fc, idx) {
          if (verdictFilter !== "ALL" && fc.verdict !== verdictFilter) return;
          const t = fc.item.turn || {};
          const cl = fc.verif.claim || {};
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "lc-idx-item " + esc(fc.verdict) + (idx === activeIdx ? " active" : "");
          btn.innerHTML =
            '<div class="lc-idx-top">' +
              '<span class="lc-idx-badge ' + esc(fc.verdict) + '">' + verdictSymbol(fc.verdict) + " " + esc(verdictText(fc.verdict)) + "</span>" +
              '<span class="lc-mono lc-idx-time">' + esc(t.timestamp) + "</span>" +
            "</div>" +
            '<div class="lc-idx-claim">' + esc(cl.atomic_claim || "") + "</div>" +
            '<div class="lc-idx-spk">' + esc(t.speaker || "") + "</div>";
          btn.onclick = function () { selectFlatClaim(idx, true); };
          idxList.appendChild(btn);
        });
      }

      const carousel = byId("claimCarousel");
      if (carousel) {
        carousel.innerHTML = "";
        flatClaims.forEach(function (fc, idx) {
          if (verdictFilter !== "ALL" && fc.verdict !== verdictFilter) return;
          const t = fc.item.turn || {};
          const cl = fc.verif.claim || {};
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "lc-car-card " + esc(fc.verdict) + (idx === activeIdx ? " active" : "");
          btn.innerHTML =
            '<div class="lc-car-head">' +
              '<span class="lc-idx-badge ' + esc(fc.verdict) + '">' + verdictSymbol(fc.verdict) + " " + esc(verdictText(fc.verdict)) + "</span>" +
              '<span class="lc-mono">' + esc(t.timestamp) + "</span>" +
            "</div>" +
            '<div class="lc-car-text">' + esc(cl.atomic_claim || "") + "</div>" +
            '<div class="lc-car-spk">#' + (idx + 1) + " · " + esc(t.speaker || "") + "</div>";
          btn.onclick = function () { selectFlatClaim(idx, true); };
          carousel.appendChild(btn);
          if (idx === activeIdx && typeof btn.scrollIntoView === "function") {
            setTimeout(function () {
              btn.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
            }, 0);
          }
        });
      }
    }

    function renderChyron(fc, activeIdx) {
      const ch = byId("videoChyronOverlay");
      if (!ch) return;
      if (!fc) {
        ch.innerHTML = "";
        return;
      }
      const t = fc.item.turn || {};
      const cl = fc.verif.claim || {};
      ch.innerHTML =
        '<span class="lc-chyron-tag ' + esc(fc.verdict) + '">' + verdictSymbol(fc.verdict) + " " + esc(verdictText(fc.verdict)) + "</span>" +
        '<span class="lc-chyron-body"><strong>' + esc(t.speaker) + " (" + esc(t.timestamp) + "):</strong> " + esc(cl.atomic_claim || "") + "</span>" +
        '<span class="lc-chyron-cnt">' + String(activeIdx + 1).padStart(2, "0") + "/" + String(flatClaims.length).padStart(2, "0") + "</span>";
    }

    function renderFocusedReader(clip, fc, activeIdx) {
      const useEn = clipHasTranslations(clip) && showEnglishTranslation;
      const renderKey = activeClipIdx + ":" + activeIdx + ":" + (pinnedClaimIdx === null ? "sync" : "pin") + ":" + (useEn ? "en" : "orig");
      if (renderKey === lastReaderKey) return;
      lastReaderKey = renderKey;

      const counter = byId("claimCounter");
      const bigNum = byId("bigClaimNum");
      const syncText = byId("syncStatusText");
      const resumeBtn = byId("resumeSyncBtn");
      const body = byId("focusedCardBody");
      const prevBtn = byId("prevClaimBtn");
      const nextBtn = byId("nextClaimBtn");

      if (prevBtn) prevBtn.disabled = activeIdx <= 0;
      if (nextBtn) nextBtn.disabled = activeIdx < 0 || activeIdx >= flatClaims.length - 1;

      if (!fc) {
        if (counter) counter.textContent = "No claims checked";
        if (bigNum) bigNum.textContent = "00/00";
        if (syncText) syncText.textContent = "";
        if (resumeBtn) resumeBtn.classList.add("hidden");
        if (body) body.innerHTML = '<div class="lc-empty-sources">No factual claims triggered in this clip.</div>';
        return;
      }

      if (counter) counter.textContent = "Claim " + (activeIdx + 1) + " of " + flatClaims.length;
      if (bigNum) bigNum.textContent = String(activeIdx + 1).padStart(2, "0") + " / " + String(flatClaims.length).padStart(2, "0");
      if (pinnedClaimIdx !== null) {
        if (syncText) syncText.textContent = "Pinned selection";
        if (resumeBtn) resumeBtn.classList.remove("hidden");
      } else {
        if (syncText) syncText.textContent = "Synced with video";
        if (resumeBtn) resumeBtn.classList.add("hidden");
      }

      if (body) {
        const renderer = typeof opts.renderCard === "function" ? opts.renderCard : defaultRenderCard;
        body.innerHTML = renderer({
          clip: clip,
          fc: fc,
          activeIdx: activeIdx,
          total: flatClaims.length,
          useEn: useEn,
          opts: opts,
          helpers: global.LiveClaimApp.helpers,
        });
      }
      renderChyron(fc, activeIdx);
    }

    function buildTranscriptDom(clip) {
      const box = byId("transcriptFeed");
      if (!box) return;
      box.innerHTML = "";
      const hasEn = clipHasTranslations(clip);
      const ey = byId("transcriptEyebrow");
      if (ey) {
        ey.textContent = (hasEn && showEnglishTranslation)
          ? "Sampled Captions & Triage · Translated from Spanish"
          : "Sampled Captions & Triage";
      }
      (clip.turns || []).forEach(function (item, idx) {
        const t = item.turn || {};
        const s0 = Number(t.start_s ?? 0);
        const actionable = (item.verifications || []).filter(function (v) {
          return (v.verification || {}).verdict !== "UNVERIFIABLE";
        });
        const isSkip = item.action !== "CHECK" || !actionable.length;
        const badgeHtml = isSkip
          ? '<span class="lc-turn-skip-tag">' + (item.action === "CHECK" ? "inconclusive" : "skipped") + "</span>"
          : '<span class="lc-turn-verdicts">' + esc(actionable.map(function (v) { return verdictText((v.verification || {}).verdict); }).join(" · ")) + "</span>";
        const displayText = (hasEn && showEnglishTranslation && t.text_en) ? t.text_en : (t.text || "");
        const div = document.createElement("div");
        div.className = "turn" + (isSkip ? " skip-turn" : "");
        div.dataset.turnIdx = String(idx);
        div.innerHTML =
          '<div class="turn-meta">' +
            '<div><span class="turn-time">' + esc(t.timestamp) + '</span><span class="turn-speaker">' + esc(t.speaker) + "</span></div>" +
            "<div>" + badgeHtml + "</div>" +
          "</div>" +
          '<div class="turn-body">' + esc(displayText) + "</div>";
        div.onclick = function () {
          const firstClaimIdx = flatClaims.findIndex(function (fc) { return fc.turnIdx === idx; });
          if (firstClaimIdx >= 0) selectFlatClaim(firstClaimIdx, true);
          else {
            pinnedClaimIdx = null;
            seekToSec(s0);
          }
        };
        box.appendChild(div);
      });
    }

    function renderTranscriptStates(clip, focusedTurnIdx, focusedClaim) {
      const box = byId("transcriptFeed");
      if (!box) return;
      const useEn = clipHasTranslations(clip) && showEnglishTranslation;
      for (let i = 0; i < box.children.length; i++) {
        const div = box.children[i];
        const idx = Number(div.dataset.turnIdx);
        const item = clip.turns[idx];
        const t = (item && item.turn) || {};
        const s0 = Number(t.start_s ?? 0);
        const s1 = Number(t.end_s ?? (s0 + 10));
        div.classList.toggle("active-now", currentTimeSec >= s0 && currentTimeSec <= s1);
        div.classList.toggle("selected-turn", idx === focusedTurnIdx);
        const bodyEl = div.querySelector(".turn-body");
        if (bodyEl) {
          const baseText = (useEn && t.text_en) ? t.text_en : (t.text || "");
          let html = esc(baseText);
          if (idx === focusedTurnIdx && focusedClaim && focusedClaim.verif.claim) {
            const rawQ = (useEn && focusedClaim.verif.claim.speaker_quote_en)
              ? focusedClaim.verif.claim.speaker_quote_en
              : focusedClaim.verif.claim.speaker_quote;
            if (rawQ) {
              const eq = esc(rawQ);
              html = html.replace(eq, '<mark class="spoken-hit">' + eq + "</mark>");
            }
          }
          if (bodyEl.innerHTML !== html) bodyEl.innerHTML = html;
        }
      }
    }

    function updateLangPill(clip) {
      const pill = byId("langTogglePill");
      if (!pill) return;
      if (clipHasTranslations(clip)) {
        pill.classList.remove("hidden");
        const enBtn = byId("langEnBtn");
        const esBtn = byId("langEsBtn");
        if (enBtn) enBtn.classList.toggle("active", showEnglishTranslation);
        if (esBtn) esBtn.classList.toggle("active", !showEnglishTranslation);
      } else {
        pill.classList.add("hidden");
      }
    }

    function bindFilterBar() {
      const bar = byId("verdictFilterBar");
      if (!bar) return;
      bar.querySelectorAll("button[data-filter]").forEach(function (btn) {
        btn.classList.toggle("active", btn.dataset.filter === verdictFilter);
        btn.onclick = function () {
          verdictFilter = btn.dataset.filter || "ALL";
          bar.querySelectorAll("button[data-filter]").forEach(function (b) {
            b.classList.toggle("active", b.dataset.filter === verdictFilter);
          });
          lastTrackKey = "";
          lastListKey = "";
          if (verdictFilter !== "ALL") {
            const cur = activeClaimIndex();
            if (cur < 0 || !flatClaims[cur] || flatClaims[cur].verdict !== verdictFilter) {
              const first = flatClaims.findIndex(function (fc) { return fc.verdict === verdictFilter; });
              if (first >= 0) pinnedClaimIdx = first;
            }
          }
          renderUI();
        };
      });
    }

    function renderUI() {
      const clip = getActiveClip();
      if (!clip) return;
      const clk = byId("clockDisplay");
      if (clk) clk.textContent = opts.useTimecode ? fmtTimecode(currentTimeSec) : fmtTime(currentTimeSec);
      const activeIdx = activeClaimIndex();
      const fc = activeIdx >= 0 ? flatClaims[activeIdx] : null;
      renderTrack(clip, activeIdx);
      renderFocusedReader(clip, fc, activeIdx);
      renderOptionalLists(activeIdx);
      renderTranscriptStates(clip, fc ? fc.turnIdx : -1, fc);
      syncUrlState();
    }

    function renderTelemetryView() {
      const host = byId("techView");
      if (!host) return;
      if (!videoBundle || !videoBundle.clips) {
        host.innerHTML = '<div class="lc-tech-card">Trace not loaded yet.</div>';
        return;
      }
      const rendered = defaultRenderTelemetry(videoBundle, telemetryScope, function (nextScope) {
        telemetryScope = nextScope;
        renderTelemetryView();
      });
      host.innerHTML = rendered.html;
      rendered.bind(host);
    }

    function setActiveView(view) {
      activeView = view;
      const isDemo = view === "demo";
      const demoEl = byId("demoView");
      const techEl = byId("techView");
      const clipBar = byId("clipButtons");
      const tabB = byId("tabBroadcast");
      const tabT = byId("tabTelemetry");
      if (demoEl) demoEl.classList.toggle("hidden", !isDemo);
      if (techEl) techEl.classList.toggle("hidden", isDemo);
      if (clipBar) clipBar.classList.toggle("hidden", !isDemo);
      if (tabB) tabB.classList.toggle("active", isDemo);
      if (tabT) tabT.classList.toggle("active", !isDemo);
      if (!isDemo) {
        stopSimClock();
        renderTelemetryView();
      }
      syncUrlState();
    }

    function selectClip(idx, preserveClaimIdx) {
      stopSimClock();
      activeClipIdx = idx;
      verdictFilter = "ALL";
      pinnedClaimIdx = null;
      lastReaderKey = "";
      lastTrackKey = "";
      lastListKey = "";
      const clip = getActiveClip();
      if (!clip) return;
      flatClaims = buildFlatClaims(clip);
      dotPositions = computeDotPositions(clip, flatClaims, opts.minDotGap);
      if (typeof preserveClaimIdx === "number" && preserveClaimIdx >= 0 && preserveClaimIdx < flatClaims.length) {
        pinnedClaimIdx = preserveClaimIdx;
        currentTimeSec = flatClaims[preserveClaimIdx].startS;
      } else {
        currentTimeSec = Number(clip.clip_start_s ?? 0);
      }

      document.querySelectorAll("#clipButtons button").forEach(function (b, i) {
        b.classList.toggle("active", i === activeClipIdx);
      });
      const sub = byId("clipSubtitle");
      if (sub) {
        const cov = CLIP_COVERAGE[clip.clip_id];
        sub.textContent = cov
          ? clip.title + " (" + clip.event_date + ") · " + cov
          : clip.title + " (" + clip.event_date + ")";
      }
      const leg = byId("timelineLegend");
      if (leg) {
        leg.textContent = abstainedCount > 0
          ? flatClaims.length + " verified claims (" + abstainedCount + " inconclusive hidden)"
          : flatClaims.length + " verified claims";
      }
      const startS = Number(clip.clip_start_s ?? 0);
      const endS = Math.max(startS + 1, Number(clip.clip_end_s ?? (startS + 100)));
      if (byId("axisStart")) byId("axisStart").textContent = fmtTime(startS);
      if (byId("axisMid")) byId("axisMid").textContent = fmtTime((startS + endS) / 2);
      if (byId("axisEnd")) byId("axisEnd").textContent = fmtTime(endS);

      renderSummaryStrip();
      bindFilterBar();
      updateLangPill(clip);
      buildTranscriptDom(clip);

      if (ytPlayer && ytReady && clip.youtube_id && typeof ytPlayer.cueVideoById === "function") {
        ytPlayer.cueVideoById({ videoId: clip.youtube_id, startSeconds: Math.floor(currentTimeSec || clip.clip_start_s || 0) });
      }
      renderUI();
    }

    function initBundle(data) {
      if (!data || !Array.isArray(data.clips) || !data.clips.length) return;
      videoBundle = data;
      const bar = byId("clipButtons");
      if (bar) {
        bar.innerHTML = "";
        videoBundle.clips.forEach(function (c, idx) {
          const b = document.createElement("button");
          b.className = "clip-btn";
          b.textContent = CLIP_LABELS[c.clip_id] || ((idx + 1) + " · " + c.title.split("—")[0].trim());
          b.onclick = function () { selectClip(idx); };
          bar.appendChild(b);
        });
      }
      if (activeClipIdx >= videoBundle.clips.length) activeClipIdx = 0;
      const initClaim = (typeof initialClaimParam === "number" && !Number.isNaN(initialClaimParam)) ? initialClaimParam : null;
      initialClaimParam = null;
      selectClip(activeClipIdx, initClaim);
      if (activeView === "telemetry") setActiveView("telemetry");
    }

    // Controls binding
    if (byId("tabBroadcast")) byId("tabBroadcast").onclick = function () { setActiveView("demo"); };
    if (byId("tabTelemetry")) byId("tabTelemetry").onclick = function () { setActiveView("telemetry"); };
    if (byId("langEnBtn")) byId("langEnBtn").onclick = function () {
      showEnglishTranslation = true;
      const c = getActiveClip();
      if (c) { updateLangPill(c); buildTranscriptDom(c); renderUI(); }
    };
    if (byId("langEsBtn")) byId("langEsBtn").onclick = function () {
      showEnglishTranslation = false;
      const c = getActiveClip();
      if (c) { updateLangPill(c); buildTranscriptDom(c); renderUI(); }
    };
    if (byId("prevClaimBtn")) byId("prevClaimBtn").onclick = function () {
      const idx = activeClaimIndex();
      if (idx > 0) selectFlatClaim(idx - 1, true);
    };
    if (byId("nextClaimBtn")) byId("nextClaimBtn").onclick = function () {
      const idx = activeClaimIndex();
      if (idx >= 0 && idx < flatClaims.length - 1) selectFlatClaim(idx + 1, true);
    };
    if (byId("resumeSyncBtn")) byId("resumeSyncBtn").onclick = function () {
      pinnedClaimIdx = null;
      renderUI();
    };
    if (byId("claimTrack")) byId("claimTrack").onclick = function (e) {
      const clip = getActiveClip();
      if (!clip) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const start = Number(clip.clip_start_s ?? 0);
      const end = Number(clip.clip_end_s ?? (start + 100));
      pinnedClaimIdx = null;
      seekToSec(start + frac * (end - start));
    };
    if (byId("ytPlayPauseBtn")) byId("ytPlayPauseBtn").onclick = function () {
      if (!ytPlayer || !ytReady) return;
      stopSimClock();
      if (ytPlayer.getPlayerState() === 1) ytPlayer.pauseVideo();
      else ytPlayer.playVideo();
    };
    if (byId("ytRestartBtn")) byId("ytRestartBtn").onclick = function () {
      const c = getActiveClip();
      if (c) { pinnedClaimIdx = null; seekToSec(Number(c.clip_start_s || 0)); }
    };
    if (byId("simPlayBtn")) byId("simPlayBtn").onclick = function (e) {
      if (simTimer) { stopSimClock(); return; }
      const c = getActiveClip();
      if (!c) return;
      pinnedClaimIdx = null;
      if (ytPlayer && ytReady && typeof ytPlayer.pauseVideo === "function") ytPlayer.pauseVideo();
      if (currentTimeSec < Number(c.clip_start_s || 0) || currentTimeSec > Number(c.clip_end_s || 99999)) {
        currentTimeSec = Number(c.clip_start_s || 0);
      }
      e.target.classList.add("active");
      const stepS = (Number(c.clip_end_s || 200) - Number(c.clip_start_s || 0)) > 600 ? 15.0 : 2.0;
      simTimer = setInterval(function () {
        currentTimeSec += stepS;
        renderUI();
        if (currentTimeSec >= Number(c.clip_end_s || 200) + 1) stopSimClock();
      }, 250);
    };

    // Keyboard navigation (ArrowLeft / ArrowRight when not focused in inputs)
    document.addEventListener("keydown", function (e) {
      if (activeView !== "demo") return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowLeft") {
        const idx = activeClaimIndex();
        if (idx > 0) selectFlatClaim(idx - 1, false);
      } else if (e.key === "ArrowRight") {
        const idx = activeClaimIndex();
        if (idx >= 0 && idx < flatClaims.length - 1) selectFlatClaim(idx + 1, false);
      }
    });

    // YouTube IFrame API
    global.onYouTubeIframeAPIReady = function () {
      const host = byId("ytPlayerHost");
      if (!host) return;
      const clip = getActiveClip();
      const vid = (clip && clip.youtube_id) || "0ge5WDh_fho";
      const startS = Math.floor(currentTimeSec || (clip && clip.clip_start_s) || 0);
      ytPlayer = new YT.Player("ytPlayerHost", {
        videoId: vid,
        playerVars: { start: startS, rel: 0, modestbranding: 1, enablejsapi: 1 },
        events: {
          onReady: function () {
            ytReady = true;
            if (ytPollTimer) clearInterval(ytPollTimer);
            ytPollTimer = setInterval(function () {
              if (ytPlayer && typeof ytPlayer.getPlayerState === "function") {
                const st = ytPlayer.getPlayerState();
                if (st === 1 || st === 2) {
                  stopSimClock();
                  currentTimeSec = Number(ytPlayer.getCurrentTime() || 0);
                  renderUI();
                }
              }
            }, 250);
          },
          onError: function () {
            const note = byId("ytFallbackNote");
            if (note) note.classList.remove("hidden");
          },
        },
      });
    };

    // Load video trace (supports both live server and standalone Space/Lovable SPA hosting)
    function fetchJsonStrict(url) {
      return fetch(url).then(function (r) {
        const ct = (r.headers && r.headers.get("content-type")) || "";
        if (!r.ok || (ct && ct.indexOf("html") !== -1)) throw new Error("not json");
        return r.json();
      });
    }
    var isLocalLive =
      typeof window !== "undefined" &&
      window.location &&
      (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");
    var traceUrls = isLocalLive
      ? ["/api/video-trace", "./video_demo_trace.json", "/video_demo_trace.json", "../../artifacts/video_demo_trace.json"]
      : ["./video_demo_trace.json", "/video_demo_trace.json", "/api/video-trace", "../../artifacts/video_demo_trace.json"];
    (function loadNext(idx) {
      if (idx >= traceUrls.length) return;
      fetchJsonStrict(traceUrls[idx])
        .then(function (d) {
          if (d && d.clips) initBundle(d);
          else loadNext(idx + 1);
        })
        .catch(function () {
          loadNext(idx + 1);
        });
    })(0);

    const ytTag = document.createElement("script");
    ytTag.src = "https://www.youtube.com/iframe_api";
    document.head.appendChild(ytTag);

    return { selectClip: selectClip, selectFlatClaim: selectFlatClaim, setActiveView: setActiveView };
  }

  global.LiveClaimApp = {
    init: init,
    helpers: {
      esc: esc,
      cleanDisplayQuote: cleanDisplayQuote,
      fmtTime: fmtTime,
      fmtTimecode: fmtTimecode,
      hostFromUrl: hostFromUrl,
      isOfficialSource: isOfficialSource,
      publisherLabel: publisherLabel,
      verdictText: verdictText,
      verdictSymbol: verdictSymbol,
      stanceText: stanceText,
      groupEvidenceBySource: groupEvidenceBySource,
      renderSourceCards: renderSourceCards,
      CLIP_LABELS: CLIP_LABELS,
      CLIP_COVERAGE: CLIP_COVERAGE,
    },
  };
})(window);
