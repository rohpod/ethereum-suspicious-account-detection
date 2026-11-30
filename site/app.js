/* Demo site: renders site/data/*.json (built by `python -m src.site_data`). No dependencies. */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const el = (tag, attrs, children) => {
    const n = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === "class") n.className = v;
        else if (k === "text") n.textContent = v;
        else if (k === "style") n.setAttribute("style", v);
        else n.setAttribute(k, v === true ? "" : v);
      }
    }
    for (const c of [].concat(children || [])) {
      if (c === null || c === undefined) continue;
      n.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return n;
  };
  const f3 = (x) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(3));
  const f2 = (x) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(2));
  const int = (x) => Number(x).toLocaleString("en-US");
  const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
  const signed = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(3);
  const fmtVal = (v) => (v === null || v === undefined ? "n/a"
    : Number(v).toLocaleString("en-US", { maximumSignificantDigits: 4 }));
  const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);

  /* ---------------- tooltip ---------------- */
  const tip = $("#tooltip");
  document.addEventListener("pointermove", (e) => {
    const t = e.target.closest && e.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = e.clientX + 12, y = e.clientY + 14;
    if (x + w > window.innerWidth - 8) x = e.clientX - w - 12;
    if (y + h > window.innerHeight - 8) y = e.clientY - h - 12;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  });
  document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

  /* ---------------- data ---------------- */
  Promise.all([
    fetch("data/summary.json").then((r) => { if (!r.ok) throw new Error("summary.json " + r.status); return r.json(); }),
    fetch("data/accounts.json").then((r) => { if (!r.ok) throw new Error("accounts.json " + r.status); return r.json(); }),
    fetch("data/features.json").then((r) => { if (!r.ok) throw new Error("features.json " + r.status); return r.json(); }),
  ]).then(([summary, accounts, features]) => {
    bindNumbers(summary);
    renderComparison(summary);
    renderToken(summary);
    renderFindings(summary);
    renderAblation(summary);
    renderVariants(summary);
    renderSpeed(summary);
    $("#sources").textContent = summary.sources.join(", ");
    initDemo(accounts, features);
  }).catch((err) => {
    $("#detail").replaceChildren(el("p", { class: "muted",
      text: "Could not load the data files (" + err.message + "). If you opened index.html directly from disk, serve the folder instead, e.g. `python -m http.server` inside site/." }));
  });

  /* ---------------- inline numbers ---------------- */
  function derived(s) {
    const xgbGA = s.comparison.find((r) => r.model === "XGBoost" && r.stage === "GA-tuned");
    const allDef = s.ablation.arms.find((a) => a.features === "all features" && a.search === "defaults");
    const fm = s.final_model;
    return {
      "paper_xgb_acc": xgbGA ? f3(xgbGA.paper_accuracy) : "n/a",
      "pipeline_a_test.synthetic_pct": pct(s.pipeline_a_test.synthetic_fraction),
      "headline.f1": f2(s.headline.f1),
      "headline.f1_ci": f3(s.headline.f1_ci[0]) + "–" + f3(s.headline.f1_ci[1]),
      "ablation.defaults_all": allDef ? f3(allDef.test_f1) : "n/a",
      "ablation.budget": int(s.ablation.budget),
      "speed.speedup": Number(s.speed.speedup).toFixed(1),
      "speed.before_min": Number(s.speed.before_min).toFixed(0),
      "speed.after_min": Number(s.speed.after_min).toFixed(0),
      "speed.n_workers": s.speed.n_workers,
      "test_set.n": int(s.test_set.n),
      "test_set.benign": int(s.test_set.benign),
      "test_set.suspicious": int(s.test_set.suspicious),
      "test_set.majority_accuracy": f3(s.test_set.majority_accuracy),
      "test_set.benign_pct": pct(s.test_set.benign / s.test_set.n),
      "token.rule.blank_suspicious_all": s.token.rule ? int(s.token.rule.blank_suspicious_all) : "n/a",
      "token.rule.blank_benign_all": s.token.rule ? int(s.token.rule.blank_benign_all) : "n/a",
      "token.rule.rule_f1": s.token.rule ? f3(s.token.rule.rule_f1) : "n/a",
      "final_model.desc": fm.imbalance + ", " + fm.threshold + " threshold, " + fm.n_features + " features",
      "final_model.metrics.f1": f3(fm.metrics.f1),
      "final_model.confusion.fp": int(fm.confusion.fp),
      "final_model.confusion.fn": int(fm.confusion.fn),
      "final_model.n_features": fm.n_features,
      "duplicates.rows": s.duplicates ? int(s.duplicates.rows) : "n/a",
      "duplicates.redundant": s.duplicates ? int(s.duplicates.redundant) : "n/a",
      "duplicates.redundant_pct": s.duplicates ? pct(s.duplicates.redundant_ratio, 1) : "n/a",
    };
  }
  function bindNumbers(s) {
    const d = derived(s);
    document.querySelectorAll("[data-k]").forEach((n) => {
      const k = n.getAttribute("data-k");
      const v = k in d ? d[k] : get(s, k);
      if (v !== undefined) n.textContent = v;
    });
  }

  /* ---------------- bar charts ---------------- */
  function barGroup(title, rows, max, ref) {
    const g = el("div", { class: "group", role: "group", "aria-label": title });
    g.append(el("div", { class: "group-title", text: title }));
    rows.forEach((r) => {
      const track = el("div", { class: "bar-track" });
      if (r.value !== null && r.value !== undefined) {
        track.append(el("div", { class: "bar", style: `width:${Math.max(0, r.value) / max * 100}%;background:var(${r.color})` }));
      }
      if (ref && r.ref) track.append(el("div", { class: "ref-line", style: `left:${ref.value / max * 100}%`, "data-tip": ref.label }));
      g.append(el("div", { class: "bar-row", "data-tip": `${title} · ${r.label}: ${r.text}` }, [
        el("div", { class: "bar-label", text: r.label }),
        track,
        el("div", { class: "bar-val", text: r.text }),
      ]));
    });
    return g;
  }

  function renderComparison(s) {
    const root = $("#chart-comparison");
    const rows = s.comparison.filter((r) => r.stage === "GA-tuned");
    const ref = { value: s.test_set.majority_accuracy, label: `Always answering “benign” on B's test set: ${f3(s.test_set.majority_accuracy)}` };
    rows.forEach((r) => {
      root.append(barGroup(r.model + " (GA-tuned), accuracy", [
        { label: "Paper", value: r.paper_accuracy, text: f3(r.paper_accuracy), color: "--s-paper" },
        { label: "Pipeline A", value: r.a_accuracy, text: f3(r.a_accuracy), color: "--s-a" },
        { label: "Pipeline B", value: r.b_accuracy, text: f3(r.b_accuracy), color: "--s-b", ref: true },
      ], 1, ref));
    });
    root.append(el("p", { class: "ref-note", text: `Dashed line on the Pipeline B bars: the ${f3(s.test_set.majority_accuracy)} accuracy of always answering “benign”. On B, Isolation Forest is far below it.` }));

    const t = $("#table-comparison");
    t.append(el("thead", null, el("tr", null, ["Model", "Stage", "Paper acc.", "A acc.", "B acc.", "B F1", "B PR-AUC"].map((h, i) =>
      el("th", { scope: "col", class: i > 1 ? "num" : null, text: h })))));
    const tb = el("tbody");
    s.comparison.forEach((r) => tb.append(el("tr", null, [
      el("th", { scope: "row", text: r.model }), el("td", { text: r.stage }),
      ...[r.paper_accuracy, r.a_accuracy, r.b_accuracy, r.b_f1, r.b_pr_auc].map((v) => el("td", { class: "num", text: f3(v) })),
    ])));
    t.append(tb);
  }

  function renderToken(s) {
    const root = $("#chart-token");
    s.token.f1.forEach((r) => root.append(barGroup(r.model + ", F1", [
      { label: "With token", value: r.with_token_f1, text: f3(r.with_token_f1), color: "--s-tok" },
      { label: "Without", value: r.without_token_f1, text: f3(r.without_token_f1), color: "--s-b" },
    ], 1)));
  }

  function renderSpeed(s) {
    const root = $("#chart-speed");
    const max = Math.max(...s.speed.runs.map((r) => r.before_min));
    s.speed.runs.forEach((r) => root.append(barGroup(`Pipeline ${r.pipeline} · ${r.model} (${Number(r.speedup).toFixed(1)}× faster${r.identical ? ", identical result" : ""})`, [
      { label: "Before", value: r.before_min, text: Number(r.before_min).toFixed(1) + " min", color: "--s-before" },
      { label: "After", value: r.after_min, text: Number(r.after_min).toFixed(1) + " min", color: "--s-b" },
    ], max)));
    root.append(el("p", { class: "ref-note", text: `All six runs: ${s.speed.before_min} min before, ${s.speed.after_min} min after (${Number(s.speed.speedup).toFixed(2)}×).` }));
  }

  /* ---------------- ablation dot plot ---------------- */
  function renderAblation(s) {
    const root = $("#chart-ablation");
    const arms = s.ablation.arms;
    const lo = Math.floor((Math.min(...arms.map((a) => a.f1_ci[0])) - 0.002) * 100) / 100;
    const hi = Math.ceil((Math.max(...arms.map((a) => a.f1_ci[1])) + 0.002) * 100) / 100;
    const x = (v) => ((v - lo) / (hi - lo)) * 100;
    arms.forEach((a) => {
      const isPaper = a.features === "PSO" && a.search === "GA";
      const label = (a.features === "PSO" ? `PSO (${a.n_features})` : `All ${a.n_features}`) + " + " + a.search;
      const tipText = `${label}: test F1 ${f3(a.test_f1)}, 95% CI ${f3(a.f1_ci[0])}–${f3(a.f1_ci[1])}, CV F1 ${f3(a.cv_f1)}` +
        (a.diff_ci[0] !== null ? `; vs PSO + GA ${signed(a.diff_ci[0])} to ${signed(a.diff_ci[1])}` : "");
      root.append(el("div", { class: "dot-row", "data-tip": tipText }, [
        el("div", { class: "dot-label" }, [label, isPaper ? el("span", { class: "muted", text: " (paper)" }) : null]),
        el("div", { class: "dot-track" }, [
          el("div", { class: "dot-ci", style: `left:${x(a.f1_ci[0])}%;width:${x(a.f1_ci[1]) - x(a.f1_ci[0])}%` }),
          el("div", { class: "dot" + (isPaper ? " hl" : ""), style: `left:${x(a.test_f1)}%` }),
        ]),
        el("div", { class: "dot-val", text: f3(a.test_f1) }),
      ]));
    });
    const ticks = el("div", { class: "ticks" });
    for (let v = lo; v <= hi + 1e-9; v += 0.01) ticks.append(el("span", { style: `left:${x(v)}%`, text: v.toFixed(2) }));
    root.append(el("div", { class: "dot-axis", "aria-hidden": "true" }, [el("div"), ticks, el("div")]));
    root.append(el("p", { class: "ref-note", text: `Best by cross-validation: ${s.ablation.best_by_cv}. Orange dot: the paper's recipe (PSO + GA).` }));
  }

  function renderVariants(s) {
    const t = $("#table-variants");
    t.append(el("thead", null, el("tr", null, ["Model", "Baseline F1", "Chosen variant", "Test F1", "Change [95% CI]", "Verdict"].map((h, i) =>
      el("th", { scope: "col", class: i === 1 || i === 3 || i === 4 ? "num" : null, text: h })))));
    const tb = el("tbody");
    s.variants.forEach((v) => {
      const good = v.verdict === "real gain";
      const bad = v.verdict.indexOf("not a gain") >= 0;
      tb.append(el("tr", null, [
        el("th", { scope: "row", text: v.model }),
        el("td", { class: "num", text: f3(v.baseline_f1) }),
        el("td", { text: v.selected_label }),
        el("td", { class: "num", text: f3(v.selected_f1) }),
        el("td", { class: "num", text: v.diff_ci[0] === null ? "n/a" : `${signed(v.diff_ci[0])} to ${signed(v.diff_ci[1])}` }),
        el("td", null, el("span", { class: "badge " + (good ? "b-ok" : bad ? "b-warn" : "b-ben"), text: v.verdict })),
      ]));
    });
    t.append(tb);
  }

  function renderFindings(s) {
    const ul = $("#findings");
    const xgb = s.comparison.find((r) => r.model === "XGBoost" && r.stage === "GA-tuned");
    const tokX = s.token.f1.find((r) => r.model === "XGBoost");
    const tokS = s.token.f1.find((r) => r.model === "SVM");
    const svm = s.variants.find((v) => v.model === "SVM");
    const pg = s.ablation.arms.find((a) => a.features === "PSO" && a.search === "GA");
    const allDef = s.ablation.arms.find((a) => a.features === "all features" && a.search === "defaults");
    const items = [
      ["The paper's evaluation leaks. ", `SMOTE runs before the split, so ${pct(s.pipeline_a_test.synthetic_fraction)} of the paper-style test set (${int(s.pipeline_a_test.synthetic)} of ${int(s.pipeline_a_test.n)} rows) is synthetic. Our replication of that setup reproduces, and even beats, the paper's XGBoost accuracy (${f3(xgb.a_accuracy)} vs ${f3(xgb.paper_accuracy)}).`],
      ["Fixing the leak costs XGBoost little. ", `On real, untouched test accounts XGBoost reaches F1 ${f3(xgb.b_f1)} with the paper's features.`],
      ["But one column is a label proxy. ", s.token.rule ? `A blank “most-sent token” means suspicious in every case; that rule alone scores F1 ${f3(s.token.rule.rule_f1)}. Dropping the token columns lowers XGBoost F1 from ${f3(tokX.with_token_f1)} to ${f3(tokX.without_token_f1)} and SVM from ${f3(tokS.with_token_f1)} to ${f3(tokS.without_token_f1)}.` : ""],
      ["Honest headline: XGBoost F1 " + f2(s.headline.f1) + ". ", `Precision ${f3(s.headline.precision)}, recall ${f3(s.headline.recall)}: ${s.headline.confusion.fp} false alarms and ${s.headline.confusion.fn} missed out of ${int(s.test_set.n)}.`],
      ["PSO and GA add nothing measurable. ", `The paper's PSO + GA recipe scores F1 ${f3(pg.test_f1)}; untuned XGBoost on all features scores ${f3(allDef.test_f1)}. The intervals overlap.`],
      ["Only SVM gains from accuracy tweaks. ", `A tuned decision threshold lifts SVM F1 from ${f3(svm.baseline_f1)} to ${f3(svm.selected_f1)}. XGBoost does not improve, and Isolation Forest ranks accounts worse than chance.`],
      ["GA now runs " + Number(s.speed.speedup).toFixed(1) + "× faster. ", `Parallel evaluation cut all six GA runs from ${s.speed.before_min} to ${s.speed.after_min} minutes, with ${s.speed.all_identical ? "identical" : "different"} results.`],
    ];
    items.forEach(([b, t]) => ul.append(el("li", null, [el("strong", { text: b }), t])));
  }

  /* ---------------- demo ---------------- */
  function initDemo(data, features) {
    const all = data.accounts;
    const thr = data.threshold;
    const list = $("#account-list"), filterSel = $("#filter"), search = $("#search"), count = $("#count");
    let shown = all, current = null;
    const num = (a) => parseInt(a.id.replace(/\D/g, ""), 10);
    const label = (f) => (features[f] ? features[f].label : f);
    const OUT = { correct: ["Correct", "b-ok"], false_alarm: ["False alarm", "b-warn"], missed: ["Missed", "b-warn"] };

    function applyFilter() {
      const f = filterSel.value, q = search.value.trim().replace(/\D/g, "");
      shown = all.filter((a) => {
        if (f === "truth_suspicious" && a.truth !== "suspicious") return false;
        if (f === "truth_benign" && a.truth !== "benign") return false;
        if ((f === "correct" || f === "false_alarm" || f === "missed") && a.outcome !== f) return false;
        if (q && String(num(a)).indexOf(String(parseInt(q, 10))) === -1) return false;
        return true;
      });
      count.textContent = `${int(shown.length)} of ${int(all.length)} accounts`;
      const frag = document.createDocumentFragment();
      shown.forEach((a) => {
        frag.append(el("li", null, el("button", { type: "button", "data-n": num(a), "aria-current": current === a ? "true" : "false" }, [
          el("span", { text: "#" + a.id.split("#")[1] }),
          el("span", { class: "mini", text: `${pctScore(a.score)} · ${OUT[a.outcome][0]}` }),
        ])));
      });
      list.replaceChildren(frag);
      if (shown.length && (!current || shown.indexOf(current) === -1) && q) select(shown[0], false);
    }

    function pctScore(s) {
      if (s < 0.001) return "<0.1%";
      if (s > 0.999) return ">99.9%";
      return (s * 100).toFixed(1) + "%";
    }

    function select(a, focusList) {
      current = a;
      list.querySelectorAll("button[aria-current]").forEach((b) => b.setAttribute("aria-current", b.getAttribute("data-n") == num(a) ? "true" : "false"));
      const btn = list.querySelector(`button[data-n="${num(a)}"]`);
      if (btn) {
        btn.scrollIntoView({ block: "nearest" });
        if (focusList) btn.focus();
      }
      renderDetail(a);
      try { history.replaceState(null, "", "?account=" + num(a) + location.hash); } catch (e) { /* ignore */ }
    }

    function step(d) {
      if (!shown.length) return;
      const i = current ? shown.indexOf(current) : -1;
      const j = i === -1 ? 0 : (i + d + shown.length) % shown.length;
      select(shown[j], false);
    }

    list.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-n]");
      if (b) select(all[parseInt(b.getAttribute("data-n"), 10) - 1], false);
    });
    list.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const b = document.activeElement.closest && document.activeElement.closest("button[data-n]");
      const btns = [...list.querySelectorAll("button[data-n]")];
      const i = b ? btns.indexOf(b) : -1;
      const nb = btns[Math.min(btns.length - 1, Math.max(0, i + (e.key === "ArrowDown" ? 1 : -1)))];
      if (nb) { nb.focus(); select(all[parseInt(nb.getAttribute("data-n"), 10) - 1], true); }
    });
    filterSel.addEventListener("change", () => { applyFilter(); if (shown.length && shown.indexOf(current) === -1) select(shown[0], false); });
    search.addEventListener("input", applyFilter);
    $("#prev").addEventListener("click", () => step(-1));
    $("#next").addEventListener("click", () => step(1));
    $("#random").addEventListener("click", () => { if (shown.length) select(shown[Math.floor(Math.random() * shown.length)], false); });


    /* ---- detail ---- */
    function gauge(score) {
      const cx = 120, cy = 130, r = 92;
      const pt = (p) => { const ang = Math.PI * (1 - p); return [cx + r * Math.cos(ang), cy - r * Math.sin(ang)]; };
      const [x0, y0] = pt(0), [x1, y1] = pt(1), [xs, ys] = pt(Math.max(0.002, score));
      const [tx0, ty0] = [cx + (r - 16) * Math.cos(Math.PI * (1 - thr)), cy - (r - 16) * Math.sin(Math.PI * (1 - thr))];
      const [tx1, ty1] = [cx + (r + 16) * Math.cos(Math.PI * (1 - thr)), cy - (r + 16) * Math.sin(Math.PI * (1 - thr))];
      const color = score >= thr ? "var(--sus)" : "var(--ben)";
      const svg = `<svg class="gauge" viewBox="0 0 240 160" role="img" aria-label="Risk score ${pctScore(score)}, threshold ${thr}">
        <path class="gauge-track" d="M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}"/>
        <path class="gauge-fill" stroke="${color}" d="M${x0} ${y0} A${r} ${r} 0 0 1 ${xs.toFixed(2)} ${ys.toFixed(2)}"/>
        <line class="gauge-thr" x1="${tx0}" y1="${ty0}" x2="${tx1}" y2="${ty1}"/>
        <text class="gauge-sub" x="${tx1}" y="${ty1 - 4}">threshold ${thr}</text>
        <text class="gauge-text" x="${cx}" y="${cy - 8}">${pctScore(score)}</text>
        <text class="gauge-sub" x="${cx}" y="${cy + 14}">risk score</text>
        <text class="gauge-sub" x="${x0 + 4}" y="${cy + 20}">0</text>
        <text class="gauge-sub" x="${x1 - 4}" y="${cy + 20}">1</text>
      </svg>`;
      const wrap = el("div");
      wrap.innerHTML = svg;
      return wrap;
    }

    function badge(kind, text) { return el("span", { class: "badge " + kind, text }); }
    const vBadge = (v) => badge(v === "suspicious" ? "b-sus" : "b-ben", v === "suspicious" ? "Suspicious" : "Benign");

    function renderDetail(a) {
      const d = $("#detail");
      const [oText, oCls] = OUT[a.outcome];
      const outText = a.outcome === "correct" ? "Model agrees with the dataset label"
        : a.outcome === "false_alarm" ? "Benign account flagged as suspicious" : "Suspicious account not flagged";

      const rows = a.top.map((t) => ({ name: label(t.f), desc: features[t.f] ? features[t.f].description : "", val: t.v, c: t.c }));
      rows.push({ name: `Other ${a.n_rest} features combined`, desc: "Sum of the pushes from all remaining features.", val: null, c: a.rest, rest: true });
      const maxAbs = Math.max(0.05, ...rows.map((r) => Math.abs(r.c)));

      const chart = el("div", { class: "contrib", role: "list", "aria-label": "Feature contributions" });
      rows.forEach((r) => {
        const w = Math.abs(r.c) / maxAbs * 48;
        const dir = r.c >= 0 ? "pos" : "neg";
        const bar = el("div", { class: `c-bar ${r.rest ? "rest" : dir}`, style: r.c >= 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%` });
        const numEl = el("div", { class: "c-num", text: signed(r.c), style: r.c >= 0 ? "right:calc(50% + 6px)" : "left:calc(50% + 6px)" });
        const towards = r.c >= 0 ? "towards suspicious" : "towards benign";
        chart.append(el("div", { class: "c-row", role: "listitem", "data-tip": (r.desc ? r.desc + " " : "") + `Push: ${signed(r.c)} log-odds ${towards}.`,
          "aria-label": `${r.name}${r.val !== null ? ", value " + fmtVal(r.val) : ""}: ${signed(r.c)} ${towards}` }, [
          el("div", { class: "c-name" }, [r.name, r.val !== null ? el("span", { class: "val", text: "value: " + fmtVal(r.val) }) : null]),
          el("div", { class: "c-track", "aria-hidden": "true" }, [el("div", { class: "c-axis" }), bar, numEl]),
        ]));
      });

      const baseP = 1 / (1 + Math.exp(-a.base));
      d.replaceChildren(
        el("div", { class: "detail-head" }, [el("h3", { text: a.id }), badge(oCls, oText)]),
        el("div", { class: "summary-grid" }, [
          gauge(a.score),
          el("dl", { class: "verdict-list" }, [
            el("dt", { text: "Model verdict" }), el("dd", null, vBadge(a.verdict)),
            el("dt", { text: "Dataset label" }), el("dd", null, vBadge(a.truth)),
            el("dt", { text: "Result" }), el("dd", { text: outText }),
          ]),
        ]),
        el("p", { class: "explain", text: `The model gives this account a ${pctScore(a.score)} probability of being suspicious; it flags accounts at ${thr} or above. ` +
          `Below is why: every account starts from the same value (${signed(a.base)} log-odds, about ${pctScore(baseP)}), and each feature pushes it up or down. ` +
          `The pushes add up to ${signed(a.margin)} log-odds.` }),
        el("div", { class: "c-legend", "aria-hidden": "true" }, [el("span", { class: "l", text: "← towards benign" }), el("span", { class: "r", text: "towards suspicious →" })]),
        chart,
        el("p", { class: "c-foot", text: "Values are the account's raw (unscaled) feature values. Pushes are XGBoost's own per-feature contributions (pred_contribs), in log-odds; they explain this model, not real-world causes." }),
      );
    }

    applyFilter();
    let start = all[0];
    const m = /[?&]account=(\d+)/.exec(location.search);
    if (m && all[parseInt(m[1], 10) - 1]) start = all[parseInt(m[1], 10) - 1];
    else {
      const firstSus = all.find((a) => a.truth === "suspicious" && a.outcome === "correct");
      if (firstSus) start = firstSus;
    }
    select(start, false);
  }
})();
