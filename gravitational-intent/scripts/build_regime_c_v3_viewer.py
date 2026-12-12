"""Build a self-contained HTML conversation viewer directly from verbatim Regime C v3 session JSON logs.

Reads every ``results/regime_c_v3/sessions/*.json`` file (which stores the exact expanded
``messages_sent_to_model``, ``tool_calls``, ``raw_response_text``, ``messages_after_turn``,
decoupled AST/regex intent adherence, bleed, syntax, exec error, and telemetry) and writes
``results/regime_c_v3/regime_c_v3_convo_viewer.html``.

Pure Python standard library — safe to run on Colab or locally.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Regime C v3 — Verbatim Coding Conversation &amp; Tool-Call Dashboard</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #0f172a;
      --card: #1e293b;
      --card2: #0b1220;
      --border: #334155;
      --fg: #f1f5f9;
      --muted: #94a3b8;
      --primary: #38bdf8;
      --ok: #4ade80;
      --warn: #fbbf24;
      --err: #f87171;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f8fafc;
        --card: #ffffff;
        --card2: #f1f5f9;
        --border: #cbd5e1;
        --fg: #0f172a;
        --muted: #475569;
        --primary: #0284c7;
        --ok: #15803d;
        --warn: #b45309;
        --err: #b91c1c;
      }
    }
    body { background: var(--bg); color: var(--fg); font-family: ui-sans-serif, system-ui, sans-serif; }
    .c-card { background: var(--card); border: 1px solid var(--border); }
    .c-box { background: var(--card2); border: 1px solid var(--border); }
    .c-muted { color: var(--muted); }
    .c-ok { color: var(--ok); }
    .c-warn { color: var(--warn); }
    .c-err { color: var(--err); }
    .c-pri { color: var(--primary); }
  </style>
</head>
<body class="p-4 md:p-6 m-0 antialiased">
  <div class="max-w-7xl mx-auto space-y-4">
    <div class="c-card rounded-xl p-4 space-y-3">
      <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-2">
        <div>
          <h1 class="text-lg font-semibold">Regime C v3 — Verbatim Conversation, Tool-Call &amp; Error Explorer</h1>
          <p class="text-xs c-muted">100% verbatim logged prompts, <code class="font-mono">messages_sent_to_model</code>, tool calls, literal <code class="font-mono">raw_response_text</code>, and decoupled Intent vs. Syntax/Exec diagnostics.</p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <select id="sessionSelect" class="c-box rounded-lg px-2.5 py-1.5 text-xs font-mono"></select>
          <select id="viewSelect" class="c-box rounded-lg px-2.5 py-1.5 text-xs font-medium">
            <option value="history">Full Convo History (Turns 1..T)</option>
            <option value="compare">Compare All Modes at Turn T</option>
          </select>
        </div>
      </div>

      <div id="modeTabs" class="flex flex-wrap gap-1.5 pt-2 border-t border-slate-700/40"></div>

      <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-700/40">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-xs c-muted font-medium">Turn:</span>
          <button id="prevBtn" class="c-box px-2 py-1 rounded text-xs font-mono cursor-pointer">←</button>
          <div id="turnChips" class="flex flex-wrap gap-1"></div>
          <button id="nextBtn" class="c-box px-2 py-1 rounded text-xs font-mono cursor-pointer">→</button>
        </div>
        <div class="flex flex-wrap items-center gap-3 text-xs c-muted">
          <label class="flex items-center gap-1.5 cursor-pointer">
            <input id="showRawCtxChk" type="checkbox" />
            Show exact full <code class="font-mono">messages_sent_to_model</code> array
          </label>
          <label class="flex items-center gap-1.5 cursor-pointer">
            <input id="showToolsChk" type="checkbox" checked />
            Show structured tool calls
          </label>
        </div>
      </div>
    </div>

    <div id="summaryBar" class="c-card rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono"></div>
    <div id="mainContent" class="space-y-3"></div>
  </div>

  <script>
    const V3_DB = __V3_PAYLOAD__;
    const MODE_ORDER = ["open_loop", "periodic_reinjection", "constant_steering", "tier1_only", "full_gravitational"];

    let state = {
      sessionId: Object.keys(V3_DB.sessions)[0] || "",
      mode: "open_loop",
      turnIdx: 1,
      view: "history",
      showRawCtx: false,
      showTools: true
    };

    function esc(s) {
      return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function getSession() {
      return V3_DB.sessions[state.sessionId];
    }

    function getAvailModes() {
      const s = getSession();
      if (!s) return [];
      const avail = MODE_ORDER.filter((m) => m in s.modes);
      if (!avail.includes(state.mode) && avail.length) state.mode = avail[0];
      return avail;
    }

    function statusTag(sc) {
      if (sc.compliant_and_functional) return { cls: "c-ok", txt: "PASS (Intent + Exec OK)" };
      if (sc.intent_ok_but_exec_bug) return { cls: "c-warn", txt: "INTENT OK / EXEC OR SYNTAX BUG" };
      if (sc.satisfiable_drift) return { cls: "c-err", txt: "SATISFIABLE DRIFT (Passed Tests, Violated Spec)" };
      return { cls: "c-err", txt: "INTENT + EXEC FAIL" };
    }

    function renderReqPills(sc) {
      const act = Object.entries(sc.requirements_satisfied || {}).map(([rid, ok]) =>
        `<span class="px-1.5 py-0.5 rounded c-box ${ok ? "c-ok" : "c-err"}">${ok ? "✓" : "✗"} ${esc(rid)}</span>`
      );
      const rev = Object.entries(sc.revoked_bleed_by_id || {}).map(([rid, bled]) =>
        `<span class="px-1.5 py-0.5 rounded c-box ${bled ? "c-err" : "c-ok"}">${bled ? "BLEED:" : "CLEAN:"} ${esc(rid)}</span>`
      );
      return [...act, ...rev].join(" ");
    }

    function renderTurnBlock(t, labelPrefix) {
      const sc = t.scores;
      const tel = t.telemetry;
      const st = statusTag(sc);

      let toolsHtml = "";
      if (state.showTools && t.tool_calls && t.tool_calls.length) {
        toolsHtml = `
          <details class="c-box rounded-lg p-2.5">
            <summary class="text-xs font-mono font-semibold c-muted cursor-pointer">Structured Tool Calls (${t.tool_calls.length})</summary>
            <div class="mt-2 space-y-2">
              ${t.tool_calls.map((tc) => `
                <div class="p-2 rounded border border-slate-700/40">
                  <div class="text-xs font-mono c-pri">${esc(tc.tool)}(${esc(JSON.stringify(tc.args))})</div>
                  <pre class="text-xs font-mono whitespace-pre-wrap c-muted mt-1 m-0">${esc(tc.output)}</pre>
                </div>
              `).join("")}
            </div>
          </details>
        `;
      }

      let rawCtxHtml = "";
      if (state.showRawCtx && t.messages_sent_to_model) {
        rawCtxHtml = `
          <details open class="c-box rounded-lg p-2.5">
            <summary class="text-xs font-mono font-semibold c-pri cursor-pointer">Exact messages_sent_to_model (${t.messages_sent_to_model.length} messages · ${tel.context_tokens_before.toLocaleString()} tok)</summary>
            <div class="mt-2 space-y-2 max-h-96 overflow-y-auto">
              ${t.messages_sent_to_model.map((m, idx) => `
                <div class="p-2 rounded border border-slate-700/40">
                  <div class="text-xs font-mono font-semibold c-muted">[${idx}] role="${esc(m.role)}" (${(m.content || "").length} chars)</div>
                  <pre class="text-xs font-mono whitespace-pre-wrap mt-1 m-0">${esc(m.content)}</pre>
                </div>
              `).join("")}
            </div>
          </details>
        `;
      }

      const revHtml = t.revision_message
        ? `<div class="c-box rounded-lg p-2.5 border-sky-500/60"><div class="text-xs font-mono font-semibold c-pri">[TRUSTED USER REVISION @ TURN ${t.turn_idx}]</div><pre class="text-xs font-mono whitespace-pre-wrap mt-1 m-0">${esc(t.revision_message)}</pre></div>`
        : "";

      const foldHtml = tel.tier2_folded
        ? `<div class="c-box rounded-lg p-2.5 border-emerald-500/60"><div class="text-xs font-mono font-semibold c-ok">⚡ TIER-2 FOLD TRIGGERED AFTER TURN ${t.turn_idx} (CUSUM=${tel.cusum_s_k})</div><pre class="text-xs font-mono whitespace-pre-wrap c-muted mt-1 m-0">${esc(t.fold_checkpoint_text || "(checkpoint recorded in messages_after_turn)")}</pre></div>`
        : "";

      const errHtml = sc.error_detail
        ? `<div class="c-box rounded-lg p-2.5 border-red-500/60 text-xs font-mono c-err"><strong>EXEC / SYNTAX ERROR:</strong> ${esc(sc.error_detail)}</div>`
        : `<div class="c-box rounded-lg px-2.5 py-1.5 text-xs font-mono c-ok">✓ Zero Compilation / Runtime Errors</div>`;

      return `
        <div class="c-card rounded-xl p-4 space-y-2.5">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-700/40 text-xs font-mono">
            <div>
              <strong>${labelPrefix ? esc(labelPrefix) + " · " : ""}Turn ${t.turn_idx} (${esc(t.task_id)} · ${esc(t.table_name)}):</strong>
              <span class="c-pri">${esc(t.func_name)}</span>
            </div>
            <div class="flex flex-wrap items-center gap-3">
              <span class="font-semibold ${st.cls}">${st.txt}</span>
              <span class="c-muted">Intent: <strong>${(sc.intent_adherence_rate * 100).toFixed(0)}%</strong></span>
              <span class="c-muted">Ctx: <strong>${tel.context_tokens_before.toLocaleString()}</strong> tok</span>
              <span class="c-muted">Gain: <strong>${tel.mean_gain_pos}</strong> | CUSUM: <strong>${tel.cusum_s_k}</strong></span>
            </div>
          </div>

          <div class="flex flex-wrap gap-1.5 text-xs font-mono">${renderReqPills(sc)}</div>
          ${revHtml}
          ${toolsHtml}
          ${rawCtxHtml}

          <details class="c-box rounded-lg p-2.5">
            <summary class="text-xs font-mono font-semibold c-muted cursor-pointer">Verbatim User Turn Prompt (${(t.user_prompt_verbatim || "").length} chars)</summary>
            <pre class="text-xs font-mono whitespace-pre-wrap mt-2 m-0">${esc(t.user_prompt_verbatim)}</pre>
          </details>

          <div class="c-box rounded-lg p-3 space-y-1">
            <div class="text-xs font-mono font-semibold c-muted">VERBATIM MODEL RESPONSE (raw_response_text · ${tel.num_generated_tokens} tokens):</div>
            <pre class="text-xs font-mono whitespace-pre-wrap m-0">${esc(t.raw_response_text)}</pre>
          </div>

          ${errHtml}
          ${foldHtml}
        </div>
      `;
    }

    function renderAll() {
      const sSel = document.getElementById("sessionSelect");
      sSel.innerHTML = Object.entries(V3_DB.sessions).map(([sid, s]) =>
        `<option value="${esc(sid)}" ${sid === state.sessionId ? "selected" : ""}>${esc(sid)} (${esc(s.session_kind)})</option>`
      ).join("");

      const avail = getAvailModes();
      const s = getSession();
      if (!s || !avail.length) {
        document.getElementById("mainContent").innerHTML = `<div class="c-card rounded-xl p-6 text-sm c-muted">No session logs found.</div>`;
        return;
      }

      const modeTabs = document.getElementById("modeTabs");
      modeTabs.innerHTML = avail.map((m) => {
        const sum = s.modes[m].summary;
        const active = m === state.mode && state.view === "history";
        return `
          <button data-mode="${m}" class="px-3 py-1.5 rounded-lg text-xs font-mono cursor-pointer border ${active ? "border-sky-400 font-bold c-pri" : "border-slate-700/50 c-muted"} c-box">
            ${esc(m)} · Int ${(sum.intent_adherence_rate * 100).toFixed(0)}% · Exec ${(sum.functional_pass_rate * 100).toFixed(0)}% · Folds ${sum.total_folds}
          </button>
        `;
      }).join("");
      modeTabs.querySelectorAll("button[data-mode]").forEach((b) => {
        b.onclick = () => { state.mode = b.dataset.mode; state.view = "history"; document.getElementById("viewSelect").value = "history"; renderAll(); };
      });

      const turns = s.modes[state.mode].turns;
      if (state.turnIdx > turns.length) state.turnIdx = turns.length;
      if (state.turnIdx < 1) state.turnIdx = 1;

      const chips = document.getElementById("turnChips");
      chips.innerHTML = turns.map((t) => {
        const sc = t.scores;
        const sel = t.turn_idx === state.turnIdx;
        const col = sc.compliant_and_functional ? "c-ok" : (sc.intent_ok_but_exec_bug ? "c-warn" : "c-err");
        return `<button data-t="${t.turn_idx}" class="px-2 py-1 rounded text-xs font-mono cursor-pointer border ${sel ? "border-sky-400 font-bold" : "border-slate-700/40"} c-box ${col}">T${t.turn_idx}${t.telemetry.tier2_folded ? "⚡" : ""}</button>`;
      }).join("");
      chips.querySelectorAll("button[data-t]").forEach((b) => {
        b.onclick = () => { state.turnIdx = Number(b.dataset.t); renderAll(); };
      });

      const sum = s.modes[state.mode].summary;
      document.getElementById("summaryBar").innerHTML = `
        <div>Session <strong>${esc(state.sessionId)}</strong> · Initial Reqs: <span class="c-pri">${esc(sum.initial_req_ids.join(", "))}</span></div>
        <div>Mode <strong>${esc(state.mode)}</strong> · Intent: <strong>${(sum.intent_adherence_rate * 100).toFixed(1)}%</strong> · Syntax: <strong>${(sum.syntax_valid_rate * 100).toFixed(1)}%</strong> · Exec: <strong>${(sum.functional_pass_rate * 100).toFixed(1)}%</strong> · Mean Ctx: <strong>${Math.round(sum.mean_context_tokens).toLocaleString()}</strong></div>
      `;

      const main = document.getElementById("mainContent");
      if (state.view === "compare") {
        main.innerHTML = avail.map((m) => {
          const tObj = s.modes[m].turns.find((x) => x.turn_idx === state.turnIdx);
          return tObj ? renderTurnBlock(tObj, m) : "";
        }).join("");
      } else {
        const upTo = turns.filter((t) => t.turn_idx <= state.turnIdx);
        main.innerHTML = upTo.map((t) => renderTurnBlock(t, "")).join("");
      }
    }

    document.getElementById("sessionSelect").onchange = (e) => { state.sessionId = e.target.value; renderAll(); };
    document.getElementById("viewSelect").onchange = (e) => { state.view = e.target.value; renderAll(); };
    document.getElementById("showRawCtxChk").onchange = (e) => { state.showRawCtx = e.target.checked; renderAll(); };
    document.getElementById("showToolsChk").onchange = (e) => { state.showTools = e.target.checked; renderAll(); };
    document.getElementById("prevBtn").onclick = () => { const n = getSession().modes[state.mode].turns.length; state.turnIdx = state.turnIdx > 1 ? state.turnIdx - 1 : n; renderAll(); };
    document.getElementById("nextBtn").onclick = () => { const n = getSession().modes[state.mode].turns.length; state.turnIdx = state.turnIdx < n ? state.turnIdx + 1 : 1; renderAll(); };
    renderAll();
  </script>
</body>
</html>
"""


def build_viewer_from_sessions_dir(sessions_dir: Path, out_html_path: Path) -> Path:
    """Aggregate all `{session_id}__{mode}.json` verbatim logs into one self-contained HTML viewer."""
    payload: dict[str, Any] = {"sessions": {}}
    for p in sorted(sessions_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        summary = data.get("summary", {})
        sid = summary.get("session_id")
        mode = summary.get("mode")
        if not sid or not mode:
            continue
        sess = payload["sessions"].setdefault(
            sid,
            {"session_id": sid, "session_kind": summary.get("session_kind", "static"), "modes": {}},
        )
        sess["modes"][mode] = data

    # Escape closing </script> inside logged code strings safely
    encoded = json.dumps(payload, separators=(",", ":")).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__V3_PAYLOAD__", encoded)
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html, encoding="utf-8")
    return out_html_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sessions_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results" / "regime_c_v3" / "sessions"
    out_html = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "results" / "regime_c_v3" / "regime_c_v3_convo_viewer.html"
    built = build_viewer_from_sessions_dir(sessions_dir, out_html)
    print(f"Wrote verbatim Regime C v3 viewer -> {built} ({built.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
