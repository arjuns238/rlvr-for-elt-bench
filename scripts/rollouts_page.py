"""Write one HTML page for reading the rollouts of a training run.

    uv run python scripts/rollouts_page.py runs/train/<run folder>

Reads what the training loop saved (iteration_*/train_rollout_summaries.jsonl:
every turn's words, commands and command output) and what the environment
saved per rollout (rollouts/<task>-<id>/grade.txt: which tables and data
models were right and why). Writes <run folder>/rollouts.html, a single file
with no outside dependencies; open it in a browser.

The page has one row per training step and one card per rollout. A card shows
the reward, the grade and a strip with one square per turn, coloured by what
the turn did. Clicking a card shows that rollout turn by turn.

Passwords, tokens and the warehouse account's name are masked on the page,
wherever they appear: the values are first collected from the records, then
replaced. The page still holds everything else the rollouts printed, so it
lands under runs/, which git ignores, and is meant to be read on this machine. Needs no account and no network.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

MAX_OUTPUT_CHARS = 8000         # of one command's output shown on the page; the rest is counted, not shown

# What a turn did, decided from its commands: the first pattern that matches. Terraform and dbt
# count only when they are run (`which terraform` or reading a page about dbt is looking around).
KINDS = [
    ("terraform", r"\bterraform\s+(-\S+\s+)*(init|plan|apply|destroy|import|state|validate|refresh|output)\b"),
    ("dbt", r"\bdbt\s+(-\S+\s+)*(run|build|test|seed|deps|debug|compile|show|init|ls|list|parse|clean)\b"),
    ("airbyte", r"check_job_status|/api/(public/)?v1|/jobs\b"),
    ("warehouse query", r"snowflake\.connector|snowsql"),
    ("reads docs", r"documentation/"),
    ("writes a file", r"cat\s*>+\s*\S|<<-?\s*['\"]?\w+|\btee\b|sed -i"),
    ("looks around", r"\b(ls|cat|find|head|tail|grep|pwd|wc)\b"),
]
SECRET = re.compile(r"""(?ix) ( (?:password|passwd|secret\w*|token|private_key|access_key\w*) ["']? \s* [:=] \s* ["']? ) ( [^\s"',}\\]+ )""")
ACCOUNT_HOST = re.compile(r"[\w.-]+\.snowflakecomputing\.com")
ACCOUNT_FIELD = re.compile(r"""(?ix) ( \baccount ["']? \s* [:=] \s* ["']? ) ( [^\s"',}\\]+ )""")


# A value found after a secret-like key, in plain or quoted or escaped form. Used to learn the
# values, which are then masked wherever they appear (`curl -u user:<value>`, `--password <value>`).
SECRET_VALUE = re.compile(r"""(?ix) (?:password|passwd|secret\w*|token|private_key|access_key\w*) (?:\\*["'])? \s* [:=] \s*
                              (?:\\*["'])? ( [A-Za-z0-9_@\#$%^&*+/=.\-]{12,} )""")
ACCOUNT_VALUE = re.compile(r"""(?ix) \baccount (?:\\*["'])? \s* [:=] \s* (?:\\*["'])? ( [A-Za-z0-9_.\-]{6,} )""")
LEARNED: list[str] = []         # filled by `learn_secrets` before anything is masked


def learn_secrets(raw: str) -> None:
    """Find the run's passwords, tokens and warehouse account name in its saved records.

    A password counts when it looks generated (letters and digits mixed); that leaves out code such
    as `password = local.config.password` and the benchmark's own public defaults for its sources.
    """
    found = {v for v in SECRET_VALUE.findall(raw) if re.search(r"[A-Za-z]", v) and re.search(r"\d", v)
             and not re.match(r"(local|var|data|each|self|config|os|json|yaml)\b", v)}
    found |= {v for v in ACCOUNT_VALUE.findall(raw) if not re.match(r"(local|var|data|each|self|config|os|json|yaml)\b", v)
              and re.search(r"[-\d]", v)}
    found |= {host.removesuffix(".snowflakecomputing.com") for host in ACCOUNT_HOST.findall(raw)}
    LEARNED[:] = sorted(found, key=len, reverse=True)


def masked(text: str) -> str:
    for value in LEARNED:
        text = text.replace(value, "<masked>")
    text = SECRET.sub(lambda m: m.group(1) + "<masked>", text)
    text = ACCOUNT_FIELD.sub(lambda m: m.group(1) + "<masked>", text)
    return ACCOUNT_HOST.sub("<account>.snowflakecomputing.com", text)


def command_of(call: str) -> str:
    """The shell command inside a saved tool call, which looks like bash({"command": "..."})."""
    found = re.match(r"\w+\((.*)\)\s*$", call, re.S)
    try:
        return json.loads(found.group(1))["command"] if found else call
    except (ValueError, KeyError, TypeError):
        return call


def result_of(result: str) -> dict:
    try:
        parsed = json.loads(result)
        if isinstance(parsed, dict):
            return {"exit": parsed.get("exit_code"), "out": str(parsed.get("stdout") or ""), "err": str(parsed.get("stderr") or "")}
    except ValueError:
        pass
    return {"exit": None, "out": result, "err": ""}


def shortened(text: str) -> tuple[str, int]:
    """The text as shown, and how many characters were left out of the middle."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text, 0
    half = MAX_OUTPUT_CHARS // 2
    return text[:half] + "\n\n[...]\n\n" + text[-half:], len(text) - MAX_OUTPUT_CHARS


def kind_of(commands: list[str]) -> str:
    if not commands:
        return "says only"
    joined = "\n".join(commands)
    return next((name for name, pattern in KINDS if re.search(pattern, joined)), "other")


def read_run(run: Path) -> dict:
    rollouts = []
    saved_files = sorted(run.glob("iteration_*/train_rollout_summaries.jsonl"))
    learn_secrets("\n".join(path.read_text() for path in saved_files)
                  + "\n".join(path.read_text() for path in run.glob("rollouts/*/grade.txt")))
    for path in saved_files:
        for line in path.read_text().splitlines():
            saved = json.loads(line)
            turns, everything = [], []
            for step in saved["steps"]:
                logs = step.get("logs", {})
                calls = [logs[k] for k in sorted(logs, key=lambda k: (len(k), k)) if k.startswith("tool_call_")]
                results = [logs[k] for k in sorted(logs, key=lambda k: (len(k), k)) if k.startswith("tool_result_")]
                everything += calls + results
                commands = [command_of(call) for call in calls]
                runs = []
                for number, command in enumerate(commands):
                    result = result_of(results[number]) if number < len(results) else {"exit": None, "out": "", "err": ""}
                    out, out_cut = shortened(masked(result["out"]))
                    err, err_cut = shortened(masked(result["err"]))
                    runs.append({"cmd": masked(command), "exit": result["exit"], "out": out, "err": err,
                                 "cut": out_cut + err_cut, "size": len(result["out"]) + len(result["err"])})
                turns.append({
                    "says": masked(logs.get("assistant_content") or ""),
                    "runs": runs,
                    "kind": kind_of(commands),
                    "failed": any(r["exit"] not in (0, None) for r in runs),
                    "tokens": step.get("ac_len"),
                    "note": ", ".join(sorted(k for k, v in (step.get("metrics") or {}).items() if v)),
                })
            # Which rollout folder is this? The rollout's database name carries its id and shows up in its own config.
            ids = re.findall(r"ELT_ROLLOUT_([0-9A-Fa-f]{8})", " ".join(everything))
            rollout_id = max(set(ids), key=ids.count).lower() if ids else ""
            task = next((tag for tag in saved.get("tags", []) if tag != "elt_bench"), "")
            folder = run / "rollouts" / f"{task}-{rollout_id}"
            grade = (folder / "grade.txt").read_text() if rollout_id and (folder / "grade.txt").is_file() else ""
            numbers = json.loads((folder / "metrics.json").read_text()) if rollout_id and (folder / "metrics.json").is_file() else {}
            rollouts.append({
                "step": saved["iteration"], "group": saved.get("group_idx", 0), "n": saved.get("traj_idx", 0),
                "task": task, "id": rollout_id, "reward": saved["total_reward"], "grade": masked(grade),
                "models": [numbers.get("models_right"), numbers.get("models_total")],
                "tables": [numbers.get("tables_loaded"), numbers.get("tables_total")],
                "columns": [numbers.get("columns_matched"), numbers.get("columns_total")],
                "tokens": sum(t["tokens"] or 0 for t in turns), "turns": turns,
            })
    if not rollouts:
        raise SystemExit(f"no iteration_*/train_rollout_summaries.jsonl under {run}")
    return {"run": run.name, "kinds": [name for name, _ in KINDS] + ["other", "says only"], "rollouts": rollouts}


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rollouts of __RUN__</title>
<style>
  :root {
    --bg: #fbfbfa; --panel: #ffffff; --ink: #1c1d1f; --soft: #5d6168; --line: #dcdee2; --pick: #1c1d1f;
    --bad: #b3261e; --badbg: #fdecea; --code: #f3f4f6;
    --k0: #3b6fb6; --k1: #c2571a; --k2: #2e8b6e; --k3: #7a52a8; --k4: #9a8415; --k5: #c0497f; --k6: #6b7480; --k7: #9c6b4a; --k8: #b9bcc2;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #16171a; --panel: #1f2125; --ink: #e9eaec; --soft: #a2a7b0; --line: #34373d; --pick: #e9eaec;
            --bad: #ff8a80; --badbg: #3a1f1d; --code: #26282d;
            --k0: #7aa7e6; --k1: #f09a5c; --k2: #5fc6a4; --k3: #b494e0; --k4: #d6c04e; --k5: #ee86b3; --k6: #a0a8b3; --k7: #cfa283; --k8: #5a5e66; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1180px; margin: 0 auto; padding: 28px 24px 80px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 16px; margin: 34px 0 10px; }
  p.lead { color: var(--soft); margin: 0 0 6px; max-width: 78ch; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 14px 0 4px; font-size: 13px; color: var(--soft); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .sq { width: 11px; height: 11px; border-radius: 2px; display: inline-block; flex: none; }
  .sq.failed { box-shadow: 0 3px 0 var(--bad); }
  .step { display: grid; grid-template-columns: 92px 1fr; gap: 12px; padding: 10px 0; border-top: 1px solid var(--line); }
  .step .label { font-size: 13px; color: var(--soft); padding-top: 4px; }
  .step .label b { display: block; color: var(--ink); font-size: 15px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(238px, 1fr)); gap: 10px; align-items: start; }
  button.card { all: unset; box-sizing: border-box; cursor: pointer; background: var(--panel); border: 1px solid var(--line);
                border-radius: 8px; padding: 10px 12px; display: block; }
  button.card:hover { border-color: var(--soft); }
  button.card:focus-visible { outline: 2px solid var(--k0); outline-offset: 2px; }
  button.card.picked { border-color: var(--pick); box-shadow: 0 0 0 1px var(--pick); }
  .card .top { display: flex; align-items: baseline; gap: 10px; }
  .card .reward { font-size: 20px; font-weight: 650; font-variant-numeric: tabular-nums; }
  .card .bar { height: 4px; background: var(--line); border-radius: 2px; margin: 6px 0 8px; overflow: hidden; }
  .card .bar i { display: block; height: 100%; background: var(--k0); }
  .card .facts { font-size: 12.5px; color: var(--soft); }
  .strip { display: flex; flex-wrap: wrap; gap: 2px; margin-top: 8px; row-gap: 5px; }
  .strip .sq { width: 8px; height: 12px; border-radius: 1px; }
  #detail { margin-top: 10px; }
  .head { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; }
  .head .title { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: baseline; }
  .head .title b { font-size: 17px; }
  .nav { margin-left: auto; display: flex; gap: 6px; }
  .nav button, .tools button { font: inherit; font-size: 13px; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line);
                               background: var(--panel); color: var(--ink); cursor: pointer; }
  .nav button:disabled { opacity: .4; cursor: default; }
  pre { margin: 0; font: 12.5px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
  pre.grade { margin-top: 10px; color: var(--soft); }
  .tools { display: flex; gap: 8px; align-items: center; margin: 14px 0 6px; font-size: 13px; color: var(--soft); flex-wrap: wrap; }
  .turn { display: grid; grid-template-columns: 92px 1fr; gap: 12px; padding: 12px 0; border-top: 1px solid var(--line); }
  .turn .side { font-size: 12.5px; color: var(--soft); }
  .turn .side b { color: var(--ink); font-size: 14px; display: block; }
  .tag { display: inline-flex; align-items: center; gap: 5px; margin-top: 3px; }
  .says { margin: 0 0 8px; white-space: pre-wrap; max-width: 86ch; }
  .cmd { background: var(--code); border-radius: 6px; padding: 9px 11px; }
  details.out { margin: 4px 0 10px; }
  details.out summary { cursor: pointer; font-size: 12.5px; color: var(--soft); padding: 3px 0; }
  details.out pre { border-left: 2px solid var(--line); padding: 2px 0 2px 11px; color: var(--soft); max-height: 460px; overflow: auto; }
  .exit-bad { color: var(--bad); font-weight: 600; }
  .turn.failed .cmd { background: var(--badbg); }
  .note { font-size: 12.5px; color: var(--bad); }
  .empty { color: var(--soft); padding: 16px 0; }
</style>
</head>
<body>
<main>
  <h1>Rollouts of <span id="run"></span></h1>
  <p class="lead" id="summary"></p>
  <p class="lead">Every rollout in a step got the same task and the same prompt; they differ only by the model's sampling.
     Click a card to read that rollout turn by turn. Left and right arrow keys move between rollouts.</p>
  <div class="legend" id="legend"></div>

  <h2>Steps</h2>
  <div id="steps"></div>

  <h2 id="detail-title">One rollout</h2>
  <div id="detail"><div class="empty">Click a card above.</div></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const R = data.rollouts;
const colour = kind => "var(--k" + Math.max(0, data.kinds.indexOf(kind)) + ")";
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const num = (x, d = 2) => (x == null ? "?" : Number(x).toFixed(d));
const whole = x => (x == null ? "?" : String(Math.round(x)));
let picked = -1, openAll = false;

document.getElementById("run").textContent = data.run;
const steps = [...new Set(R.map(r => r.step))];
const tasks = [...new Set(R.map(r => r.task))].join(", ");
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
document.getElementById("summary").textContent =
  steps.length + " training steps, " + R.length + " rollouts, task: " + tasks + ". Average reward " + num(mean(R.map(r => r.reward))) + ".";

const legend = document.getElementById("legend");
data.kinds.forEach(kind => { const s = el("span"); const q = el("i", "sq"); q.style.background = colour(kind); s.append(q, kind); legend.append(s); });
{ const s = el("span"); const q = el("i", "sq failed"); q.style.background = "var(--k8)"; s.append(q, "a command in the turn failed"); legend.append(s); }

function strip(rollout) {
  const box = el("div", "strip");
  rollout.turns.forEach((turn, i) => {
    const q = el("i", "sq" + (turn.failed ? " failed" : ""));
    q.style.background = colour(turn.kind);
    q.title = "turn " + (i + 1) + ": " + turn.kind + (turn.failed ? ", failed" : "");
    box.append(q);
  });
  return box;
}

const stepsBox = document.getElementById("steps");
steps.forEach(step => {
  const mine = R.map((r, i) => [r, i]).filter(([r]) => r.step === step);
  const row = el("div", "step");
  const label = el("div", "label");
  label.append(el("b", null, "Step " + step), "average " + num(mean(mine.map(([r]) => r.reward))));
  const cards = el("div", "cards");
  mine.forEach(([r, i]) => {
    const card = el("button", "card"); card.id = "card-" + i; card.type = "button";
    const top = el("div", "top");
    top.append(el("span", "reward", num(r.reward)), el("span", "facts", r.id || "rollout " + (r.n + 1)));
    const bar = el("div", "bar"); const fill = el("i"); fill.style.width = Math.max(0, Math.min(1, r.reward)) * 100 + "%"; bar.append(fill);
    const graded = r.models[1] != null;
    const facts = el("div", "facts", graded
      ? "tables " + whole(r.tables[0]) + "/" + whole(r.tables[1]) + " · models " + whole(r.models[0]) + "/" + whole(r.models[1]) + " · columns " + whole(r.columns[0]) + "/" + whole(r.columns[1])
      : "not graded by the environment");
    const more = el("div", "facts", r.turns.length + " turns · " + r.tokens.toLocaleString() + " output tokens");
    card.append(top, bar, facts, more, strip(r));
    card.addEventListener("click", () => show(i, true));
    cards.append(card);
  });
  row.append(label, cards); stepsBox.append(row);
});

function show(i, scroll) {
  if (i < 0 || i >= R.length) return;
  document.querySelectorAll("button.card.picked").forEach(c => c.classList.remove("picked"));
  document.getElementById("card-" + i).classList.add("picked");
  picked = i;
  const r = R[i], box = document.getElementById("detail");
  if (r.id) history.replaceState(null, "", "#" + r.id);           // so a rollout's view can be reopened or bookmarked
  box.textContent = "";
  const head = el("div", "head"), title = el("div", "title");
  title.append(el("b", null, "Step " + r.step + ", rollout " + (r.id || r.n + 1)), el("span", null, "reward " + num(r.reward, 3)),
               el("span", "facts", r.turns.length + " turns, " + r.tokens.toLocaleString() + " output tokens"));
  const nav = el("div", "nav");
  const prev = el("button", null, "← previous"), next = el("button", null, "next →");
  prev.disabled = i === 0; next.disabled = i === R.length - 1;
  prev.onclick = () => show(i - 1, false); next.onclick = () => show(i + 1, false);
  nav.append(prev, next); title.append(nav); head.append(title);
  head.append(el("pre", "grade", r.grade || "The environment saved no grade for this rollout (it ended before grading, or was dropped)."));
  head.append(strip(r));
  box.append(head);

  const tools = el("div", "tools");
  const toggle = el("button", null, openAll ? "Close all outputs" : "Open all outputs");
  toggle.onclick = () => { openAll = !openAll; show(i, false); };
  tools.append(toggle, "Outputs of failed commands start open. Long outputs are cut in the middle.");
  box.append(tools);

  r.turns.forEach((turn, t) => {
    const row = el("div", "turn" + (turn.failed ? " failed" : ""));
    const side = el("div", "side");
    side.append(el("b", null, "Turn " + (t + 1)));
    const tag = el("div", "tag"); const q = el("i", "sq"); q.style.background = colour(turn.kind); tag.append(q, turn.kind); side.append(tag);
    if (turn.tokens != null) side.append(el("div", null, turn.tokens.toLocaleString() + " tokens"));
    const body = el("div");
    if (turn.says) body.append(el("p", "says", turn.says));
    if (turn.note) body.append(el("div", "note", "ended here: " + turn.note));
    turn.runs.forEach(run => {
      body.append(el("pre", "cmd", run.cmd));
      const out = el("details", "out"); const bad = run.exit !== 0 && run.exit != null;
      out.open = openAll || bad;
      const sum = el("summary");
      const code = el("span", bad ? "exit-bad" : null, "exit " + (run.exit == null ? "?" : run.exit));
      sum.append(code, " · " + run.size.toLocaleString() + " characters of output" + (run.cut ? " (" + run.cut.toLocaleString() + " not shown)" : ""));
      out.append(sum, el("pre", null, [run.out, run.err].filter(Boolean).join("\n--- stderr ---\n") || "(no output)"));
      body.append(out);
    });
    if (!turn.says && !turn.runs.length && !turn.note) body.append(el("div", "empty", "(nothing was saved for this turn)"));
    row.append(side, body); box.append(row);
  });
  if (scroll) document.getElementById("detail-title").scrollIntoView({ behavior: "smooth", block: "start" });
}

{ const wanted = R.findIndex(r => r.id && "#" + r.id === location.hash); if (wanted >= 0) show(wanted, true); }

document.addEventListener("keydown", e => {
  if (picked < 0 || e.target.closest("input, textarea")) return;
  if (e.key === "ArrowRight") show(picked + 1, false);
  if (e.key === "ArrowLeft") show(picked - 1, false);
});
</script>
</body>
</html>
"""


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    data = read_run(run)
    # "</" must not appear inside the script element that carries the data.
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__RUN__", html.escape(data["run"])).replace("__DATA__", blob)
    target = run / "rollouts.html"
    target.write_text(page)
    print(f"{target}: {len(data['rollouts'])} rollouts, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
