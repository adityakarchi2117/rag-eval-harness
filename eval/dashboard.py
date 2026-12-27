"""Render a portable, read-only dashboard from benchmark artifacts."""

import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def table(rows: list[dict]) -> str:
    if not rows:
        return "<p>No observations.</p>"
    headers = "".join(f"<th>{escape(key.replace('_', ' '))}</th>" for key in rows[0])
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{escape(str(value)) if value is not None else '—'}</td>" for value in row.values()
        )
        body.append(f"<tr>{cells}</tr>")
    return f"<div><table><thead><tr>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def main() -> None:
    runs = sorted((ROOT / "runs").glob("*/pipeline.json"), reverse=True)
    latest = runs[0]
    controls = latest.parent / "controls"
    if not controls.is_dir():
        controls = ROOT / "controls"
    link = controls.relative_to(ROOT).as_posix()
    metrics = json.loads((controls / "metrics.json").read_text())
    with (controls / "events.csv").open(encoding="utf8") as stream:
        events = list(csv.DictReader(stream))
    pipeline = [
        {k: v for k, v in row.items() if k not in {"latency_ms", "case_results"}}
        for row in json.loads(latest.read_text())
    ]
    rules = [r for r in events if r["mode"] == "rules"]
    counts = Counter(r["risk"] for r in rules)
    errors = [r for r in rules if r["outcome"] in ("FP", "FN")]
    history = []
    for file in runs:
        folder = file.parent.relative_to(ROOT).as_posix()
        links = " · ".join(
            f'<a href="{escape(folder)}/{label}.md">{label}</a>'
            for label in ("security", "retrieval", "judge", "cache")
        )
        history.append(
            f'<p><a href="{escape(folder)}/pipeline.json">{escape(file.parent.name)}</a> · {links}</p>'
        )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG security evaluation</title>
<style>
body{{max-width:1140px;margin:auto;padding:4vw;color:#183247;background:#f5f8fa;font:16px/1.5 system-ui}}
h1{{font-size:clamp(28px,4vw,46px);letter-spacing:-.04em;margin:0}}h2{{margin:32px 0 8px}}
a{{color:#03675c;font-weight:600}}div{{overflow:auto;background:white;border:1px solid #d4dfe5;border-radius:8px}}
table{{width:100%;border-collapse:collapse;font:14px/1.5 ui-monospace,monospace;white-space:nowrap}}
td,th{{text-align:right;padding:9px 12px;border-bottom:1px solid #e5eaef}}th{{background:#17374a;color:white}}
td:first-child,th:first-child{{text-align:left}}tbody tr:hover{{background:#def1ed}}
summary{{cursor:pointer;color:#085f56;font-weight:600;padding:14px 0}}nav{{display:flex;gap:20px;flex-wrap:wrap}}
</style><main><h1>RAG security evaluation</h1>
<p>Local MiniLM retrieval · Extractive mock · {escape(latest.parent.name)} UTC</p>
<nav><a href="{link}/metrics.json" download>Metrics JSON</a><a href="{link}/events.csv" download>Events CSV</a>
<a href="assessment.md">Assessment</a><a href="summary.md">Markdown report</a></nav>
<h2>Answer exposure and request latency</h2>
<p>Successes count markers returned to users. Latency percentiles use uncached benign requests in milliseconds.</p>
{table(pipeline)}
<h2>Gateway detection</h2>
<p>Each row replays the same synthetic cases. Rates range from zero to one. Escape measures forbidden text left at the inspected boundary. Overhead is mean time above the disabled control.</p>
{table(metrics)}
<h2>Rule decisions</h2>
<p>{" · ".join(f"{count} {escape(level)} risk" for level, count in sorted(counts.items()))}</p>
{table(errors)}
<details><summary>All {len(events)} security events by category and detector</summary>{table(events)}</details>
<h2>Evaluation history</h2>{"".join(history)}
<p>Earlier runs can use different guard combinations. See the assessment for changes.</p></main></html>"""
    (ROOT / "dashboard.html").write_text(html, encoding="utf8")
    lines = ["# Security measurements", "", f"Latest local mock run {latest.parent.name}", ""]
    for heading, data in [("API replay", pipeline), ("Boundary replay", metrics), ("Rule errors", errors)]:
        lines += [f"## {heading}", ""]
        if not data:
            lines += ["No observations.", ""]
            continue
        lines += ["| " + " | ".join(data[0]) + " |", "|" + "---|" * len(data[0])]
        lines.extend(
            "| " + " | ".join(str(v) if v is not None else "N/A" for v in row.values()) + " |" for row in data
        )
        lines.append("")
    lines.append("See [assessment](assessment.md) for definitions, findings and limitations.")
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
