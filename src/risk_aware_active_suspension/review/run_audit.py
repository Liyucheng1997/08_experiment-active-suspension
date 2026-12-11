"""Run the reviewer-driven checks and write docs/review/audit_report.md.

Usage::

    python -m risk_aware_active_suspension.review.run_audit [--fast] [--only C01,C08]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from risk_aware_active_suspension.review.checks import CHECKS, PAPER_TEX, REPO, CheckResult, run_check

OUT_DIR = REPO / "docs" / "review"


def _render(results: list[CheckResult], skipped: list[str]) -> str:
    counts = {s: sum(r.status == s for r in results) for s in ("FAIL", "PASS", "INFO", "ERROR")}
    lines = [
        "# Reviewer audit report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m risk_aware_active_suspension.review.run_audit`.",
        f"Manuscript: `{PAPER_TEX}`. Register: [REVIEW_ITEMS.md](REVIEW_ITEMS.md).",
        "",
        f"**FAIL {counts['FAIL']} · PASS {counts['PASS']} · INFO {counts['INFO']} · ERROR {counts['ERROR']}**"
        + (f" · skipped (--fast): {', '.join(skipped)}" if skipped else ""),
        "",
        "| Check | Status | Reviewer items | Title |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| [{r.check_id}](#{r.check_id.lower()}) | **{r.status}** | {', '.join(r.reviewer_items)} | {r.title} |")
    for r in results:
        lines += [
            "",
            f"## {r.check_id}",
            "",
            f"**{r.title}**: **{r.status}** ({', '.join(r.reviewer_items)}; {r.runtime_s} s)",
            "",
            r.finding,
            "",
            "```json",
            json.dumps(r.evidence, indent=2, ensure_ascii=False),
            "```",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="skip checks that re-run closed-loop simulations")
    parser.add_argument("--only", default="", help="comma-separated check ids")
    args = parser.parse_args()
    only = {c.strip().upper() for c in args.only.split(",") if c.strip()}
    results, skipped = [], []
    for check in CHECKS:
        if only and check.check_id not in only:
            continue
        if args.fast and check.slow:
            skipped.append(check.check_id)
            continue
        result = run_check(check)
        print(f"{result.check_id} {result.status:5s} {result.runtime_s:7.2f}s  {result.title}", flush=True)
        results.append(result)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit_report.md").write_text(_render(results, skipped), encoding="utf-8")
    (OUT_DIR / "audit_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {OUT_DIR / 'audit_report.md'}")


if __name__ == "__main__":
    main()
