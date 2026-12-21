#!/usr/bin/env python3
"""External reviewer for the feature pipeline.

Sends a design or code review request to a non-Claude model and writes the
reply to pipeline/<slug>/reviews/<kind>-r<round>-<reviewer>.md.

Standard library only. Exit codes: 0 ok, 1 API or input error, 3 API key not set.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # <repo>/.claude/pipeline/llm_review.py

# Edit model IDs here when they change.
REVIEWERS = {
    "astra": {
        "api": "openai-responses",
        "url": "https://api.openai.com/v1/responses",
        "model": "gpt-6.3-astra",
        "effort": "high",
        "key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "api": "chat-completions",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "model": "deepseek/deepseek-v4.1-flash-1017",
        "key_env": "OPENROUTER_API_KEY",
    },
}

TIMEOUT_S = 1800

NO_REPO_NOTE = """You cannot browse the repository. You see only the files included below.
If a finding depends on code you cannot see, write UNVERIFIED in its Evidence line
and say which file you would need. Do not invent the contents of files you were not given."""


def file_block(path: Path, label: str) -> str:
    return f'<file path="{label}">\n{path.read_text(encoding="utf-8")}\n</file>'


def build_prompt(kind: str, slug: str, round_no: int, context: list[str]) -> str:
    d = REPO / "pipeline" / slug
    required = [(HERE / f"review-{kind}.md", f"review-{kind}.md"),
                (HERE / "review-format.md", "review-format.md"),
                (d / "design.md", "design.md")]
    optional = [(d / "request.md", "request.md"), (d / "decisions.md", "decisions.md")]
    if kind == "code":
        required += [(HERE / "impl-rules.md", "impl-rules.md"),
                     (d / "reviews" / f"code-r{round_no}.diff", f"reviews/code-r{round_no}.diff")]

    missing = [label for p, label in required if not p.is_file()]
    if missing:
        sys.exit(f"error: missing required file(s): {', '.join(missing)}")

    blocks = [file_block(p, label) for p, label in required]
    blocks += [file_block(p, label) for p, label in optional if p.is_file()]
    for c in context:
        p = (REPO / c) if not Path(c).is_absolute() else Path(c)
        if not p.is_file():
            sys.exit(f"error: context file not found: {c}")
        blocks.append(file_block(p, c))

    head = (f"You are an independent reviewer. Your instructions are in review-{kind}.md "
            f"and review-format.md below. This is review round {round_no}.\n\n{NO_REPO_NOTE}")
    return head + "\n\n" + "\n\n".join(blocks)


def post(url: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:2000]
        sys.exit(f"error: HTTP {e.code} from {url}\n{detail}")
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f"error: request to {url} failed: {e}")


def call(cfg: dict, key: str, prompt: str) -> str:
    if cfg["api"] == "openai-responses":
        data = post(cfg["url"], key, {
            "model": cfg["model"],
            "input": prompt,
            "reasoning": {"effort": cfg["effort"]},
        })
        text = "\n".join(
            part["text"]
            for item in data.get("output", []) if item.get("type") == "message"
            for part in item.get("content", []) if part.get("type") == "output_text"
        )
    else:
        data = post(cfg["url"], key, {
            "model": cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
        })
        choices = data.get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content") or ""
    if not text.strip():
        sys.exit(f"error: empty reply from {cfg['model']}:\n{json.dumps(data)[:2000]}")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reviewer", required=True, choices=sorted(REVIEWERS))
    ap.add_argument("--kind", required=True, choices=["design", "code"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--round", required=True, type=int, dest="round_no")
    ap.add_argument("--context", nargs="*", default=[],
                    help="source files to include, relative to the repo root")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the prompt and exit without calling the API")
    a = ap.parse_args()

    cfg = REVIEWERS[a.reviewer]
    prompt = build_prompt(a.kind, a.slug, a.round_no, a.context)
    if a.dry_run:
        print(prompt)
        print(f"\n[dry run] {len(prompt)} chars -> {cfg['model']}", file=sys.stderr)
        return

    key = os.environ.get(cfg["key_env"])
    if not key:
        print(f"error: {cfg['key_env']} is not set; skipping {a.reviewer}", file=sys.stderr)
        sys.exit(3)

    text = call(cfg, key, prompt)
    out = REPO / "pipeline" / a.slug / "reviews" / f"{a.kind}-r{a.round_no}-{a.reviewer}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"<!-- reviewer: {a.reviewer} | model: {cfg['model']} | "
                   f"kind: {a.kind} | round: {a.round_no} -->\n\n{text.strip()}\n",
                   encoding="utf-8")
    print(out.relative_to(REPO).as_posix())


if __name__ == "__main__":
    main()
