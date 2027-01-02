---
name: feature-design
description: Pipeline stage 1. Draft a design doc for a feature, change or bug fix, run the review loop until it converges, then stop for human sign-off.
argument-hint: <slug> <request text, or path to an issue or requirements file>
disable-model-invocation: true
model: fable
---

Arguments: $ARGUMENTS

The first word is the slug (lowercase, hyphens). Everything after it is the
request, or a path to a file that contains it. `DIR` is `pipeline/<slug>`.

This stage produces a design document. Do not write implementation code.

## Steps

1. If `DIR/design.md` already exists, this is a resume: skip to step 4.
   Otherwise create `DIR/` and `DIR/reviews/`, and write the request to
   `DIR/request.md` exactly as given (copy the file contents if it is a path).
2. Read the code the request touches. Find the existing helpers and modules a
   solution would reuse.
3. Write `DIR/design.md` from [design-template.md](design-template.md), with
   `Status: DRAFT`. The implementer will build exactly what this document says
   and nothing else, so say everything that matters and nothing that doesn't.
   If something that matters cannot be settled from the request or the code,
   ask me now, before any review round, and wait.
4. Run the loop in `.claude/pipeline/review-loop.md` with KIND = `design`.
5. Stop. Give me the loop report, then:
   - the path to `design.md`;
   - anything in "Open questions" that still needs my answer;
   - a reminder that I sign off by changing `Status: DRAFT` to
     `Status: APPROVED` in `design.md`, and that the next stage is
     `/feature-plan <slug>`.

Do not set the status to APPROVED yourself.
