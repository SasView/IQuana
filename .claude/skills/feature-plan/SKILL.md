---
name: feature-plan
description: Pipeline stage 2. Read the approved design and the code it touches, then report open questions, files to change and helpers to reuse. Writes no code; stops for the human's OK.
argument-hint: <slug>
disable-model-invocation: true
model: opus
---

Slug: $ARGUMENTS. `DIR` is `pipeline/<slug>`.

## Precondition

`DIR/design.md` must contain the line `Status: APPROVED`. If it does not, stop
and tell me; do nothing else.

## Step 1

The design document is the spec. If it is ambiguous or silent on something
that matters, ask me. Do not guess or add behaviour it doesn't describe.

Read `DIR/design.md`, `.claude/pipeline/impl-rules.md` and the code the design
touches. Before writing any code, write `DIR/impl-plan.md` with:

- `Base commit: <output of git rev-parse HEAD>` and the current branch name
- open questions / ambiguities
- files you will change or add
- existing helpers/modules you will reuse

Show me the same content in your reply, then stop and wait for my OK.

Do not edit any file outside `DIR/` in this stage.

When I answer open questions, record each answer in `DIR/impl-plan.md` under
the question. The next stage is `/feature-implement <slug>`; my running it is
the OK.
