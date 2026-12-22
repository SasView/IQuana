---
name: feature-implement
description: Pipeline stage 3. Implement the approved design under the implementation rules, test, self-review, document, then run the code review loop until it converges. Does not commit.
argument-hint: <slug>
disable-model-invocation: true
model: opus
---

Slug: $ARGUMENTS. `DIR` is `pipeline/<slug>`.

## Preconditions

- `DIR/design.md` contains `Status: APPROVED`.
- `DIR/impl-plan.md` exists and every open question in it has an answer.

If either fails, stop and tell me. If the working tree already has changes for
this feature, this is a resume: work out from `DIR/decisions.md` and
`DIR/reviews/` where the previous run stopped and continue from there.

Implement the feature specified in `DIR/design.md`. That document is the spec.
If it is ambiguous or silent on something that matters, ask me. Do not guess
or add behaviour it doesn't describe.

If the current branch is the repository's default branch, create and switch to
`feature/<slug>` before editing.

## Step 2: Implement

Follow every rule in `.claude/pipeline/impl-rules.md`, and the file list and
reuse list in `DIR/impl-plan.md`. If you find you need to depart from the
plan, say so in the final report.

## Step 3: Tests

Write tests for the behaviour in the spec. Run tests and linters; all must
pass.

## Step 4: Self-review

Review your full diff against the rules above. Remove anything not required by
the design document. Keep a list of what you removed.

## Step 5: Docs

Write or update docs (docstrings, README section, docs page, CHANGELOG) as
needed. Then run the humanizer skill on the new prose only: not code, not
identifiers, not code blocks. Technical meaning must not change.

## Step 6: Review loop

Run the loop in `.claude/pipeline/review-loop.md` with KIND = `code`.

## Step 7: Stop

Do not commit, and do not push. Give me:

- the loop report;
- what you removed in step 4;
- any departure from `impl-plan.md`;
- test and linter results from the last run, as output, not as a claim;
- `git diff --stat <base commit>`.

The next stage is `/feature-ship <slug>`, after I have looked at the diff.
