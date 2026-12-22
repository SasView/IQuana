# Review loop

Used by `/feature-design` (KIND = `design`) and `/feature-implement`
(KIND = `code`). You are the author. Reviewers find problems; you decide which
are valid. `DIR` is `pipeline/<slug>`.

Repeat for round N = 1, 2, 3, 4:

## 1. Prepare

- KIND = `code` only: write the diff for this round to
  `DIR/reviews/code-r<N>.diff`:
  `git add -N <new files you created>` (intent-to-add, stages no content),
  then `git diff <base commit from impl-plan.md> -- . ':(exclude)pipeline'`.

## 2. Review, in parallel

Start all three at once. Every reviewer is new each round; never resume or
reuse a reviewer from an earlier round, and never show a reviewer another
reviewer's output.

- **Claude**: the `design-reviewer` subagent (KIND = `design`) or the
  `code-reviewer` subagent (KIND = `code`). Give it the slug and the round
  number, nothing else. Save its reply verbatim to
  `DIR/reviews/<KIND>-r<N>-claude.md`.
- **Astra**: `python .claude/pipeline/llm_review.py --reviewer astra --kind <KIND> --slug <slug> --round <N> --context <files>`
- **DeepSeek**: the same command with `--reviewer deepseek`.

External reviewers cannot read the repository. `--context` is the list of
source files they need to judge the work: for `design`, the files the design
names; for `code`, the changed files in full plus anything they call that
matters. Keep it to what is needed.

If the script exits with code 3 (no API key) or 1 (API error), continue with
the reviewers that did respond and name the missing one in your final report.
Do not retry more than once.

## 3. Adjudicate

For each finding in each review:

1. Check it yourself against the code and the spec. Do not accept a finding
   because a reviewer sounded sure, and do not reject one because fixing it is
   inconvenient. A finding marked UNVERIFIED needs you to do the verifying.
2. Decide ACCEPT or REJECT. Merge duplicates across reviewers into one entry.
3. Append it to `DIR/decisions.md`:

   `| D<N>.<k> | <reviewer(s)> | <severity> | <finding, one line> | ACCEPT or REJECT | <reason, one line> |`

   Create the file with this header if it does not exist:

   ```
   # Decisions: <slug>

   | ID | Reviewer | Severity | Finding | Decision | Reason |
   |----|----------|----------|---------|----------|--------|
   ```

   Design and code rounds share the file; prefix code-round IDs with `C`
   (`CD1.1`).

You may change a reviewer's severity if you can say why; record the changed
severity and the reason.

## 4. Apply

Apply every accepted finding.

- KIND = `design`: edit `design.md`.
- KIND = `code`: edit the code under `impl-rules.md`, then re-run tests and
  linters; all must pass. If you changed prose in docs, re-run the humanizer
  skill on the changed prose only. If an accepted finding shows the design
  itself is wrong, stop the loop and tell me; do not change `design.md` after
  sign-off.

## 5. Converged?

- **Yes** if this round had no accepted BLOCKER or MAJOR finding. Accepted
  MINOR findings are applied and do not trigger another round. Exit the loop.
- **No** otherwise. Go to round N+1.

After round 4 without convergence, stop. Do not start a fifth round. Report
which BLOCKER and MAJOR findings keep appearing and ask me how to proceed.

## Report when the loop ends

- Rounds run, and which reviewers answered in each.
- Counts: accepted and rejected, by severity.
- Every rejected BLOCKER or MAJOR with its decision ID and reason, so I can
  overrule you.
- Anything you are not sure about.
