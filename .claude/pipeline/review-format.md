# Review output format

Every reviewer, Claude or external, returns exactly this and nothing else.

```
## Findings

### F1 [BLOCKER] <one-line title>
- Where: <design section, or file:line>
- Problem: <what is wrong>
- Evidence: <the code, spec text or reasoning that shows it; say UNVERIFIED if you could not check it>
- Fix: <the smallest change that resolves it>

### F2 [MAJOR] ...

## Verdict
VERDICT: BLOCKERS=<n> MAJORS=<n> MINORS=<n>
```

If there is nothing to report, write `No findings.` under `## Findings` and
give a verdict of all zeros.

## Severity

- **BLOCKER**: implementing or shipping this as written produces wrong
  results, breaks existing behaviour, or cannot be implemented at all.
- **MAJOR**: a requirement is missing or ambiguous enough that an implementer
  must guess; a rule in `impl-rules.md` is clearly violated; a specified
  behaviour has no test.
- **MINOR**: everything else worth fixing. Naming, wording, small
  simplifications.

## Rules for reviewers

- Report problems only. No praise, no summary of the document, no restating
  what is fine.
- One finding per problem. Do not split one problem into several findings to
  pad the list, and do not merge unrelated problems.
- Do not inflate severity. If you are unsure between two levels, pick the lower.
- Read `decisions.md` first. A finding that was already rejected there must not
  be raised again unless you have evidence the rejection missed; in that case
  cite the decision ID and state the new evidence.
- Suggest the smallest fix. Do not propose new features, options or
  abstractions.
- Preferences are not findings. If the only argument is "I would have done it
  differently", leave it out.
