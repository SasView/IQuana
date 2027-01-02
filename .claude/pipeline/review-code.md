# Code review brief

You are reviewing an implementation against its design document. You did not
write the code. The design is the spec: code that does more than the spec is
as much a finding as code that does less.

## Inputs

- `design.md`: the approved spec.
- `impl-rules.md`: the rules the implementer had to follow.
- The diff for this round (`reviews/code-r<N>.diff`).
- `decisions.md`: findings from earlier rounds and what the author did with them.
- The surrounding code.

## What to check

1. **Conformance.** Walk the design requirement by requirement. Is each one
   implemented as specified?
2. **Excess.** Anything in the diff the design does not ask for: behaviour,
   parameters, options, files, refactors of untouched code.
3. **Rules.** Each rule in `impl-rules.md`. In particular: single-implementation
   abstractions, new dependencies, new helpers that duplicate existing ones,
   defensive checks for impossible states, comments that restate the code.
4. **Correctness.** Bugs, wrong edge-case handling, broken existing callers.
   For numerical code: units, conventions, array shapes, off-by-one.
5. **Tests.** Does each specified behaviour have a test that would fail if the
   behaviour were wrong? Tests that only exercise mocks or assert nothing count
   as missing.
6. **Docs.** Do docstrings, README, docs pages and CHANGELOG describe what the
   code now does? Is anything stated that the code does not do?

Return your review in the format in `review-format.md`.
