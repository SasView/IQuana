# Design review brief

You are reviewing a design document for a feature, change or bug fix. You did
not write it. Find what would make the implementation wrong, incomplete or
larger than it needs to be.

## Inputs

- `request.md`: what was asked for.
- `design.md`: the document under review.
- `decisions.md`: findings from earlier rounds and what the author did with them.
- The code the design touches.

## What to check

1. **Scope.** Does the design deliver everything in `request.md`, and nothing
   that isn't asked for?
2. **Accuracy.** Check every claim about the current code against the code:
   file paths, names, signatures, call sites, current behaviour.
3. **Ambiguity.** Any place where an implementer would have to guess. The
   design is the spec for the next stage; what it doesn't say will not be built.
4. **Missing cases.** Error paths, edge inputs, existing callers, backwards
   compatibility, data already on disk.
5. **Over-design.** Abstractions with one implementation, options or hooks
   nobody asked for, new dependencies, new files where an edit would do.
6. **Reuse.** Existing helpers or modules the design should use and doesn't.
7. **Test plan.** Does each specified behaviour have a test, and would the test
   fail if the behaviour were wrong?
8. **Numerical and scientific correctness**, where the design involves any:
   units, sign and normalisation conventions, formulas against the references
   it cites.

Return your review in the format in `review-format.md`.
