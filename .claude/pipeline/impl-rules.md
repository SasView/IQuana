# Implementation rules

The design document is the spec. If it is ambiguous or silent on something
that matters, ask. Do not guess or add behaviour it doesn't describe.

- Smallest change that satisfies the spec. Prefer editing existing files over new ones.
- No abstractions (base classes, protocols, factories, registries) with a single implementation.
- No config options, parameters, or hooks the spec doesn't ask for.
- No new dependencies.
- Before writing a helper, search the codebase for an existing one and reuse it.
- No defensive checks for states that can't occur; validate only at boundaries.
- Fewer lines is the goal, but readability wins over cleverness. No code golf.
- Comments only where the *why* isn't obvious from the code.
