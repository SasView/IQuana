---
name: feature-ship
description: Pipeline stage 4. After the human has approved the final diff, commit and push the feature.
argument-hint: <slug>
disable-model-invocation: true
---

Slug: $ARGUMENTS. `DIR` is `pipeline/<slug>`.

My running this command is my approval of the diff as it stands now.

1. Run tests and linters once more. If anything fails, stop and report.
2. Show `git status --short` and the current branch. If the branch is the
   repository's default branch, stop and ask me.
3. Stage the feature's files by name. Do not use `git add -A` or `git add .`.
   Do not stage anything under `pipeline/` unless I have said to.
4. Propose a commit message in the repository's existing style (look at
   `git log --oneline -10`): a subject line, then a short body that says what
   changed and why. Commit.
5. Push the branch to its upstream, setting one if it has none.
6. Report the commit hash and the branch.

`git commit` and `git push` each ask for my confirmation through the
permission rules in `.claude/settings.json`. That prompt is expected; do not
try to avoid it by writing the command another way.
