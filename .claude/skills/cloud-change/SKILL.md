---
name: cloud-change
description: "Carry one change of vigie-meteo from the branch to the merged pull request in a cloud session of Claude Code (CLAUDE_CODE_REMOTE is true), where the owner's own skills, notes and machines are absent. To use there before the first edit. Not on the owner's computer, which has its own recipe."
---

# One change, from a cloud session

[`AGENTS.md`](../../../AGENTS.md) holds the rules. This page is only what differs on a cloud machine: 4 processors, 16 GB, no
notes of the owner, no key of the Météo-France portal (so nothing of `tools/`), and `gh pr` and `gh issue` refused (they ask
GraphQL): use the GitHub tools of the session, or `gh api`.

1. **Look first.** `gh api 'repos/Axellum/vigie-meteo/pulls?state=open&per_page=50' --jq '.[] | "\(.number) \(.head.ref) \(.title)"'`.
   If an open pull request already does it, or edits the same files, say so and stop.
2. **Branch** from `origin/main` (keep the branch the session gave you, if any). One topic. A second topic is a second pull request.
3. **Change and test**: `.venv/bin/python -m ruff check .`, then `.venv/bin/python -m pytest -q -n 4` (a minute or two).
4. **Commit**, files staged one by one, until `git status --short` is empty: a file that is not committed is not in the diff.
   Then **read your own diff** (`git fetch origin`, `git diff origin/main...HEAD`) for what must not be public: a key, the place
   where somebody lives, an address or a path of a private machine.
5. **Pull request** against `main`: what changes, why, how many requests to the portal it adds, what was run and its result, what was
   not checked. If `vigie-api` must follow, say which field.
6. **Review**, required here (rule 12). Give the whole diff and the claim of the pull request, not your opinion of it, to a subagent
   that did not write the change. It looks for a wrong result, a test that would pass without the change, a broken contract, a
   private detail. Fix, then write the verdict in a comment.
7. **Merge** once the required checks are green on the head commit (`Python 3.12`, `Python 3.13`, `Gitleaks, full history`:
   `gh api repos/Axellum/vigie-meteo/commits/<sha>/check-runs --jq '.check_runs[] | "\(.name): \(.conclusion)"'`) and the review leaves
   nothing to fix: `gh api -X PUT repos/Axellum/vigie-meteo/pulls/<n>/merge -f merge_method=squash -f sha=<sha>`.
   Leave it open when the owner asked to look first.
8. **Last message**, in French: the pull request, what was run, what was not checked, and that nothing is deployed.
