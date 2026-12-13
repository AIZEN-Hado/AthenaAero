@AGENTS.md

## Claude Code specifics

- Start every session by reading `docs/STATUS.md`. End it by updating `docs/STATUS.md`.
- For a new milestone, plan first. Limit the plan to that milestone's acceptance criteria in `docs/PLAN.md`.
- Edit existing files rather than creating parallel ones. Before you add a module, check the repository map in `AGENTS.md`.
- Before you claim "tests pass", run the commands and quote the summary line.
- Remote jobs: start them with `gh workflow run kaggle.yml -f job=<job>`, follow them with `gh run watch`, and fetch results with `gh run download`. If `gh` isn't allowed in this session, tell the owner which workflow to run from the Actions tab.
