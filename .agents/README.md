# Agent tooling ontology

This folder is the vendor-neutral home for agent tooling in this repo. Read this file before adding or changing skills, MCP servers, rules, subagents, hooks or agent settings. Update the inventory at the bottom when you do. Primary tool: Claude Code. Paths below were verified in November 2026. Tools change quickly, so check the linked docs if something doesn't load.

## Policy: agnostic first
1. Use a neutral standard that tools read natively: `AGENTS.md`, `.agents/skills/`.
2. If a tool can't read the neutral location, bridge it with a local symlink, made by `.agents/scripts/link-agent-tools.sh`. Tool folders (`.claude/`, `.cursor/`, `.codex/`, `.mcp.json`) are gitignored and never committed. Never keep two copies.
3. If no neutral format exists, put the tool's file at `.agents/tools/<the path the tool reads>` (Claude Code first), list it in the inventory with the reason, and run the link script.
4. Don't add files for tools nobody here uses yet.
5. `AGENTS.md` is the only instructions file. Don't create `CLAUDE.md`, `.claude/CLAUDE.md`, `CLAUDE.local.md`, `GEMINI.md`, `.cursorrules`, `.cursor/rules/` or `.github/copilot-instructions.md`. In Claude Code, a `CLAUDE.md` or `CLAUDE.local.md` in the working directory or any parent turns `AGENTS.md` off. Claude Code's `/init` and `/import` write a `CLAUDE.md`. If one appears, merge it into `AGENTS.md` and delete it.

## Primitives
| Primitive | What it is | Use it when | Neutral home |
|---|---|---|---|
| Instructions | Always-on facts and rules | Every session needs to know it | `AGENTS.md` (root; nested for a subtree) |
| Skill | On-demand procedure or knowledge; also how slash commands are made | A multi-step task, or knowledge only some tasks need | `.agents/skills/<name>/SKILL.md` |
| MCP server | Connection to an outside tool, API or data source | The agent has to act on or read from another system | none: `.agents/tools/.mcp.json`, linked |
| Scoped rule | Instructions for part of the tree or one kind of work | They apply only to some files or tasks | nested `AGENTS.md`, or `.agents/rules/<topic>.md` linked from `AGENTS.md` |
| Subagent | Delegated worker with its own context | Isolated, parallel or noisy side work | none: `.agents/tools/.claude/agents/`, linked (Cursor reads these too) |
| Hook | Script the tool runs at fixed lifecycle points | Something must always or never happen | none: logic in `.agents/scripts/`, config in `.agents/tools/.claude/settings.json`, linked (Cursor runs these too) |
| Settings and permissions | What the agent may do without asking | Allowing or denying tools | none: `.agents/tools/.claude/settings.json`, linked |

Choosing:
- Facts for every session go in `AGENTS.md`. Steps for one kind of task go in a skill.
- To reach an outside system, add an MCP server. If using it well needs explanation, pair it with a skill.
- Instructions are advice. If something must always or never happen, use a hook.
- A slash command is just a skill. Don't create command folders.
- Project knowledge that people also need (notation, data dictionary, design notes) goes in `docs/` at the repo root, linked from `AGENTS.md`. `.agents/` only holds things that exist because of agents.

## How to add each

### Rules (AGENTS.md)

Where each kind of rule goes:
| If the rule is… | Put it in |
|---|---|
| Style a tool can check (formatting, imports, lint) | The formatter or linter config. List its command in `AGENTS.md`; a hook can run it after edits. |
| Something that must always or never happen (secrets, protected paths, required checks) | A hook or a permission setting. At most a one-line reminder in `AGENTS.md`. |
| A convention no tool checks (naming, comments, patterns to use or avoid) | `AGENTS.md`, under Conventions |
| Where new things go | `AGENTS.md`, under Layout, as placement rules rather than a directory tree |
| True only for one part of the tree | A nested `AGENTS.md` in that folder |
| Long, or only for one kind of work across folders (SQL, tests, notebooks, plotting) | `.agents/rules/<topic>.md`, linked from `AGENTS.md` (see Topic rule files) |
| A multi-step procedure | A skill |
| Project knowledge people also need | `docs/`, linked from `AGENTS.md` under Docs |
| A personal preference | Your user-level file (`~/.claude/CLAUDE.md`), not the repo |

What earns a line:
- Keep a line only if removing it would make the agent get something wrong it otherwise wouldn't.
- Add a rule when the agent repeats a mistake or you type the same correction twice. Start small.
- Worth a line:
  - commands it can't guess, especially how to run one test
  - conventions that differ from language or framework defaults
  - where new things go
  - gotchas
  - boundaries
- Not worth a line:
  - anything it can read from the code or config
  - overviews and directory trees
  - framework defaults
  - platitudes like "write clean code"
  - full style guides
  - rare edge cases
- Fewer rules get followed better. Keep the root file under about 150 lines and put the most important rules first.

How to write one:
- Make it specific and checkable: "Use 2-space indentation", not "format code properly".
- Show a short example. A one-line snippet beats a paragraph of description.
- When the reason isn't obvious, give it in a clause. Agents generalize from the why: "Never write to `data/raw/`; it's the untouched source for every result."
- Say what to do, not only what to avoid. Pair each "don't" with the alternative.
- Use a normal tone. Skip CRITICAL, MUST and all caps: current models follow plain instructions and over-apply emphasis.
- One rule per bullet, grouped under headings. Don't let two rules contradict each other; the agent may follow either.
- Point to files instead of pasting their contents, and say what to look for there. Use plain backticked paths, not `@` imports, which only some tools expand.
- Put Claude Code-only notes in a short `## Claude Code` section.

Example (a research repo's Conventions):
```markdown
- Spell variable names out in full: `learning_rate`, not `lr`. Short loop indices (`i`, `j`) are exempt.
- A variable that stands for a symbol in the paper gets a trailing comment with the symbol and where it's defined: `learning_rate = 1e-3  # η, Eq. 4`.
- Reuse names from `docs/notation.md`, and add a row when you introduce a new symbol.
```

Nested files:
- Claude Code reads a subfolder's `AGENTS.md` once it opens a file there.
- Codex reads it only when started in that folder or below.
- Antigravity reads only the workspace folder and its parents, so keep anything critical in the root file.

Topic rule files (`.agents/rules/`):
- Use one when a set of rules is long, or only matters for one kind of work that doesn't map to a single folder. One topic per file, named `<topic>.md`, written like any other rule.
- Link it from `AGENTS.md` with when to read it, for example: "Before editing `*.sql`, read `.agents/rules/sql.md`." That line makes it work in every tool, because every tool loads `AGENTS.md`.
- Claude Code can also load it automatically. Give it `paths:` frontmatter, then run the link script under Maintenance, which links it into `.claude/rules/`. Claude Code reads only `paths` from a rule's frontmatter.
- Antigravity silently drops files in `.agents/rules/` that don't have its own frontmatter. If someone here uses Antigravity, add `trigger: model_decision` and a `description` line.
- Example:
  ```markdown
  ---
  paths:
    - "**/*.sql"
  ---
  # SQL rules
  - Write keywords in uppercase: `SELECT`, not `select`.
  - Every migration gets a matching rollback in `migrations/down/`.
  ```

Keep rules healthy:
- Review rule changes like code. An agent can propose a rule, but a person approves it.
- Prune whenever you add, because rule files tend to only grow. Delete rules that the code, a linter or a hook now covers. In Claude Code, `/doctor prompt-audit` finds stale and conflicting instructions.
- Rule files are read with close to system-prompt trust. Treat edits to them as security changes, and run the hidden-character check under Maintenance.

### Skills
- A skill goes in the repo when the people or agents working on this repo need it, even if it is general-purpose. A skill only you use stays at your user or account level (`~/.claude/skills/`, or synced from claude.ai).
- A skill can be in both places, so you also have it in other repos; Claude Code then lists it twice. The repo copy is the source of truth: when you change it, upload the same version to your account so the copies don't drift.
- Location: `.agents/skills/<name>/SKILL.md`. It must be a direct child of `skills/`: no category folders, because Antigravity scans only one level deep.
- `name` must match the folder: lowercase letters, numbers and hyphens, at most 64 characters.
- `description` says what the skill does and when to use it. Agents decide whether to load a skill from this line alone.
- Prefer the spec fields: `name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`.
- Add `disable-model-invocation: true` for skills with side effects (deploy, release). Claude Code and Cursor honor it.
- Use other Claude Code-only fields only when needed.
- Keep `SKILL.md` under 500 lines. Put long references in `references/`, code in `scripts/` and templates in `assets/`.
- Then run the link script under Maintenance so Claude Code sees the skill.

### MCP servers
- The canonical file is `.agents/tools/.mcp.json`. The link script puts it at `.mcp.json`, where Claude Code reads it.
- Reference secrets as `${VAR}`. Never commit values.
- Remote servers need `"type": "http"`.
- When someone uses another tool, copy each server into that tool's file under `.agents/tools/` (see the matrix below for its path). The formats differ:
  - Cursor writes variables as `${env:VAR}`.
  - Codex uses TOML in `.codex/config.toml`, and only loads it in trusted projects.
  - Antigravity uses `serverUrl` for remote servers.
- Keep the inventory in sync. It's how the next agent knows what to copy.

### Docs
- Project knowledge that people also read goes in `docs/` at the repo root, not `.agents/`. That covers notation, data descriptions, how to reproduce results, and design decisions.
- Link each doc from the Docs section of `AGENTS.md`, with what's in it and when to read it. Don't paste or restate docs in `AGENTS.md`.
- `.agents/` only gets agent-only material: a skill's own `references/` and `assets/`, and topic rule files. If a skill needs a doc people also use, point to the file in `docs/` instead of copying it.
- When a change makes a doc wrong, update the doc in the same change.
- With more than a few docs, keep a one-line-per-file index in `docs/README.md`.

### Subagents
- Claude Code: `.agents/tools/.claude/agents/<name>.md` (linked to `.claude/agents/`) with `name` and `description` in the frontmatter. The body is the subagent's prompt. Cursor reads this folder too.
- Before adding one, check whether a skill would do the job.

### Hooks
- Put the logic in a script under `.agents/scripts/`. Each tool's hook config should only call that script.
- Claude Code: `hooks` in `.agents/tools/.claude/settings.json` (linked to `.claude/settings.json`). Cursor also runs these.
- Codex: `.agents/tools/.codex/hooks.json`. Antigravity: `.agents/hooks.json`, read in place.
- Event names and payloads differ between tools, so test in each one you wire up.

### Settings and permissions
- Shared: `.agents/tools/.claude/settings.json` (linked to `.claude/settings.json`).
- Personal: `.claude/settings.local.json`, a real file that stays on your machine (`.claude/` is gitignored).
- No secrets in shared files.

### Never in the repo
- Tool folders and files (`.claude/`, `.cursor/`, `.codex/`, `.mcp.json`): they are local links. Their sources live in `.agents/`.
- Personal instructions: use `~/.claude/CLAUDE.md`, which doesn't turn off `AGENTS.md`, not `CLAUDE.local.md`.
- Agent memory: Claude Code keeps its auto memory outside the repo.

## Where each tool looks (project level)
| | Claude Code | Cursor | Codex | Antigravity |
|---|---|---|---|---|
| Instructions | `AGENTS.md` if no CLAUDE.md on the path (v2.1.277+); subfolder `AGENTS.md` when it reads a file there | `AGENTS.md` | `AGENTS.md`, root to working dir, 32 KiB cap | `AGENTS.md` in workspace and parents |
| Skills | `.claude/skills/` only | `.agents/skills/`, `.cursor/skills/`, also `.claude/skills/` | `.agents/skills/` | `.agents/skills/` |
| MCP | `.mcp.json` | `.cursor/mcp.json` | `.codex/config.toml` | `.agents/mcp_config.json` |
| Subagents | `.claude/agents/*.md` | `.cursor/agents/`, also `.claude/agents/` | `.codex/agents/*.toml` | `.agents/agents/*.md` |
| Hooks | `.claude/settings.json` | `.cursor/hooks.json`, also Claude's | `.codex/hooks.json` | `.agents/hooks.json` |
| Scoped rules | `.claude/rules/*.md` (`paths:`) | `.cursor/rules/*.mdc` | nested `AGENTS.md` | `.agents/rules/*.md` (needs `trigger:`) |
| Doesn't read | `.agents/`, `AGENTS.override.md`, `AGENTS.local.md` | | | |

These are the paths each tool reads. Here, every one outside `AGENTS.md` and `.agents/` is a local link whose source is in `.agents/`.

Docs:
- Claude Code: code.claude.com/docs/en/memory and code.claude.com/docs/en/skills
- Cursor: cursor.com/docs/skills
- Codex: developers.openai.com/codex/guides/agents-md
- Antigravity: antigravity.google/docs/customization-discovery
- Specs: agents.md and agentskills.io/specification

## Inventory
| Item | Kind | Location | Tools | Why tool-specific |
|---|---|---|---|---|
| Project instructions | Instructions | `AGENTS.md` | All | — |
| `research-coding-style` | Topic rule | `.agents/rules/research-coding-style.md` (`paths:` `**/*.py`, `**/*.yaml`, `**/*.ipynb`) | All via `AGENTS.md`; Claude Code also auto-loads it | — (the spec it points to is `docs/algorithms.md` and `docs/notation.md`) |
| `rl-research-repo-structure` | Topic rule | `.agents/rules/rl-research-repo-structure.md` (`paths:` `src/**`, `scripts/**`, `configs/**`, `notebooks/**`, `slurm/**`) | All via `AGENTS.md`; Claude Code also auto-loads it | — (generic for RL research repos; this repo's names are in `AGENTS.md` Layout) |
| `agent-agnostic-repo-setup` | Skill | `.agents/skills/agent-agnostic-repo-setup/` | All | — (also in the maintainer's claude.ai account, so Claude Code lists it twice; this repo's copy is the source of truth) |
| `rosie-scheduling` | Skill | `.agents/skills/rosie-scheduling/` | All | — (ROSIE account selection including `ml_capstone`, QoS limits, uv setup and job submission) |
| Link script | Bridge | `.agents/scripts/link-agent-tools.sh` (copy of the setup skill's `assets/`) makes `.claude/skills/<name>` and `.claude/rules/<topic>.md`, local and gitignored | Claude Code | Claude Code reads skills only from `.claude/skills/` and auto-loads path-scoped rules only from `.claude/rules/` |

## Maintenance

Make the local links. Run this after cloning, and after adding, renaming or removing a skill, a topic rule with `paths:`, or a file under `.agents/tools/`:
```sh
bash .agents/scripts/link-agent-tools.sh
```
It links skills and path-scoped rules into `.claude/`, links each file under `.agents/tools/` to the same path at the repo root, and removes links whose source is gone. It never overwrites a real file. On Windows, turn on Developer Mode first (Settings → System → For developers): creating symlinks needs it, and the script stops with a message rather than making a copy.

Checks:
```sh
ls CLAUDE.md .claude/CLAUDE.md CLAUDE.local.md 2>/dev/null && echo "FAIL: these switch off AGENTS.md in Claude Code"
[ -z "$(git ls-files .claude .cursor .codex .mcp.json)" ] || echo "FAIL: tool folders are committed; move their sources into .agents/ and untrack them"
{ git check-ignore -q .claude/x && git check-ignore -q .mcp.json; } || echo "FAIL: .gitignore doesn't cover the tool folders"
for l in .claude/skills/* .claude/rules/*; do [ -e "$l" ] || continue; [ -L "$l" ] || echo "FAIL: $l is a copy, not a link"; done
for f in .agents/skills/*/SKILL.md; do [ -f "$f" ] || continue; n=$(basename "$(dirname "$f")")
  grep -q "^name: *$n *$" "$f" || echo "FAIL: name does not match folder in $f"
  [ -e ".claude/skills/$n/SKILL.md" ] || echo "FAIL: $n not linked for Claude Code"; done
[ ! -f .agents/tools/.mcp.json ] || python3 -m json.tool .agents/tools/.mcp.json >/dev/null || echo "FAIL: .agents/tools/.mcp.json is not valid JSON"
for f in .agents/rules/*.md; do [ -f "$f" ] || continue; n=$(basename "$f")
  grep -rqs --include=AGENTS.md --exclude-dir=node_modules --exclude-dir=.git ".agents/rules/$n" . \
    || echo "FAIL: $f is not linked from any AGENTS.md"
  if grep -q '^paths:' "$f"; then [ -e ".claude/rules/$n" ] || echo "FAIL: $n has paths: but no .claude/rules link"; fi; done
for l in .claude/rules/*.md; do [ -L "$l" ] || continue
  grep -q '^paths:' "$l" || echo "FAIL: $l has no paths:, so it loads in every Claude Code session"; done
n=$(wc -l < AGENTS.md); [ "$n" -le 150 ] || echo "WARN: AGENTS.md is $n lines; aim for under 150"
python3 - <<'EOF'
import pathlib, unicodedata
files = [*pathlib.Path(".").rglob("AGENTS.md"), *pathlib.Path(".agents").rglob("*.md")]
for p in files:
    if {"node_modules", ".git", ".venv"} & set(p.parts):
        continue
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if any(unicodedata.category(c) == "Cf" for c in line):
            print(f"FAIL: hidden format character in {p}:{i}")
EOF
```
