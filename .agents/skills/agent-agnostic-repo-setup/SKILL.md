---
name: agent-agnostic-repo-setup
description: Make a repo agent-agnostic with one AGENTS.md, a neutral .agents/ folder and an ontology of agent tooling, Claude Code first. Use when setting up or auditing a repo for coding agents, or adding skills, MCP servers, rules, hooks or subagents to one.
---

# Agent-agnostic repo setup

One pattern for every repo:

- **`AGENTS.md`** is the only instructions file.
- **`.agents/`** is the vendor-neutral home for agent tooling, and the only place it is committed.
- **Tool folders** (`.claude/`, `.cursor/`, `.codex/`, `.mcp.json`) are local links into `.agents/`, made on each machine by `.agents/scripts/link-agent-tools.sh` and gitignored.
- **`.agents/README.md`** is the repo's ontology: what each kind of agent tooling is for, where each tool looks for it, the policy for adding more, and an inventory of what this repo has. Agents read it on demand, so it costs nothing in sessions that don't touch tooling.

Claude Code is the primary tool. Other tools get their own files only when someone actually uses them and no neutral option exists.

## Modes

- **Set up / convert** a repo: run the full procedure below.
- **Add tooling** to a repo that already has `.agents/README.md`: read it, follow its policy, update its inventory, run its checks.
- **Audit**: run the checks in step 8 and report drift (stray instruction files, unlinked skills, MCP mirrors out of sync, inventory gaps).

## The policy (agnostic first)

For every piece of agent tooling, take the first option that works:

1. **Neutral standard, read natively.** `AGENTS.md` for instructions. Agent Skills in `.agents/skills/` for procedures and slash commands.
2. **Neutral source plus a local bridge.** When a tool can't read the neutral location, link to it from where the tool looks. The links are made on each machine by `.agents/scripts/link-agent-tools.sh` and gitignored: never commit them, and never keep two copies. (Claude Code doesn't read `.agents/`, so each skill, and each topic rule that should load automatically, gets a link under `.claude/`.)
3. **Tool-specific file, stored in `.agents/tools/`, Claude Code first.** When no neutral format exists (MCP config, hooks, subagents, shared settings and permissions), write the file for the tool in use at `.agents/tools/<the path the tool reads>`, for example `.agents/tools/.mcp.json` or `.agents/tools/.claude/settings.json`. The link script puts it in place. Default to Claude Code's format, which Cursor also reads for skills, subagents and hooks. Record it in the inventory with the reason.
4. **Nothing speculative.** Don't create files for tools nobody uses yet. When someone starts using one, add its files from the ontology's matrix.
5. **One instructions file.** Never create `CLAUDE.md`, `.claude/CLAUDE.md`, `CLAUDE.local.md`, `GEMINI.md`, `.cursorrules`, `.cursor/rules/` or `.github/copilot-instructions.md`. In Claude Code, any `CLAUDE.md`, `.claude/CLAUDE.md` or `CLAUDE.local.md` in the working directory or a parent makes it skip `AGENTS.md`.
   - Only exception: a Claude Code environment that can't read `AGENTS.md` (older than v2.1.277, or the built-in agents-md plugin disabled). There, add a `CLAUDE.md` whose only line is `@AGENTS.md`, and list it in the inventory.

### Why (state of the tools, November 2026)

- **AGENTS.md** is stewarded by the Agentic AI Foundation (Linux Foundation). It's read natively by Codex, Cursor, Antigravity (since v1.20.3) and many others. Claude Code reads it since v2.1.277, but only when no CLAUDE.md is on the path; from v2.1.281 that also works on Bedrock, Vertex and Foundry.
- **Agent Skills** (SKILL.md) was donated to the Agentic AI Foundation on 2026-10-22. `.agents/skills/` is read by Codex, Cursor and Antigravity.
  - Claude Code still reads only `.claude/skills/` (confirmed in v2.1.318, Nov 2026).
  - Claude Code follows a symlinked skill folder and loads a skill once even if several paths point at it.
- **Local links, not committed ones.** Committed symlinks need symlink support at clone time (on Windows, Developer Mode plus `core.symlinks`; without them they check out as text files), and they put a second tree of tool folders in the repo. Generating them per clone keeps `.agents/` the single source and the repo free of tool folders.
- **No cross-tool format** exists yet for project MCP config, hooks, subagents or permissions.
  - Agent Plugins 1.0 (Aug 2026) packages skills and MCP servers for distribution. It isn't a repo config format.
- **Writing rules.** The evidence points the same way: few, specific rules that the code doesn't already say.
  - Gloaguen et al., "Evaluating AGENTS.md" (ICLR 2026):
    - Context files added 20%+ inference cost.
    - LLM-generated files slightly lowered task success; developer-written ones gave only a marginal gain.
    - Architecture overviews didn't help.
    - Another 2026 study (Lulla et al.) found an AGENTS.md cut runtime and tokens. Both support specific, non-redundant content.
  - GitHub's analysis of 2,500+ agents.md files: vagueness was the main failure. The good files led with runnable commands, showed code examples and stated boundaries.
  - IFScale (NeurIPS 2025):
    - Instruction-following drops as the number of instructions grows; the best models reached 68% at 500.
    - Models favor earlier instructions. So use fewer rules, most important first.
  - A study of 466 open-source projects (2025–26):
    - Half of AGENTS.md files never changed after they were created.
    - In the most-edited files, added instructions outnumbered removed ones about four to one. Pruning has to be deliberate.
  - Anthropic's prompting guidance:
    - Give the reason behind an instruction.
    - Say what to do rather than what not to do.
    - Drop CRITICAL/MUST emphasis, which current models over-apply.
  - Cursor's rule guidance:
    - Use concrete examples.
    - Reference files instead of pasting them.
    - Start small, and add a rule when the agent repeats a mistake.
    - Use a linter instead of copying a style guide.
  - Security: tools load instruction files at session start and treat them with close to system-prompt trust. Hidden-Unicode "Rules File Backdoor" attacks (Pillar Security, 2025) are one result. The Cloud Security Alliance's October 2026 note recommends three things:
    - Review changes to these files.
    - Scan them for hidden characters.
    - Move safety rules into enforced permissions.

## Target layout

Every folder that can exist, and when it does. **[always]** exists in every repo. **[when needed]** is created the first time something needs it. **[tool]** is created only once someone uses that tool.

```text
repo/
├── AGENTS.md                         [always]      the only instructions file
├── README.md                         [always]      the human front door; agents read it too
├── docs/                             [when needed] project knowledge for people and agents
│   ├── README.md                     [when needed]   index, once there are several docs
│   └── <topic>.md                                    e.g. notation.md, data.md, reproduce.md
├── <subdir>/AGENTS.md                [when needed] rules for one part of the tree
├── .gitignore                        [always]      ignores the local tool folders below
├── .agents/                                        vendor-neutral agent tooling
│   ├── README.md                     [always]      ontology + inventory
│   ├── skills/<name>/                [when needed] canonical skills (Codex, Cursor, Antigravity read these)
│   │   ├── SKILL.md
│   │   ├── scripts/                                  code the skill runs
│   │   ├── references/                               long material the skill reads on demand
│   │   └── assets/                                   templates and files the skill uses
│   ├── rules/<topic>.md              [when needed] topic rules, each linked from AGENTS.md
│   ├── scripts/
│   │   ├── link-agent-tools.sh       [always]        makes the local links below (from this skill's assets/)
│   │   └── <hook>.sh                 [when needed]   hook scripts shared by every tool's hook config
│   ├── tools/<path a tool reads>     [when needed] tool files with no neutral format, e.g. tools/.mcp.json,
│   │                                                 tools/.claude/settings.json, tools/.claude/agents/<name>.md
│   ├── mcp_config.json               [tool]        Antigravity only: MCP mirror
│   ├── hooks.json                    [tool]        Antigravity only: hooks
│   └── agents/<name>.md              [tool]        Antigravity only: subagents
│
│   Everything below is local: links made by link-agent-tools.sh, gitignored, never committed.
├── .mcp.json                         [local]       -> .agents/tools/.mcp.json (MCP servers, Claude Code)
├── .claude/                          [local]       Claude Code (primary tool)
│   ├── skills/<name>                               -> ../../.agents/skills/<name>
│   ├── rules/<topic>.md                            -> ../../.agents/rules/<topic>.md (rules with paths: only)
│   ├── agents/<name>.md                            -> .agents/tools/.claude/agents/ (Cursor reads these too)
│   ├── settings.json                               -> .agents/tools/.claude/settings.json (hooks, permissions)
│   └── settings.local.json                         personal overrides, a real file, never in .agents/
├── .cursor/mcp.json                  [local, tool] -> .agents/tools/.cursor/mcp.json (skills, subagents and hooks come from .claude/)
└── .codex/                           [local, tool] -> .agents/tools/.codex/: config.toml (MCP), hooks.json, agents/<name>.toml
```

Three entries under `.agents/` (`mcp_config.json`, `hooks.json`, `agents/`) look neutral but only Antigravity reads them. Treat them as tool-specific files.

Never in the repo:
- Tool folders and files: `.claude/`, `.cursor/`, `.codex/`, `.mcp.json`. They are local links; their sources live in `.agents/`.
- `CLAUDE.md`, `.claude/CLAUDE.md`, `CLAUDE.local.md`, `GEMINI.md`, `.cursorrules`, `.cursor/rules/`, `.github/copilot-instructions.md`
- command folders (`.claude/commands/`, `.cursor/commands/`): commands are skills
- secrets

## Procedure

### 1. Survey

From the repo root, find what already exists:

```sh
ls -d AGENTS.md CLAUDE.md .claude/CLAUDE.md CLAUDE.local.md GEMINI.md .cursorrules \
  .github/copilot-instructions.md .mcp.json .claude .cursor .codex .agents .agent .gemini \
  .vscode/mcp.json 2>/dev/null
find . \( -name node_modules -o -name .git \) -prune -o \
  \( -name AGENTS.md -o -name AGENTS.override.md -o -name CLAUDE.md -o -name CLAUDE.local.md \
     -o -name GEMINI.md -o -name SKILL.md -o -name '*.mdc' \) -print
# A CLAUDE.md above the repo also switches off AGENTS.md in Claude Code:
d=$(pwd); while [ "$d" != "/" ]; do d=$(dirname "$d"); \
  ls "$d/CLAUDE.md" "$d/CLAUDE.local.md" "$d/.claude/CLAUDE.md" 2>/dev/null; done
```

Then:
- List the contents of any `.claude/`, `.cursor/`, `.codex/`, `.agent/` or `.agents/` folder you found.
- Read the build files (`package.json`, `Makefile`, `pyproject.toml`, `Cargo.toml`, `justfile` and so on) to learn the real commands.
- Don't edit files outside the repo. If a parent `CLAUDE.md` turns up, tell the person. The fixes:
  - Move it into `~/.claude/CLAUDE.md`, which doesn't count.
  - Or set Claude Code's Project instructions to `claude-md-and-agents-md` (in `/config`).

### 2. Plan, then confirm

Write a short migration plan: files to create, merge, move and delete. If the person is present, confirm once before deleting or moving anything. Everything stays recoverable through git, so prefer `git mv` and work on a branch if the repo has uncommitted changes.

### 3. Instructions into AGENTS.md

1. **Merge.** Combine every instruction file you found into one `AGENTS.md`: `CLAUDE.md`, `.claude/CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `.github/copilot-instructions.md`, and always-applied `.cursor/rules/*.mdc` or `.claude/rules/*.md`.
   - Remove duplicates and keep the more specific wording.
   - Ask about real contradictions.
   - Route each rule using the "Rules" section of `assets/ontology-template.md`:
     - Style a formatter or linter can enforce moves into that tool's config.
     - Must-always/never rules become hooks or permissions.
     - Procedures become skills.
     - Project knowledge goes to `docs/`.
   - Drop lines that fail the removal test: platitudes, overviews, anything the code already says.
2. **Scoped rules** (Cursor `globs`, Claude Code `paths:`, Antigravity `.agents/rules/`):
   - If a rule is scoped to one directory, move it to a nested `AGENTS.md` in that directory.
   - If it's a cross-cutting file-type rule that's short, fold it into the root file.
   - Otherwise move it to `.agents/rules/<topic>.md`, link it from `AGENTS.md`, and follow "Topic rule files" in `assets/ontology-template.md`. That covers `paths:` frontmatter, so Claude Code loads it automatically.
3. **Imports.** Replace `@path` imports with plain backticked paths, for example: "API conventions: see `docs/api.md`". Claude Code expands `@` imports, but other agents don't, and Antigravity has its own `@` syntax.
4. **Content.** Start from `assets/AGENTS-template.md`, and write each line following the "Rules" section of `assets/ontology-template.md`. Keep the file under about 150 lines (Claude Code advises under 200; Codex truncates past 32 KiB combined).
   - Keep only what an agent can't learn from the code: exact commands, conventions that differ from defaults, where new things go, gotchas, boundaries.
   - Leave out overviews, directory trees and dependency lists.
   - Check that every command you list actually exists.
   - Put the most important rules first.
   - Delete template sections that have nothing real in them. Never leave placeholders.
   - If you're drafting rules from the code rather than from the person, keep the draft short and ask them to confirm it. Generated rules tend to add bulk without helping.
5. **Clean up.** Delete the merged legacy files, including a `CLAUDE.md` that only contains `@AGENTS.md`.
6. **Claude Code-only instructions** go in a short `## Claude Code` section of `AGENTS.md`.
7. **Docs.**
   - Move project knowledge you find in instruction files or agent folders into `docs/`: long reference sections, notation tables, data notes, run or reproduce steps.
   - Link each one from the Docs section of `AGENTS.md`. See "Side note: docs/ and .agents/" below.

### 4. Ontology

1. Write `.agents/README.md` from `assets/ontology-template.md` and fill in the inventory.
2. Copy this skill's `assets/link-agent-tools.sh` to `.agents/scripts/link-agent-tools.sh`.
3. Add the tool folders to `.gitignore`:
   ```gitignore
   # Agent tool folders: local links into .agents/, made by .agents/scripts/link-agent-tools.sh
   .claude/
   .cursor/
   .codex/
   .mcp.json
   ```
4. If any of those were committed, move each real file into `.agents/` first (skills to `.agents/skills/`, rules to `.agents/rules/`, everything else to `.agents/tools/<same path>`) with `git mv`, then `git rm -r --cached` the folder. Leave `.claude/settings.local.json` where it is: it's personal.
5. Tell the person to add one line to the README's setup section: run `bash .agents/scripts/link-agent-tools.sh` after cloning (on Windows, turn on Developer Mode first).

### 5. Skills

1. **Move.** Move skills from `.claude/skills/`, `.cursor/skills/`, `.codex/skills/` and `.agent/skills/` into `.agents/skills/<name>/` with `git mv`.
   - Each skill folder must be a direct child of `skills/`; Antigravity scans only one level deep. Flatten any category folders.
2. **Convert commands to skills.** That covers `.claude/commands/*.md`, `.cursor/commands/*.md` and Antigravity `.agent(s)/workflows/*.md`.
   - One folder per command, named after it, with `SKILL.md` holding `name` and `description` frontmatter and the command text as the body.
   - Add `disable-model-invocation: true` when the command has side effects (deploy, release, publish). Claude Code and Cursor honor it.
3. **Frontmatter rules.**
   - `name`: same as the folder; lowercase letters, numbers and hyphens; at most 64 characters.
   - `description`: what the skill does and when to use it.
   - Prefer the spec fields (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`). Use Claude Code-only fields only when the skill needs them.
4. **Bridge.** Run `bash .agents/scripts/link-agent-tools.sh`. It links the skills, and any topic rules with `paths:`, for Claude Code.

### 6. MCP servers

1. **Gather.** Collect servers from `.mcp.json`, `.cursor/mcp.json`, `.codex/config.toml`, `.agents/mcp_config.json` and `.vscode/mcp.json`.
2. **Canonical file.** Write them all into `.agents/tools/.mcp.json`. The link script puts it at `.mcp.json`, Claude Code's project file:
   ```json
   {
     "mcpServers": {
       "local-example": { "command": "npx", "args": ["-y", "some-mcp-server"], "env": { "API_KEY": "${API_KEY}" } },
       "remote-example": { "type": "http", "url": "https://example.com/mcp" }
     }
   }
   ```
   - Reference secrets as `${VAR}` and never commit values.
   - Remote servers need `"type": "http"`.
   - Claude Code asks each person to approve project servers on first use.
3. **Mirrors.** Keep another tool's MCP file only if someone here uses that tool, and make its server list match `.agents/tools/.mcp.json`:
   - Cursor: `.agents/tools/.cursor/mcp.json`, which uses `${env:VAR}`.
   - Codex: TOML `[mcp_servers.<name>]` tables in `.agents/tools/.codex/config.toml`. Codex loads it only in trusted projects.
   - Antigravity: `.agents/mcp_config.json`, read in place, with `serverUrl` for remote servers.
   - Run the link script after adding one.
4. **Inventory.** List every server in the ontology inventory.

### 7. Other tool-specific pieces (only when needed)

- **Hooks.**
  - Put the logic in a script under `.agents/scripts/` and call it from `hooks` in `.agents/tools/.claude/settings.json` (linked to `.claude/settings.json`). Cursor also runs hooks from `.claude/settings.json` through its third-party hooks support.
  - Add `.agents/tools/.codex/hooks.json` or `.agents/hooks.json` (Antigravity, read in place) only for tools in use.
  - Event names and payloads differ between tools, so test in each.
- **Subagents.** `.agents/tools/.claude/agents/<name>.md` (linked to `.claude/agents/`) with `name` and `description` frontmatter; the body is the prompt. Cursor reads `.claude/agents/` too.
- **Permissions and settings.**
  - Shared settings go in `.agents/tools/.claude/settings.json` (linked to `.claude/settings.json`).
  - Personal settings go in `.claude/settings.local.json`, a real file that stays on that machine (`.claude/` is gitignored).
  - No secrets in shared files.
- **Inventory.** List each one with the reason it's tool-specific.
- Run the link script after adding any of them, and check the tool loads its file through the link.

### 8. Verify

Run the link script, then the checks in the ontology's Maintenance section. All must pass:
- No CLAUDE.md variants exist.
- Nothing in a tool folder (`.claude/`, `.cursor/`, `.codex/`, `.mcp.json`) is tracked by git, and `.gitignore` covers them.
- Every skill name matches its folder.
- Every skill has a working `.claude/skills/` link, and every entry there is a link, not a copy.
- Every topic rule is linked from an `AGENTS.md`, and the ones with `paths:` have a `.claude/rules/` link.
- `.agents/tools/.mcp.json` parses.
- `AGENTS.md` is under about 150 lines.
- No hidden characters are in any instruction or skill file.
- No secrets are committed.

If a Claude Code session is available, start a new one in the repo and check two things:
- `/memory` lists `AGENTS.md` (v2.1.280 and later; on older versions, ask Claude what its project instructions say).
- Typing `/` shows the skills.

Cursor reads both `.agents/skills/` and `.claude/skills/`. If a skill appears twice there, that's the bridge: harmless, but mention it.

### 9. Report

Tell the person, briefly:
- what was created, merged, moved and deleted
- the tool-specific files that remain and why
- anything they need to do themselves: a parent CLAUDE.md to move, the link script to run in each clone (Windows: Developer Mode first), the README setup line

## Side note: docs/ and .agents/

They answer different questions. `docs/` holds what the project knows. `.agents/` holds how agents are set up to work on it. Most of what feels like "context for the agent" is really project knowledge, and it belongs in `docs/`.

**Put it in `docs/` at the repo root when a person would read it too.** Examples:
- notation and symbol tables
- data dictionaries and where the data came from
- how to run or reproduce an experiment
- design decisions
- API or schema conventions

A co-author, a reviewer, or you in six months needs these as much as an agent does. In a hidden dot-folder people won't find them, and they read as tool config.

**Put it in `.agents/` only when it exists solely to steer agents**, so no person would read it for its own sake:
- material one skill needs: that skill's `references/` or `assets/`
- a topic rule file: `.agents/rules/`
- the ontology itself

**How agents find docs.** The Docs section of `AGENTS.md` has one line per doc: the path, what's in it, and when to read it. Agents open a doc when a task calls for it. They don't load every doc each session.
- Use plain backticked paths, not `@` imports.
- Never paste a doc's content into `AGENTS.md`.

**One source per fact.**
- Don't restate the README or a doc in `AGENTS.md`; link to it.
- If a skill needs a doc people also use, have the skill point to the file in `docs/` rather than copying it into `references/`. Copies drift.
- The ETH study points the same way: generated context files only started to help once the repos' own docs were removed. They had mostly been repeating the docs.

**Keep docs true.**
- A wrong doc is worse than a missing one, because agents act on what they read.
- When a change makes a doc wrong, update it in the same change.
- For docs that drift easily, put the rule in `AGENTS.md`, for example: "When you introduce a symbol, add it to `docs/notation.md`."

**Scale.**
- With more than a few docs, keep a short index in `docs/README.md` (file, one-line summary), so agents open the right one instead of reading them all.
- Don't keep generated API reference in `docs/` for the agents' sake. They can read the source.

## Templates

- `assets/AGENTS-template.md`: the starting point for `AGENTS.md`.
- `assets/ontology-template.md`: `.agents/README.md`, the ontology. Its "Rules" section says where each kind of rule goes and how to write one; its Maintenance section holds the checks.
- `assets/link-agent-tools.sh`: copied to `.agents/scripts/link-agent-tools.sh`.
