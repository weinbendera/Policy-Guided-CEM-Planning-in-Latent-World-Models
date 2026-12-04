# AGENTS.md

## Commands
- Install: `<command>`
- Test (all): `<command>`
- Test (one file): `<command>`
- Lint / format: `<command>` (the formatter owns style; don't restate its rules here)
- Build: `<command>`

## Conventions
- <a convention that differs from the defaults, with a short example and, if it isn't obvious, the reason>

## Layout
- <where new things go, e.g. "New experiments go in `experiments/<short-name>/`">

## Gotchas
- <things that have tripped up agents or new contributors>

## Boundaries
- Always: <e.g. run the one-file test on files you change>
- Ask first: <e.g. adding dependencies, changing public APIs, editing migrations>
- Never: <e.g. commit secrets, edit generated files, write to `data/raw/`>

## Topic rules
- Before <kind of work, e.g. editing `*.sql`>, read `.agents/rules/<topic>.md`.

## Docs
- <topic>: `docs/<file>.md` (<what's in it and when to read it>)

## Agent tooling
Agent tooling in this repo is agent-agnostic. Before adding or changing skills, MCP servers, rules, subagents, hooks or agent settings, read `.agents/README.md`, follow its policy and update its inventory. This is the only instructions file: don't create CLAUDE.md, GEMINI.md, .cursorrules or similar. Tool folders (`.claude/`, `.mcp.json` and so on) are local links into `.agents/`: change files in `.agents/`, never commit the tool folders, and run `bash .agents/scripts/link-agent-tools.sh` if a skill or rule is missing.
