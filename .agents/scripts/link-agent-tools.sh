#!/usr/bin/env bash
# Link the agent tooling in .agents/ into the places each tool reads it from.
# .agents/ is the only committed source; these links are local to each clone and
# gitignored. Run after cloning, and after pulling or making changes that add, rename
# or remove a skill, a topic rule with `paths:`, or a file under .agents/tools/.
#
#   bash .agents/scripts/link-agent-tools.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export MSYS=winsymlinks:nativestrict  # Git Bash on Windows: fail instead of silently copying

link() {  # link <target, relative to the link's folder> <link path>
    local target=$1 path=$2
    [ -L "$path" ] && return 0
    if [ -e "$path" ]; then
        echo "skipped $path: a real file is there; move it into .agents/ first" >&2
        return 0
    fi
    mkdir -p "$(dirname "$path")"
    if ! ln -s "$target" "$path" 2>/dev/null; then
        echo "could not link $path. On Windows, turn on Developer Mode" \
            "(Settings > System > For developers) and run this again." >&2
        exit 1
    fi
    echo "linked $path"
}

# Skills -> .claude/skills/<name> (Claude Code reads only .claude/skills/)
for dir in .agents/skills/*/; do
    [ -d "$dir" ] || continue
    name=$(basename "$dir")
    link "../../.agents/skills/$name" ".claude/skills/$name"
done

# Topic rules with paths: frontmatter -> .claude/rules/<topic>.md (auto-loaded by Claude Code)
for file in .agents/rules/*.md; do
    [ -f "$file" ] && grep -q '^paths:' "$file" || continue
    name=$(basename "$file")
    link "../../.agents/rules/$name" ".claude/rules/$name"
done

# Tool files with no neutral format: .agents/tools/<path> -> <path>
if [ -d .agents/tools ]; then
    while IFS= read -r -d '' file; do
        path=${file#.agents/tools/}
        folder=$(dirname "$path")
        up=""
        [ "$folder" = "." ] || up="$(echo "$folder" | sed -E 's#[^/]+#..#g')/"
        link "${up}.agents/tools/$path" "$path"
    done < <(find .agents/tools -type f -print0)
fi

# Remove links whose target is gone (a skill, rule or tool file was removed or renamed)
for root in .claude .cursor .codex; do
    [ -d "$root" ] && find "$root" -type l ! -exec test -e {} \; -print -delete
done
[ -L .mcp.json ] && [ ! -e .mcp.json ] && rm .mcp.json && echo "removed dangling .mcp.json"
exit 0
