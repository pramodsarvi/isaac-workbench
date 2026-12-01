#!/usr/bin/env bash
# Scaffold a new project from templates/project.   tools/new_project.sh my_project "One-line description"
set -e
cd "$(dirname "$0")/.."
NAME="$1"; DESC="${2:-TODO: description}"
[[ "$NAME" =~ ^[a-z0-9_]+$ ]] || { echo "usage: $0 <snake_case_name> [description]"; exit 1; }
[ -e "$NAME" ] && { echo "$NAME already exists"; exit 1; }
cp -r templates/project "$NAME"
grep -rl "__PROJECT__" "$NAME" | xargs sed -i "s/__PROJECT__/$NAME/g; s|__DESC__|$DESC|g"
mv "$NAME/src/__PROJECT__" "$NAME/src/$NAME" 2>/dev/null || true
chmod +x "$NAME/run.sh"
printf '| [%s](%s/) | %s |\n' "$NAME" "$NAME" "$DESC" >> README.md
echo "created $NAME/ and added it to README.md"
