#!/usr/bin/env bash
# Scaffold a new project from templates/project into nvidia_isaac_ros/NN_<name>.
#   tools/new_project.sh my_project "One-line description"
set -e
cd "$(dirname "$0")/.."
NAME="$1"; DESC="${2:-TODO: description}"
[[ "$NAME" =~ ^[a-z0-9_]+$ ]] || { echo "usage: $0 <snake_case_name> [description]"; exit 1; }
ls nvidia_isaac_ros | grep -q "^[0-9][0-9]_$NAME$" && { echo "$NAME already exists"; exit 1; }
N=$(ls nvidia_isaac_ros | grep -E '^[0-9]{2}_' | sed 's/_.*//' | sort -n | tail -1 | sed 's/^0*//')
DIR="nvidia_isaac_ros/$(printf '%02d' $(( ${N:-0} + 1 )))_$NAME"
cp -r templates/project "$DIR"
grep -rl "__PROJECT__" "$DIR" | xargs sed -i.bak "s/__PROJECT__/$NAME/g; s|__DESC__|$DESC|g"
find "$DIR" -name '*.bak' -delete
mv "$DIR/src/__PROJECT__" "$DIR/src/$NAME" 2>/dev/null || true
chmod +x "$DIR/run.sh"
printf '| %d | [%s](%s/) | %s |\n' $(( ${N:-0} + 1 )) "$NAME" "$DIR" "$DESC" >> README.md
echo "created $DIR/ and added it to README.md"
