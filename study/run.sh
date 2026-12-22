#!/usr/bin/env bash
# Run the study on Linux: study/run.sh [FILE...]
# With no FILE it runs every strategy, which takes about two days on 4 cores.
# These are other people's strategies: use a machine without your keys on it.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="${WORK:-$here/work}"
mkdir -p "$work"
commit="$(sed -n 's/^STRATEGIES_COMMIT = "\(.*\)"/\1/p' "$here/config.py")"

[ -d "$work/venv" ] || python3.12 -m venv "$work/venv"
. "$work/venv/bin/activate"
pip install -q -r "$here/requirements.txt" "$here/.."

[ -d "$work/fs" ] || git clone -q https://github.com/freqtrade/freqtrade-strategies "$work/fs"
git -C "$work/fs" checkout -q "$commit"

[ -f "$work/data/manifest.json" ] || python "$here/data.py" "$work/data" --skip-1m
[ -f "$work/data/manifest-1m.json" ] || python "$here/data.py" "$work/data" --only-1m

if [ "$#" -eq 0 ]; then
  mapfile -t files < <(find "$here/controls" "$work/fs" -name '*.py' | sort)
else
  files=("$@")
fi
for file in "${files[@]}"; do
  [ -f "$file" ] || file="$(find "$work/fs" "$here/controls" -name "$(basename "$file" .py).py" | head -1)"
  python "$here/run_one.py" "$file" --data "$work/data" --out "$work/out"
done
mkdir -p "$work/table"
python "$here/collect.py" "$work/out" --write "$work/table"
echo "$work/table/results.csv"
