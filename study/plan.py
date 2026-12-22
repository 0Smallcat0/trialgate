"""Print the files to run as a GitHub Actions output: python plan.py FS_REPO RUN_FILE

RUN_FILE holds "all" or one path per line.
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
wanted = [line.strip() for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
if wanted[0] == "all":
    files = ["repo/study/controls/PlantedEdge.py", "repo/study/controls/PureNoise.py"]
    files += sorted(f"fs/{path.relative_to(root).as_posix()}" for path in root.rglob("*.py"))
else:
    files = [line for line in wanted if not line.startswith("#")]
print("files=" + json.dumps(files))
