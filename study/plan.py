"""Print the files to run as a GitHub Actions output: python plan.py FS_REPO RUN_FILE

RUN_FILE holds "all" or one path per line. "fs" is the strategies repository.
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
wanted = [line.strip() for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
if wanted[0] == "all":
    controls = ("PureNoise", "PlantedEdge", "PlantedEdge60", "PlantedEdge90", "PlantedEdge100")
    files = [f"repo/study/controls/{name}.py" for name in controls]
    files += sorted(f"fs/{path.relative_to(root).as_posix()}" for path in root.rglob("*.py"))
else:
    files = [line for line in wanted if not line.startswith("#")]
print("files=" + json.dumps(files))
