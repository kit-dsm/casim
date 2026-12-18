"""Record code, inputs and environment before the final sweeps."""

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path


root = Path.cwd()
scenario = root / "scenarios/ijpe"
output = scenario / "outputs/final_provenance"
output.mkdir(parents=True, exist_ok=True)
code_paths = [*sorted((root / "src/casim").rglob("*.py")), scenario / "source.py",
              scenario / "scenario.yaml"]
for name in ("decisions", "variants", "data_card", "cosy_repo", "sweep"):
    code_paths.extend(sorted((scenario / name).rglob("*.yaml")))
input_paths = [*sorted((scenario / "data/canonical").rglob("*.csv")),
               *sorted((scenario / "data/non_picking").rglob("*.json")),
               scenario / "data/SHA256SUMS.txt"]


def freeze(paths):
    records = []
    overall = hashlib.sha256()
    for path in sorted(set(paths)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(root).as_posix()
        records.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
        overall.update(f"{relative}\t{digest}\n".encode())
    return records, overall.hexdigest()


code, code_hash = freeze(code_paths)
inputs, input_hash = freeze(input_paths)
packages = subprocess.check_output(["uv", "pip", "freeze", "--python", ".venv/bin/python"],
                                   text=True).splitlines()
algos = root.parent / "ware_ops_algos-pub"
algos_files = sorted(algos.rglob("*.py"))
algos_hash = hashlib.sha256()
for path in algos_files:
    algos_hash.update(path.relative_to(algos).as_posix().encode() + b"\0")
    algos_hash.update(hashlib.sha256(path.read_bytes()).digest())
result = {"captured_at": datetime.now().astimezone().isoformat(),
          "reported_base_commit": "b90cc34261f9951d73f1dbe1e55bfae6438b68f9",
          "reported_algorithms_commit": "8be13bea24f626d5bdafe8b0ea291a3664ab1de4",
          "server_checkout": str(root), "host": platform.node(),
          "os": platform.platform(), "python": platform.python_version(),
          "cpu_count": os.cpu_count(),
          "memory_info": Path("/proc/meminfo").read_text().splitlines()[:5],
          "workers": {"rq1": 6, "rq2": 6},
          "code_sha256": code_hash, "input_sha256": input_hash,
          "algorithms_source_sha256": algos_hash.hexdigest(),
          "dependencies": packages, "code_files": code, "input_files": inputs}
(output / "freeze.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"code={code_hash} input={input_hash} algorithms={algos_hash.hexdigest()}")
