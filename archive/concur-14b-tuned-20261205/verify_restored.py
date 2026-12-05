"""Verify restored bytes and match the installed controller source to its record."""

import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
manifest = json.loads(Path(__file__).with_name("archive-manifest.json").read_text())
for record in manifest["evidence_files"]:
    path = root / record["path"]
    data = path.read_bytes()
    assert len(data) == record["bytes"], record["path"]
    assert hashlib.sha256(data).hexdigest() == record["sha256"], record["path"]
for name, expected in manifest["installed_concur_artifact_sha256"].items():
    source = root / "concur-controller/src/concur_controller" / name
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, name
print(f"{len(manifest['evidence_files'])} files and the pinned CONCUR sources verified")
