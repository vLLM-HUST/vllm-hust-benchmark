"""Archive completed batches, retaining the complete test-output window and full log checksums."""

import hashlib
import io
from pathlib import Path
import sys
import tarfile


def member(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


with tarfile.open(mode="w|gz", fileobj=sys.stdout.buffer) as archive:
    archive.add("identity.json")
    for folder in sorted(Path(".").iterdir()):
        if not (folder / "grades.json").exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix != ".testlog":
                archive.add(path)
                continue
            raw = path.read_bytes()
            start = raw.find(b"+ : '>>>>> Start Test Output'")
            # shallow-base git show produces a full repository diff before the tests
            data = raw[start:] if start != -1 else raw[-24000:]
            member(archive, str(path), data)
            member(
                archive, str(path) + ".sha256", hashlib.sha256(raw).hexdigest().encode()
            )
