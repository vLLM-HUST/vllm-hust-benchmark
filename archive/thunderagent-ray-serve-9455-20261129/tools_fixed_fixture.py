import concurrent.futures
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

cases = json.loads(Path("/tmp/live64-cases.json").read_text())
outlock = threading.Lock()


def bounds():
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))


def main(root):
    def handle(msg):
        try:
            i = msg["case"]
            assert type(i) is int and 0 <= i < len(cases)
            cwd = root / str(i)
            op = msg["op"]
            if op == "prepare":
                cwd.mkdir()
                git = ["/tmp/bin/git", "-C", str(cwd)]
                subprocess.run(git + ["init", "-q"], check=True, stderr=subprocess.PIPE)
                (cwd / ".git/objects/info/alternates").write_text(
                    "/tmp/sympy.git/objects\n"
                )
                subprocess.run(
                    git + ["checkout", "-q", "--detach", cases[i]["base_commit"]],
                    check=True,
                )
                assert (
                    subprocess.check_output(
                        git + ["rev-parse", "HEAD"], text=True
                    ).strip()
                    == cases[i]["base_commit"]
                )
                commit = subprocess.check_output(git + ["cat-file", "-p", "HEAD"])
                stamp = int(
                    next(
                        line
                        for line in commit.splitlines()
                        if line.startswith(b"committer ")
                    ).rsplit(b" ", 2)[1]
                )
                for parent, dirs, files in os.walk(cwd, topdown=False):
                    for name in files + dirs:
                        os.utime(
                            os.path.join(parent, name),
                            (stamp, stamp),
                            follow_symlinks=False,
                        )
                os.utime(cwd, (stamp, stamp))
                value = {"ok": True}
            elif op == "seal":
                os.utime(root, (946684800, 946684800))
                value = {"ok": True}
            else:
                assert op == "exec"
                with tempfile.TemporaryFile(dir=root) as log:
                    p = subprocess.run(
                        [
                            "timeout",
                            "-k",
                            "2",
                            "30",
                            "/usr/bin/python3",
                            "/tmp/local/tool-shell.py",
                            msg["command"],
                        ],
                        cwd=cwd,
                        stdin=subprocess.DEVNULL,
                        env={
                            "HOME": str(cwd),
                            "PATH": "/tmp/bin:/usr/local/bin:/usr/bin:/bin",
                            "PAGER": "cat",
                            "LC_ALL": "C.UTF-8",
                        },
                        stdout=log,
                        stderr=log,
                        preexec_fn=bounds,
                    )
                    log.seek(0)
                    value = {
                        "output": log.read(16000).decode(errors="replace"),
                        "returncode": p.returncode,
                    }
            reply = {"key": msg["key"], "value": value}
        except Exception as e:
            reply = {"key": msg["key"], "error": repr(e)}
        with outlock:
            print(json.dumps(reply), flush=True)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for line in sys.stdin:
            pool.submit(handle, json.loads(line))


root = Path("/tmp/rtc-local-worktrees")
root.mkdir()
try:
    main(root)
finally:
    import shutil

    shutil.rmtree(root)
