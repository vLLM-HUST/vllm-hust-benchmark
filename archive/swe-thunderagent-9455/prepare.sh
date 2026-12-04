set -eu
export DOCKER_HOST="${DOCKER_HOST:?Set DOCKER_HOST to the isolated benchmark Docker daemon}"
cd "$(dirname "$0")"
python3 -c "import json; [print(r['instance_id'],r['base_commit']) for r in json.load(open('tasks.json'))]" | while read -r id sha; do
  tag="myc-swe-benefit:${id##*-}"
  docker image inspect "$tag" >/dev/null 2>&1 && continue
  box=$(docker create --network none --entrypoint /bin/bash swebench/sweb.eval.x86_64.sympy_1776_sympy-20590:latest -ec 'git init -q /tmp/base; git -C /tmp/base fetch --depth=1 file:///testbed "$1"; git -C /tmp/base checkout -f --detach "$1"; rm -rf /testbed; mv /tmp/base /testbed; git -C /testbed reflog expire --expire=now --all; git -C /testbed prune --expire now; test "$(git -C /testbed rev-list --all --count)" = 1' bash "$sha")
  docker start -a "$box"
  test "$(docker inspect -f '{{.State.ExitCode}}' "$box")" = 0
  docker commit "$box" "$tag" >/dev/null
  docker rm "$box" >/dev/null
  echo "ready $tag"
done
