set -eu
r=$PWD
export PYTHONDONTWRITEBYTECODE=1
for phase in run large; do
  script=run.sh
  if test "$phase" = large; then script=run_large.sh; fi
  status=0
  bash "$script" "$r" "$1" run.exit > "$phase.log" 2>&1 || status=$?
  echo "$status" > "$phase.exit"
  if test "$status" != 0; then exit "$status"; fi
done
