#!/usr/bin/env bash
# Headless TAG-K demo: pytest suite, bundled examples, mini Exp-1 benchmark.
set -u
cd /opt/tagk
status=0
python -c "from online_estimators.estimators import _backend as b; print('[demo] C++ backend available:', b.HAS_CPP)"

if [ "${DEMO_SKIP_TESTS:-0}" != "1" ]; then
  echo "[demo] === pytest ==="
  python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -n 25
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[demo] pytest FAILED"; status=1; }
fi

for ex in basic_estimation compare_kaczmarz; do
  echo "[demo] === examples/$ex.py ==="
  python examples/$ex.py || { echo "[demo] $ex FAILED"; status=1; }
done

echo "[demo] === mini Exp-1: TAG-K vs RLS/KF/Kaczmarz on closed-loop quadrotor ==="
python docker/mini_exp1.py || status=1

if [ $status -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $status
