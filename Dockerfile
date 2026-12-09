# TAG-K (ICRA 2026) -- Tail-Averaged Greedy Kaczmarz for online inertial parameter estimation.
# CPU-only replication image: Python package `online_estimators` + optional C++/pybind11 backend.
#
# Build:
#   docker build --progress=plain -t osrr/a2r-lab__tag-k:demo .
# Run the default demo (pytest suite + examples + mini Exp-1 benchmark, ends with "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_tagk osrr/a2r-lab__tag-k:demo
# Options (env vars): DEMO_SEEDS=5 (trials per estimator), DEMO_TSIM=10 (s), DEMO_NOISE=medium,
#   DEMO_SKIP_TESTS=1 to skip pytest.
# Interactive shell:
#   docker run --rm -it --name osrr_tagk osrr/a2r-lab__tag-k:demo bash
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libeigen3-dev git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/tagk
COPY . /opt/tagk

# Python package (+ dev extras: pytest) and the compiled C++ estimators (online_estimation._core).
# tqdm is used by the research scripts under python/.
RUN pip install --no-cache-dir -e ".[dev]" tqdm \
    && pip install --no-cache-dir ./cpp \
    && python -c "from online_estimators.estimators import _backend as b; assert b.HAS_CPP; print('C++ backend OK')"

CMD ["bash", "/opt/tagk/docker/run_demo.sh"]
