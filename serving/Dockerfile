# syntax=docker/dockerfile:1.7
# CPU inference service for the PointPillars ONNX detector (FastAPI + ONNX Runtime).
#
# The ONNX file is not in the repository; pass the directory that holds it as a
# named build context:
#   docker build -f serving/Dockerfile --build-context model=$HOME/data/av/work -t avp-serving:0.1.0 .
#   docker build -f serving/Dockerfile --build-context model=... --target test -t avp-serving:0.1.0-test .
#
# Stages: builder (compiles the avp C++ kernels, builds the venv) -> runtime
# (slim, non-root, no compiler) -> test (runtime + pytest + the API tests).

ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ---------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
# build tools for the pybind11 extension (stay in this stage)
RUN pip install scikit-build-core==0.10.7 pybind11==2.13.6 cmake==3.31.6 ninja==1.11.1.4
WORKDIR /src
COPY pyproject.toml CMakeLists.txt README.md LICENSE ./
COPY cpp cpp
COPY avp avp
RUN pip wheel --no-build-isolation --no-deps -w /wheels .
COPY serving/requirements.txt /tmp/requirements.txt
# sympy/mpmath (~60 MB) are pulled in by onnxruntime for its offline graph tools
# only; inference does not import them, so they are removed from the runtime venv.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install -r /tmp/requirements.txt \
    && /opt/venv/bin/pip install --no-deps /wheels/avp-*.whl \
    && /opt/venv/bin/pip uninstall -y sympy mpmath \
    && find /opt/venv -name "__pycache__" -prune -exec rm -rf {} + \
    && cd / && /opt/venv/bin/python -c "import avp.box_ops as b, onnxruntime; assert b.HAVE_CPP, 'C++ kernels missing'"

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY serving/__init__.py serving/app.py serving/model.py serving/settings.py serving/
COPY --from=model pointpillars.onnx /models/pointpillars.onnx
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AVP_MODEL_PATH=/models/pointpillars.onnx \
    OMP_NUM_THREADS=1
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"]
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log", "--timeout-graceful-shutdown", "20"]

# ---------------------------------------------------------------- test
FROM runtime AS test
USER root
COPY serving/requirements-test.txt /tmp/requirements-test.txt
RUN pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements-test.txt
COPY serving/tests serving/tests
USER 10001:10001
CMD ["python", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "serving/tests"]
