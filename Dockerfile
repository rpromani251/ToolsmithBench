FROM python:3.12-slim
RUN python -m pip install --no-cache-dir python-sat==1.9.dev2 "pytest>=8" "pyyaml>=6"
WORKDIR /workspace
