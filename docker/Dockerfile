FROM vllm/vllm-openai:cu135-nightly-aarch64
COPY speculators /opt/speculators-src
RUN python3 -m venv --system-site-packages /opt/spec && /opt/spec/bin/pip install --no-cache-dir /opt/speculators-src
ENTRYPOINT []
