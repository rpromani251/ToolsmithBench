"""Keep test collection out of generated results and mounted tool examples."""

import os

collect_ignore_glob = ["results/*", "seed_library/*"]

# Unit tests use scripted responses and local library search only.
os.environ.pop("OPENROUTER_API_KEY", None)
os.environ["HF_HUB_OFFLINE"] = "1"

# The ordinary suite executes only trusted fixtures, even on hosts without Docker.
# The separate integration job exercises the actual default sandbox.
if os.environ.get("TOOLSMITH_TEST_DOCKER") == "1":
    os.environ.pop("TOOLSMITH_UNSAFE_LOCAL", None)
else:
    os.environ.pop("TOOLSMITH_DOCKER_IMAGE", None)
    os.environ["TOOLSMITH_UNSAFE_LOCAL"] = "1"
