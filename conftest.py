"""Keep test collection out of generated results and mounted tool examples."""

import os

collect_ignore_glob = ["results/*", "seed_library/*"]

# Unit tests use scripted responses and local library search only.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["HF_HUB_OFFLINE"] = "1"
