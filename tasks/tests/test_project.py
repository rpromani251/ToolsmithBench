"""Cross-check the public action table and pytest collection settings."""

import tomllib
from pathlib import Path

from toolsmithbench.llm import AGENT_TOOLS
from toolsmithbench.runner import AGENT_TOOLS_NO_LIBRARY

ROOT = Path(__file__).parents[2]


def test_documented_agent_actions():
    readme = (ROOT / "README.md").read_text()
    table = readme.split("| Action | Purpose |")[1].split("\n\n", 1)[0]
    documented = {row.split()[1].strip("`") for row in table.splitlines() if row.startswith("| ")}
    enabled = {t["function"]["name"] for t in AGENT_TOOLS}
    disabled = {t["function"]["name"] for t in AGENT_TOOLS_NO_LIBRARY}
    assert documented == enabled
    assert enabled - disabled == {"register_tool", "browse_library"}
    assert "`search_library(query)`" not in readme
    assert "— no false positives" not in readme


def test_pytest_config():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "collect_ignore_glob" not in config["tool"]["pytest"]["ini_options"]
