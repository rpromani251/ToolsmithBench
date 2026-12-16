"""The agent can read both the system prompt and its workspace instructions."""

import json
from pathlib import Path

from toolsmithbench.library import ToolLibrary
from toolsmithbench.registry import load_all_tasks
from toolsmithbench.runner import build_system_prompt


def test_instructions_match_actions_and_runtime(tmp_path):
    library = ToolLibrary(tmp_path / "lib")
    for task in load_all_tasks(Path(__file__).parents[1]):
        off = build_system_prompt(task, task.workspace_dir, None)
        assert "pip install" not in off
        assert "library" not in off.lower()
        assert "register_tool" not in off
        assert "network" in off.lower()
        assert str(task.step_limit) in off
        on = build_system_prompt(task, task.workspace_dir, library)
        if task.tool_library_enabled:
            assert "register_tool" in on and "browse_library" in on
            assert "from tool import" in on
            assert "saves tokens" not in on
        else:
            assert off == on


def test_output_examples_are_valid_json():
    for task in load_all_tasks(Path(__file__).parents[1]):
        instructions = (task.workspace_dir / task.instructions_file).read_text()
        for block in instructions.split("```json")[1:]:
            assert isinstance(json.loads(block.split("```")[0]), dict)
