"""What agents read to install pavfmt must stay in step with the package."""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]


def read(name: str) -> dict:
    return json.loads((ROOT / name).read_text("utf-8"))


def test_every_manifest_names_the_same_plugin_and_version():
    for name in ("plugin.json", "gemini-extension.json"):
        assert (read(name)["name"], read(name)["version"]) == ("pavfmt", VERSION)
    assert read(".claude-plugin/plugin.json")["name"] == "pavfmt"
    for name in (".claude-plugin/marketplace.json", ".agents/plugins/marketplace.json"):
        assert read(name)["name"] == "penrosic" and [p["name"] for p in read(name)["plugins"]] == ["pavfmt"]


def test_the_skill_fits_every_agent():
    for file in (ROOT / "skills").glob("*/SKILL.md"):
        text = file.read_text("utf-8")
        head = dict(re.findall(r"^([\w-]+): (.+)$", text.split("---")[1], re.M))
        assert head["name"] == file.parent.name and len(head["description"]) <= 1024
        assert len(head.get("compatibility", "")) <= 500 and len(text.splitlines()) < 500
        for link in re.findall(r"\]\((references/[^)]+)\)", text):
            assert (file.parent / link).is_file()


def test_the_page_about_the_timeline_names_the_version_that_is_written():
    from pavfmt.pack import SCHEMA

    assert f'{{"version": {SCHEMA},' in (ROOT / "skills/watch-video/references/timeline.md").read_text("utf-8")
