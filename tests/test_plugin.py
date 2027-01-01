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
        for link in re.findall(r"\]\(([^)]+)\)", text):
            assert (file.parent / link).is_file()


def test_every_command_in_the_skill_exists():
    from pavfmt.cli import GUIDE, HELP

    pages = {page.stem for page in GUIDE.glob("*.md")}
    commands, options = set(re.findall(r"^pavfmt ([a-z]+)", HELP, re.M)), set(re.findall(r"--[a-z]+", HELP))
    table = re.findall(r"^\|.+\| (\w+) \|$", (ROOT / "skills/watch-video/SKILL.md").read_text("utf-8"), re.M)
    assert set(table[1:]) | {"note"} == pages
    for page in [*(ROOT / "skills").rglob("*.md"), *GUIDE.glob("*.md")]:
        for command in re.findall(r"^    (pavfmt .+)|`(pavfmt [^`]+)`", page.read_text("utf-8"), re.M):
            words = "".join(command).split("   ")[0]
            assert re.match(rf"pavfmt ([A-Z]|\S*[./]|({'|'.join(commands)})\b)", words), f"{page.name}: {words}"
            assert set(re.findall(r"--[a-z]+", words)) <= options, f"{page.name}: {words}"
            assert set(re.findall(r"pavfmt help (\w+)", words)) <= pages, f"{page.name}: {words}"


def test_help_prints_the_page_of_a_job(capsys):
    from pavfmt.cli import main

    for asked, told in ((["help", "check"], "ready to publish"), (["export", "--help"], ".fcpxml"), (["help"], "pavfmt compare"), (["help", "nothing"], "pavfmt compare")):
        main(asked)
        assert told in capsys.readouterr().out


def test_the_page_about_the_timeline_names_the_version_that_is_written():
    from pavfmt.pack import SCHEMA

    assert f'{{"version": {SCHEMA},' in (ROOT / "skills/watch-video/references/timeline.md").read_text("utf-8")
