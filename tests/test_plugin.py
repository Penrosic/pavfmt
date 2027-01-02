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
    for name in ("plugin.json", ".claude-plugin/plugin.json", "gemini-extension.json"):
        assert (read(name)["name"], read(name)["version"]) == ("pavfmt", VERSION)
    for name in (".claude-plugin/marketplace.json", ".agents/plugins/marketplace.json"):
        assert read(name)["name"] == "penrosic" and [p["name"] for p in read(name)["plugins"]] == ["pavfmt"]


def test_changelog_and_citation_speak_of_this_version():
    assert re.search(rf"^## \[{re.escape(VERSION)}\] - \d{{4}}-\d\d-\d\d$", (ROOT / "CHANGELOG.md").read_text("utf-8"), re.M)
    assert f"\nversion: {VERSION}\n" in (ROOT / "CITATION.cff").read_text("utf-8")


def test_every_line_that_installs_takes_this_version():
    for paper in ("README.md", "skills/watch-video/SKILL.md"):
        lines = re.findall(r"uv tool install (.+?/download/.+?\.whl)", (ROOT / paper).read_text("utf-8"))
        assert lines == [f"--python 3.14 https://github.com/Penrosic/pavfmt/releases/download/v{VERSION}/pavfmt-{VERSION}-py3-none-any.whl"], paper


def test_opencv_is_given_no_path():
    """On Windows it opens none with a letter outside ASCII, as in the name of many a user."""
    for file in (ROOT / "pavfmt").rglob("*.py"):
        assert not re.search(r"cv2\.(imread|imwrite|VideoCapture|VideoWriter)\b|cv2\.dnn\.read|cv2\.Face\w+\.create\((?!\"onnx\")", file.read_text("utf-8")), file.name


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
    skill = (ROOT / "skills/watch-video/SKILL.md").read_text("utf-8")
    assert pages == set(re.findall(rf"pavfmt (?:help )?({'|'.join(pages)})\b", skill))  # each has a row
    for page in [*(ROOT / "skills").rglob("*.md"), *GUIDE.glob("*.md")]:
        for command in re.findall(r"^    (pavfmt .+)|`(pavfmt [^`]+)`", page.read_text("utf-8"), re.M):
            words = "".join(command).split("   ")[0]
            assert re.match(rf"pavfmt ([A-Z]|\S*[./]|({'|'.join(commands | pages)})\b)", words), f"{page.name}: {words}"
            assert set(re.findall(r"--[a-z]+", words)) <= options, f"{page.name}: {words}"
            assert set(re.findall(r"pavfmt help (\w+)", words)) <= pages, f"{page.name}: {words}"


def test_every_model_is_named_with_its_licence():
    code = "\n".join(file.read_text("utf-8") for file in (ROOT / "pavfmt").glob("*.py"))
    models = {m.split("/")[1] for m in re.findall(r'"([\w.-]+/[\w.-]+)", (?:"[^"]+", )?"[0-9a-f]{40}"', code) if not m.endswith(".onnx")}
    assert len(models) >= 12
    for paper in ("README.md", "pavfmt/weights/NOTICE.md"):
        text = (ROOT / paper).read_text("utf-8")
        assert [m for m in sorted(models) if m not in text] == [] and "SwiftF0" in text, paper


def test_no_package_may_jump_to_a_version_nobody_tried():
    needs = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["dependencies"]
    assert all(re.search(r">=[\d.]+,<\d+", need) for need in needs), needs


def test_help_prints_the_page_of_a_job(capsys, monkeypatch):
    from pavfmt import cli

    monkeypatch.setattr(cli, "make", lambda video, *rest: f"the brief of {video}")
    cli.main(["breakdown", "reel.mp4"])  # a job that has no command of its own begins with the brief
    assert re.search("# Breaking(.|\n)*the brief of reel.mp4", capsys.readouterr().out)
    for asked, told in ((["help", "check"], "ready to publish"), (["export", "--help"], ".fcpxml"), (["help"], "pavfmt compare"), (["help", "nothing"], "pavfmt compare")):
        cli.main(asked)
        assert told in capsys.readouterr().out


def test_the_page_about_the_timeline_names_the_version_that_is_written():
    from pavfmt.pack import SCHEMA

    assert f'{{"version": {SCHEMA},' in (ROOT / "skills/watch-video/references/timeline.md").read_text("utf-8")
