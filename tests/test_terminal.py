"""The shell of a test reader: lines as agents write them, and what it does not run."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("ask_readers", Path(__file__).parents[1] / "evals/ask.py")
readers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readers)
terminal = sys.modules["terminal"]


@pytest.fixture
def say(tmp_path, monkeypatch):
    """Runs a line in a folder with a pack; `show` prints the words it gets and fails for "wrong"."""
    (tmp_path / "a.mp4.pavfmt/sheets").mkdir(parents=True)
    monkeypatch.setattr(terminal.shutil, "which", lambda name: name)
    plain = terminal.subprocess.run
    show = "import json, os, sys; print(json.dumps(sys.argv[1:], ensure_ascii=False), os.path.basename(os.getcwd())); sys.exit('wrong' in sys.argv)"
    monkeypatch.setattr(terminal.subprocess, "run", lambda call, **how: plain([sys.executable, "-X", "utf8", "-c", show, *call[1:]], **how))
    return lambda line: terminal.run(line, tmp_path.resolve(), ["show"])


def test_a_line_as_agents_write_it_runs_whole(say, tmp_path):
    told, failed = say(f'cd "{tmp_path}"; P=a.mp4.pavfmt; ls $P && show look $P 2.0-3.5 --every 2>&1\nshow ask ${{P}} "was heißt \'größer; kleiner\'?" 2>/dev/null')
    assert not failed and terminal.NOT_RUN not in told
    assert told.splitlines() == ["sheets/", f'["look", "a.mp4.pavfmt", "2.0-3.5", "--every"] {tmp_path.name}', f'["ask", "a.mp4.pavfmt", "was heißt \'größer; kleiner\'?"] {tmp_path.name}']


def test_only_the_backslashes_of_a_path_turn(say):
    told = say(r"""show a.mp4.pavfmt\sheets -vf "select=eq(n\,3)" 'C\:/x' 'b\n'""")[0]
    assert json.loads(told[: told.rindex("]") + 1]) == ["a.mp4.pavfmt/sheets", "-vf", r"select=eq(n\,3)", r"C\:/x", "b/n"]


def test_a_step_that_fails_ends_only_what_hangs_on_it(say):
    assert say("show wrong && show a; show b")[0].count("[") == 2
    assert say("show wrong || show a")[0].count("[") == 2
    assert say("show wrong")[1] and not say("show wrong; show b")[1]


@pytest.mark.parametrize("line", ["which show", "ls ..", "cd ..", "ls C:/", "for f in a b", 'show "open'])
def test_what_is_not_run_is_said(say, line):
    told, failed = say(line)
    assert failed and told.startswith(terminal.NOT_RUN)


def test_one_word_that_is_not_there_does_not_stop_the_rest(say):
    told, failed = say("which show; show a | head -5; cd a.mp4.pavfmt; show b")
    assert not failed and told.startswith(terminal.NOT_RUN) and '["a"]' in told and told.endswith('["b"] a.mp4.pavfmt')


def test_a_reader_that_gives_up_after_a_refusal_is_not_counted():
    line = lambda told, failed: {"line": "", "told": told, "failed": failed}
    no, wrong, fine = line(terminal.NOT_RUN + "which", True), line("no such time", True), line("3 frames", False)
    assert readers.stranded([no]) and readers.stranded([fine, no, wrong])
    assert not readers.stranded([]) and not readers.stranded([no, fine]) and not readers.stranded([fine, wrong])
