"""The shell of a test reader: an MCP server with one tool. It runs the programs named, one after the other, and says what it does not run.

    python evals/terminal.py FOLDER PROGRAM...

A rule such as `Bash(pavfmt:*)` refuses all of `cd x; P=a.mp4; pavfmt look $P 3`, and a reader then answers without having run anything.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

NOT_RUN = "NOT RUN: "  # ask.py looks for it
MOST = 30_000  # characters, as in the shell of an agent


def parts(line: str) -> list[tuple[str, list[str]]]:
    """[(what joins it to the one before, its words)]"""
    line = re.sub(r"\d?>\s*/dev/null|2>&1", "", line.replace("\\\n", " ")).replace("\n", " ; ")
    line = re.sub(r"\\(?=\w)", "/", line)  # a path of Windows; an escaped comma or quote stays
    lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|<>")
    lexer.whitespace_split, lexer.commenters = True, ""
    found: list[tuple[str, list[str]]] = [(";", [])]
    for word in lexer:
        if word and set(word) <= set(";&|<>"):
            found.append((word, []))
        else:
            found[-1][1].append(word)
    return [p for p in found if p[1] and not p[1][0].startswith("#")]


def run(line: str, box: Path, programs: list[str]) -> tuple[str, bool]:
    """What it prints, and whether nothing in it worked."""
    told, names, here, good, worked = [], {}, box, True, False
    try:
        todo = parts(line)
    except ValueError as problem:
        return f"{NOT_RUN}{problem}", True
    for join, words in todo:
        words = [re.sub(r"\$\{?(\w+)\}?", lambda m: names.get(m[1], m[0]), w) for w in words]
        while words and (given := re.fullmatch(r"(\w+)=(.*)", words[0])):
            names[given[1]], words = given[2], words[1:]
        if not words or join == "&&" and not good or join == "||" and good:
            continue
        program, *args = words
        inside = [at for a in args if not a.startswith("-") and ((at := (here / a).resolve()) == box or box in at.parents) and at.exists()]
        good = True
        if join == "|":
            told.append(f"(There is no {program} here: all of it stands above.)")
        elif join not in (";", "&&", "||"):
            good = bool(told.append(f"{NOT_RUN}{join} is not there. What a program prints is shown to you."))
        elif program in programs:
            done = subprocess.run([shutil.which(program) or program, *args], cwd=here, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            told += [done.stdout.strip(), done.stderr.strip()[-3000:]]
            good = not done.returncode
        elif program == "echo":
            told.append(" ".join(args))
        elif program == "ls" and (inside or all(a.startswith("-") for a in args)):
            for at in inside or [here]:
                told.append("\n".join(p.name + "/" * p.is_dir() for p in (sorted(at.iterdir()) if at.is_dir() else [at])))
        elif program == "cd" and inside and inside[0].is_dir():
            here = inside[0]
        else:
            why = f"only what lies in {box} can be opened" if program in ("ls", "cd") else f"{program} is not there. The programs here are {', '.join(programs)} and ls; pictures and files are opened with Read"
            good = bool(told.append(f"{NOT_RUN}{why}."))
        worked |= good and program not in ("cd", "echo") and join != "|"
    text = "\n".join(filter(None, told)) or "(nothing printed)"
    return text if len(text) <= MOST else f"{text[:MOST]}\n(cut off: {len(text) - MOST} more characters)", bool(told) and not worked


def main(box: Path, programs: list[str]) -> None:
    tool = {
        "name": "terminal",
        "description": f"Runs a command line in the folder {box} and returns what it prints. The programs here are {', '.join(programs)} and ls. `;`, `&&`, `cd` and `P=name` with `$P` work; no pipes, no loops. Every call begins in that folder.",
        "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    }
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    for row in sys.stdin:
        call = json.loads(row)
        if "id" not in call:
            continue
        if call["method"] == "initialize":
            result = {"protocolVersion": call["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "box", "version": "1"}}
        elif call["method"] == "tools/call":
            text, failed = run(call["params"]["arguments"].get("command", ""), box, programs)
            result = {"content": [{"type": "text", "text": text}], "isError": failed}
        else:
            result = {"tools": [tool]} if call["method"] == "tools/list" else {}
        print(json.dumps({"jsonrpc": "2.0", "id": call["id"], "result": result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2:])
