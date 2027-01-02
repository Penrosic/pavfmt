"""Reader test: does an AI that gets our pack answer questions about the video better than one that gets the usual material?

    uv run python evals/ask.py SET OUT --how pack --packs PACKS --command claude
    uv run python evals/ask.py SET OUT --how frames --command claude

SET holds clips/, truth/ and questions/. One fresh reader answers every question of one clip, in one of these conditions:
    nothing     no material at all, to measure what can be guessed
    frames      one picture a second, nothing else
    transcript  two pictures a second and the spoken words
    agent       the video itself, with ffmpeg and ffprobe, and the questions known from the start
    notes       text only: what an agent with ffmpeg wrote about the video before any question was known
    brief       text only: the pack's brief
    glance      the pack's brief and its sheets of frames, nothing to run
    pack        the pavfmt pack and the pavfmt command
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import av
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from terminal import NOT_RUN  # noqa: E402

ASK = """You are given material made from one video{sound}. {material}

Answer the questions below about the video. Look at as much of the material as you need. If the material does not let you
know, give your best answer anyway and set "sure" to false. If the thing asked about is not in the video, answer "none".

{questions}

Reply with only a JSON object: {{"q1": {{"answer": "...", "sure": true}}, ...}}. For a number give only the number, in the
unit asked for. For a list of times give only the numbers, separated by spaces. For words that are to be written out give only
these words, without labels or numbers before them. For a multiple choice question give only the letter."""

STUDY = """The video is {box}/video.mp4. You may run ffmpeg and ffprobe and open pictures. Write only inside {box}.

Study it, picture and sound, and write an account so complete and exact that someone who never sees or hears the video can
answer any question about it: every shot and join, movement, words on screen and spoken, music, sound effects, silence, exact
times in seconds, and how sound and picture line up. Reply with only the account."""

MATERIAL = {
    "nothing": "You are not shown any of it.",
    "frames": "The folder {box} holds one picture per second, named by time in seconds.",
    "transcript": "The folder {box} holds two pictures per second, named by time in seconds, and words.txt, the timed transcript.",
    "agent": "The video is {box}/video.mp4. You may run ffmpeg and ffprobe and open pictures. Write only inside {box}.",
    "notes": "All you get is this account of it, written by someone who studied it:\n\n{how}",
    "brief": "All you get is this account of it, measured by a tool:\n\n{how}",
    "glance": "You get this account of it, measured by a tool, and pictures of it in {box}/sheets. Open all of them in one step.\n\n{how}",
    "pack": "The folder {box} was made from the video by a tool. {how}",
}
TOOLS = {
    "nothing": [],
    "frames": ["Read", "Glob"],
    "transcript": ["Read", "Glob"],
    "agent": ["Read", "Glob", "Write"],
    "notes": [],
    "brief": [],
    "glance": ["Read", "Glob"],
    "pack": ["Read", "Glob"],
}
PROGRAMS = {"agent": ["ffmpeg", "ffprobe"], "pack": ["pavfmt"]}
TERMINAL = Path(__file__).with_name("terminal.py")

MADE = {"brief.md", "timeline.json", "frames.npz", "sheets", "stills", "sound", "parts"}  # what a fresh pack holds


def pictures(video: Path, box: Path, rate: float) -> None:
    with av.open(str(video)) as f:
        due = 0.0
        for frame in f.decode(video=0):
            if frame.time >= due - 1e-6:
                image: Image.Image = frame.to_image()
                image.thumbnail((1568, 1568))
                image.save(box / f"{due:07.2f}.jpg", quality=90)
                due += 1 / rate


def prepare(how: str, clip: str, data: Path, packs: Path | None, box: Path) -> str:
    video = next((data / "clips").glob(clip + ".*"))
    if how == "nothing":
        pass
    elif how == "frames":
        pictures(video, box, 1)
    elif how == "transcript":
        pictures(video, box, 2)
        truth = json.loads((data / "truth" / f"{clip}.json").read_text("utf-8"))
        words = [e for e in truth["events"] if e["kind"] == "word"]
        (box / "words.txt").write_text(
            "\n".join(f"{e['start'] / 1000:.2f} {e['data']['text']}" for e in words) or "(no speech)", "utf-8"
        )
    elif how in ("agent", "notes"):
        shutil.copy(video, box / "video.mp4")
    elif how in ("brief", "glance"):
        pack = packs / f"{video.name}.pavfmt"
        if how == "glance":
            shutil.copytree(pack / "sheets", box / "sheets")
        text = (pack / "brief.md").read_text("utf-8")
        for kind in ("stills",) if how == "glance" else ("sheets", "stills"):  # not there to be opened
            text = re.sub(rf"^- {kind}/.*\n", "", text, flags=re.M)
        return MATERIAL[how].format(box=box, how=text)
    else:
        name = f"{video.name}.pavfmt"
        (box / name).mkdir()
        for part in (packs / name).iterdir():  # only what pavfmt writes: a scorer may have left the answers beside it
            if part.name in MADE:
                (shutil.copytree if part.is_dir() else shutil.copy)(part, box / name / part.name)
        shutil.copy(video, box / video.name)
        shutil.copy(Path(__file__).parents[1] / "skills" / "watch-video" / "SKILL.md", box / "HOW-TO-READ.md")
        return MATERIAL[how].format(box=box / name, how=f"Open {box}/HOW-TO-READ.md and {box / name}/brief.md with Read, in one step, before anything else.")
    return MATERIAL[how].format(box=box, how="{how}")


ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def spelled(text: str) -> str:
    """Small numbers and signs in words, and no "um": 17% and seventeen percent are the same answer."""
    say = lambda n: ONES[n] if n < 20 else TENS[n // 10 - 2] + (f" {ONES[n % 10]}" if n % 10 else "")
    text = re.sub(r"(?<![\d.,])\d{1,2}(?![\d.,]*\d)", lambda m: say(int(m[0])), text.lower().replace("%", " percent").replace("&", " and "))
    return re.sub(r"\b(u+m+|u+h+|e+r+m*)\b", " ", text)


def right(check: dict, said: str) -> bool:
    """`times`: every one listed within `tol` and nothing extra. `words`: at most `errors` of the words wrong."""
    said = (" ".join(map(str, said)) if isinstance(said, list) else str(said)).strip().lower()
    if check["type"] == "times":
        heard = sorted(float(n) for n in re.findall(r"\d+(?:\.\d+)?", said))
        return len(heard) == len(check["values"]) and all(
            abs(a - b) <= check["tol"] + 1e-9 for a, b in zip(heard, sorted(check["values"]))
        )
    if check["type"] == "words":
        # Chinese and Japanese have no spaces: there every character counts as a word
        want, got = (re.findall(r"[\u3040-\u9fff]|[^\W\u3040-\u9fff]+", re.sub(r"[^\w\s]", "", spelled(t))) for t in (check["value"], said))
        same = sum(m.size for m in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
        return max(len(want), len(got)) - same <= check["errors"] * len(want)
    if check["type"] == "number":
        found = re.search(r"-?\d+(?:\.\d+)?", said.replace(",", ""))
        return bool(found) and abs(float(found.group()) - check["value"]) <= check["tol"] + 1e-9
    if check["type"] == "choice":
        return said.strip("().\"' ")[:1] == check["value"].lower()
    found = lambda pattern: re.search(pattern, said, re.I)
    return all(map(found, check.get("must", []))) and not any(map(found, check.get("never", [])))


def stranded(commands: list[dict]) -> bool:
    """A line was refused and none ran after it: the reader answered without the commands it asked for."""
    last = max((n for n, c in enumerate(commands) if c["failed"] and NOT_RUN in c["told"]), default=None)
    return last is not None and all(c["failed"] for c in commands[last:])


def ask(command: str, model: str, effort: str, how: str, prompt: str, box: Path, env: dict | None = None) -> dict:
    call = [shutil.which(command) or command, "-p", "--model", model, "--effort", effort, "--output-format", "stream-json", "--verbose"]
    call += ["--strict-mcp-config", "--no-session-persistence", "--setting-sources", "project", "--add-dir", str(box)]
    call += ["--permission-mode", "dontAsk"]  # what is not allowed below is refused, and nothing else decides
    # Reading is allowed only inside the box: the answers are on the same disk.
    inside = f"(//{box.as_posix().replace(':', '', 1)}/**)"
    allowed = [t + inside for t in TOOLS[how]]
    call += ["--tools=" + ",".join(TOOLS[how])]
    if how in PROGRAMS:
        allowed.append("mcp__box__terminal")
        call += ["--mcp-config", json.dumps({"mcpServers": {"box": {"command": sys.executable, "args": [str(TERMINAL), str(box), *PROGRAMS[how]]}}})]
        prompt = f"Programs such as {PROGRAMS[how][0]} run with the tool mcp__box__terminal.\n\n{prompt}"
    call += ["--allowedTools=" + ",".join(allowed)] if allowed else []
    start = time.time()
    done = subprocess.run(call, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=box, timeout=1500, env=env)
    lines = [json.loads(row) for row in done.stdout.splitlines() if row.startswith("{")]
    reply = next((row for row in reversed(lines) if row.get("type") == "result"), None)  # an earlier one may only say that it waits
    if not reply:
        raise RuntimeError(f"reader failed: {done.stdout[-500:]} {done.stderr[-500:]}")
    if how in PROGRAMS and not any(m["status"] == "connected" for row in lines for m in row.get("mcp_servers", [])):
        raise RuntimeError("reader failed: it had no terminal")
    parts = [part for row in lines if row.get("type") in ("assistant", "user") for part in row["message"]["content"] if isinstance(part, dict)]
    steps = [
        f"{part['name']} {json.dumps(part['input'])[:4000]}"
        for part in parts
        if part["type"] == "tool_use"
    ]
    told = {part["tool_use_id"]: part for part in parts if part["type"] == "tool_result"}
    commands = [
        {"line": part["input"].get("command", ""), "told": json.dumps(back.get("content"), ensure_ascii=False), "failed": bool(back.get("is_error"))}
        for part in parts
        if part["type"] == "tool_use" and part["name"] == "mcp__box__terminal"
        for back in [told.get(part["id"], {"is_error": True})]
    ]
    ends = [row["usage"] for row in lines if row.get("type") == "result"]  # one each time it went on after a command that ran beside it
    use = {k: sum(u[k] for u in ends) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    return {
        "text": reply.get("result") or "",
        "seconds": round(time.time() - start),
        "turns": sum(row["num_turns"] for row in lines if row.get("type") == "result"),
        "tokens_in": use["input_tokens"] + use["cache_creation_input_tokens"],
        "tokens_reread": use["cache_read_input_tokens"],
        "tokens_out": use["output_tokens"],
        "dollars": round(reply["total_cost_usd"], 3),
        "steps": steps,
        "refused": [f"{d.get('tool_name')} {json.dumps(d.get('tool_input'))[:600]}" for d in reply.get("permission_denials", [])] + [c["line"] for c in commands if NOT_RUN in c["told"]],
        "commands": commands,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--how", choices=list(MATERIAL), required=True)
    p.add_argument("--packs", type=Path)
    p.add_argument("--clips", nargs="*")
    p.add_argument("--command", default="claude")
    p.add_argument("--model", default="claude-opus-5-6")
    p.add_argument("--effort", default="medium")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    clips = a.clips or sorted(f.stem for f in (a.data / "questions").glob("*.json"))
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda clip: test(clip, a), clips):
            print(line, flush=True)
    report(a.out)


def test(clip: str, a: argparse.Namespace) -> str:
    target = a.out / f"{clip}.{a.how}.json"
    if target.exists():
        return f"{clip} {a.how}: done before"
    questions = json.loads((a.data / "questions" / f"{clip}.json").read_text("utf-8"))["questions"]
    listed = "\n".join(
        f"{q['id']}. {q['question']}" + "".join(f"\n   {k}) {v}" for k, v in q["check"].get("options", {}).items())
        for q in questions
    )
    with tempfile.TemporaryDirectory(prefix="reader-", ignore_cleanup_errors=True) as tmp:  # a command that still runs may hold a file
        box = Path(tmp)
        material = prepare(a.how, clip, a.data, a.packs, box)
        spent = {}
        if a.how == "notes":
            spent = ask(a.command, a.model, a.effort, "agent", STUDY.format(box=box), box)
            material = material.replace("{how}", spent["text"])
        sound = ", pictures only" if a.how == "frames" else ""
        prompt = ASK.format(sound=sound, material=material, questions=listed)
        reply = ask(a.command, a.model, a.effort, a.how, prompt, box, getattr(a, "env", None))
        reply = {k: spent.get(k, type(v)()) + v if k != "text" else v for k, v in reply.items()}
        reply["account"] = spent.get("text", "")
    found = re.search(r"\{.*\}", reply.pop("text"), re.S)
    answers = json.loads(found.group()) if found else {}
    for q in questions:
        said = answers.get(q["id"], {})
        said = said if isinstance(said, dict) else {"answer": said}
        q["said"], q["sure"] = said.get("answer"), said.get("sure")
        q["right"] = right(q["check"], q["said"] if q["said"] is not None else "")
    if not reply["tokens_in"] or not answers:  # a limit cut it off: that is no wrong answer, it is none
        return f"{clip} {a.how}: EMPTY, {reply['tokens_in']} tokens, not kept"
    if stranded(reply["commands"]):
        return f"{clip} {a.how}: GAVE UP after a refusal, not kept: {reply['refused'][-1]}"
    target.write_text(json.dumps({"clip": clip, "how": a.how, **reply, "questions": questions}, indent=1), "utf-8")
    score = sum(q["right"] for q in questions)
    return f"{clip} {a.how}: {score}/{len(questions)} right, {reply['seconds']} s, {reply['tokens_in']} tokens"


def report(out: Path) -> None:
    rows: dict[str, list[dict]] = {}
    for f in sorted(out.glob("*.*.json")):
        row = json.loads(f.read_text("utf-8"))
        rows.setdefault(row["how"], []).append(row)
    print("\ncondition    clips  right        right and sure  sure but wrong  tokens in  seconds  dollars")
    for how, group in rows.items():
        qs = [q for r in group for q in r["questions"]]
        n = len(group)
        good = sum(q["right"] for q in qs)
        bluff = sum(bool(q["sure"]) and not q["right"] for q in qs)
        knows = sum(bool(q["sure"]) and q["right"] for q in qs)
        mean = {k: sum(r[k] for r in group) / n for k in ("tokens_in", "seconds", "dollars")}
        print(
            f"{how:12} {n:5}  {good:3}/{len(qs):3} {good / len(qs):4.0%}  {knows / len(qs):14.0%}  {bluff / len(qs):14.0%}"
            f"  {mean['tokens_in']:9.0f}  {mean['seconds']:7.0f}  {mean['dollars']:7.2f}"
        )
    skills = sorted({q["skill"] for g in rows.values() for r in g for q in r["questions"]})
    print("\nskill".ljust(20) + "".join(h.rjust(12) for h in rows))
    for skill in skills:
        cells = []
        for group in rows.values():
            hits = [q["right"] for r in group for q in r["questions"] if q["skill"] == skill]
            cells.append(f"{sum(hits)}/{len(hits)}".rjust(12))
        print(skill.ljust(19) + "".join(cells))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
