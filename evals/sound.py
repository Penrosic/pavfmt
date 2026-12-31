"""Sound for the test clips: offline speech with word times, a small synthesiser, and effects measured from their own samples."""

import json
import re
import subprocess
import sys
from functools import lru_cache
from hashlib import sha1

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

RATE = 48000
VOICES = {
    "david": ("Microsoft David Desktop", "en-US"),
    "zira": ("Microsoft Zira Desktop", "en-US"),
    "hazel": ("Microsoft Hazel Desktop", "en-GB"),
}
FILLERS = {"um", "uh", "er", "erm", "hmm"}

# The voices are 16 kHz. At any other output rate Windows reports word times on the wrong scale.
SPEAK = """
$job = [Console]::In.ReadToEnd() | ConvertFrom-Json
Add-Type -ReferencedAssemblies System.Speech -TypeDefinition @'
using System; using System.Speech.Synthesis; using System.Speech.AudioFormat;
public static class Voice { public static void Say(string name, string ssml, string wav) {
  using (var s = new SpeechSynthesizer()) {
    s.SelectVoice(name);
    s.SetOutputToWaveFile(wav, new SpeechAudioFormatInfo(16000, AudioBitsPerSample.Sixteen, AudioChannel.Mono));
    s.SpeakProgress += (o, e) => Console.WriteLine((long)e.AudioPosition.TotalMilliseconds + " " + e.Text);
    s.SpeakSsml(ssml);
  } } }
'@
[Voice]::Say($job.name, $job.ssml, $job.wav)
"""


def t(ms):
    return np.arange(round(ms * RATE / 1000)) / RATE


def band(x, low=None, high=None, order=2):
    kind, edge = ("band", (low, high)) if low and high else ("high", low) if low else ("low", high)
    return sosfilt(butter(order, edge, kind, fs=RATE, output="sos"), x)


def speak(voice, text, cache):
    """Mono speech at 48 kHz and its words as (text, start ms, end ms). `text` may hold SSML tags."""
    if sys.platform.startswith("linux"):
        import flite

        return flite.speak(voice, text)

    name, language = VOICES[voice]
    ssml = f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='{language}'>{text}</speak>"
    cache.mkdir(parents=True, exist_ok=True)
    wav = cache / f"{sha1((voice + ssml).encode()).hexdigest()[:16]}.wav"
    marks = wav.with_suffix(".txt")
    if not marks.exists():
        job = json.dumps({"name": name, "ssml": ssml, "wav": str(wav)})
        command = ["powershell", "-NoProfile", "-Command", SPEAK]
        done = subprocess.run(command, input=job, capture_output=True, text=True, check=True)
        if not done.stdout.strip():
            raise RuntimeError(done.stderr)
        marks.write_text(done.stdout, encoding="utf-8")
    rate, x = wavfile.read(wav)
    x = resample_poly(x / 32768, RATE, rate)
    rows = [line.split(" ", 1) for line in marks.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts = [float(r[0]) for r in rows] + [len(x) * 1000 / RATE]
    words = []
    for (_, word), start, after in zip(rows, starts, starts[1:]):
        loud = np.flatnonzero(np.abs(x[round(start * 48) : round(after * 48)]) > 0.01)
        words.append((re.sub(r"[^\w' -]", "", word), start + loud[0] / 48, start + loud[-1] / 48))
    return x, words


def whoosh(ms, rng):
    s, out = t(ms), np.zeros(round(ms * 48))
    noise = rng.standard_normal(len(s))
    for i, centre in enumerate(np.geomspace(400, 5000, 8)):
        out += band(noise, centre * 0.75, centre * 1.3) * np.exp(-(((s / s[-1]) - 0.3 - 0.05 * i) ** 2) / 0.02)
    return out * np.sin(np.pi * s / s[-1]) ** 2


def riser(ms, rng):
    p = t(ms) / (ms / 1000)
    tone = np.sin(2 * np.pi * np.cumsum(180 * 8**p) / RATE)
    return (0.5 * tone + 0.35 * band(rng.standard_normal(len(p)), 1500)) * p**2.2 * np.minimum(1, (1 - p) * ms / 8)


def impact(ms, rng):
    s = t(ms)
    boom = np.sin(2 * np.pi * np.cumsum(38 + 90 * np.exp(-s * 18)) / RATE) * np.exp(-s * 4.5)
    return boom + 0.5 * band(rng.standard_normal(len(s)), high=3000) * np.exp(-s * 25)


def click(ms, rng):
    s = t(ms)
    return (np.sin(2 * np.pi * 2600 * s) + 0.6 * rng.standard_normal(len(s))) * np.exp(-s * 450)


def pop(ms, rng):
    s = t(ms)
    sweep = np.sin(2 * np.pi * np.cumsum(320 + 900 * s / s[-1]) / RATE)
    return sweep * np.sin(np.pi * np.minimum(1, s * 90) / 2) * np.exp(-s * 38)


def glitch(ms, rng):
    def grain(i):
        return np.sign(np.sin(2 * np.pi * rng.uniform(300, 4000) * t(22))) * (i == 0 or rng.random() < 0.75)

    return np.concatenate([grain(i) for i in range(round(ms / 22))])


def bell(ms, rng):
    s = t(ms)
    partials = [(1, 1, 3), (2.0, 0.6, 4), (2.76, 0.5, 5), (5.4, 0.3, 9), (8.9, 0.15, 14)]
    return sum(a * np.sin(2 * np.pi * 880 * r * s) * np.exp(-s * d) for r, a, d in partials)


EFFECTS = {
    "whoosh": (whoosh, 450),
    "riser": (riser, 1600),
    "impact": (impact, 900),
    "click": (click, 25),
    "pop": (pop, 110),
    "glitch": (glitch, 260),
    "tone": (bell, 1300),
}


def effect(shape, ms, rng):
    """The sound at peak 1, then its onset, peak and end in ms: where it passes 36 dB below its peak, and its loudest 10 ms."""
    make, length = EFFECTS[shape]
    x = make(ms or length, rng)
    x = x / np.abs(x).max()
    loud = np.flatnonzero(np.abs(x) > 10 ** (-36 / 20))
    power = np.convolve(x**2, np.ones(480) / 480, "same")
    return x, loud[0] / 48, float(power.argmax()) / 48, loud[-1] / 48


NOTES = {n: i for i, n in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}
CHORDS = {"major": [(0, 4, 7), (7, 11, 14), (9, 12, 16), (5, 9, 12)], "minor": [(0, 3, 7), (8, 12, 15), (3, 7, 10), (10, 14, 17)]}
# What plays in each kind of section.
PARTS = {
    "intro": "pad hat",
    "steady": "kick snare hat bass pad",
    "build": "roll pad",
    "drop": "kick snare hat bass pad lead open",
    "break": "pad lead",
    "outro": "pad hat kick",
}
LOUDNESS = {"drop": 1.0, "steady": 0.7, "build": 0.6, "break": 0.5, "intro": 0.4, "outro": 0.4}


def hz(pitch):
    return 440 * 2 ** ((pitch - 69) / 12)


@lru_cache(maxsize=512)
def note(part, pitch, ms):
    s, rng = t(ms), np.random.default_rng(pitch)
    fade = np.minimum(1, (s[-1] - s) * 60)
    if part == "kick":
        return np.sin(2 * np.pi * np.cumsum(48 + 110 * np.exp(-s * 35)) / RATE) * np.exp(-s * 9) * fade
    if part == "snare":
        return (0.6 * band(rng.standard_normal(len(s)), 1200) + 0.5 * np.sin(2 * np.pi * 190 * s)) * np.exp(-s * 18)
    if part == "hat":
        return 0.35 * band(rng.standard_normal(len(s)), 7000) * np.exp(-s * 70)
    if part == "open":
        return 0.3 * band(rng.standard_normal(len(s)), 6000) * np.exp(-s * 12)
    saw = sum(2 * ((hz(pitch) * d * s) % 1) - 1 for d in (0.997, 1.003))
    if part == "bass":
        return 0.45 * band(saw, high=500) * np.exp(-s * 2) * np.minimum(1, s * 200) * fade
    if part == "pad":
        return 0.12 * band(saw, high=1800) * np.minimum(1, s * 12) * fade
    return 0.16 * band(saw, high=4000) * np.exp(-s * 7) * np.minimum(1, s * 300)


def music(plan, key):
    """Stereo music from [(label, bars, bpm)]. Returns samples, beats as (ms, is_down, bar), sections as (label, start, end, bpm)."""
    root, mode = key.split()
    root = 48 + NOTES[root]
    beats, sections, clock, bar = [], [], 0.0, 0
    for label, bars, bpm in plan:
        beat = 60000 / bpm
        sections.append((label, clock, clock + 4 * bars * beat, bpm))
        beats += [(clock + i * beat, i % 4 == 0, bar + i // 4 + 1) for i in range(4 * bars)]
        clock, bar = clock + 4 * bars * beat, bar + bars
    out = np.zeros((round(clock * 48) + RATE, 2))

    def add(sample, at, gain, pan=0.0):
        i = round(at * 48)
        out[i : i + len(sample)] += sample[: len(out) - i, None] * gain * [min(1, 1 - pan), min(1, 1 + pan)]

    for label, start, end, bpm in sections:
        parts, beat, loud = PARTS[label].split(), 60000 / bpm, LOUDNESS[label]
        count = round((end - start) / beat)
        for i in range(count):
            at, chord = start + i * beat, CHORDS[mode][i // 4 % 4]
            if "kick" in parts:
                add(note("kick", 0, 300), at, loud)
            if "snare" in parts and i % 2:
                add(note("snare", 1, 220), at, 0.6 * loud)
            for half in (0, 0.5):
                if "hat" in parts:
                    add(note("hat", 2, 80), at + half * beat, loud, 0.3)
                if "bass" in parts:
                    add(note("bass", root - 12 + chord[0], round(beat * 0.48)), at + half * beat, loud)
            if "open" in parts:
                add(note("open", 3, 250), at + beat / 2, loud, -0.3)
            if "roll" in parts:
                steps = 2 if i < count / 2 else 4
                for k in range(steps):
                    add(note("snare", 1, 220), at + k * beat / steps, loud * (0.2 + 0.6 * i / count))
            if "pad" in parts and i % 4 == 0:
                for tone, pan in zip(chord, (-0.4, 0, 0.4)):
                    add(note("pad", root + tone, round(4 * beat)), at, loud, pan)
            if "lead" in parts:
                for k in range(4):
                    add(note("lead", root + 12 + chord[(i + k) % 3], round(beat / 3)), at + k * beat / 4, loud, 0.2)
    return out[: round(clock * 48)], beats, sections
