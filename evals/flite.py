"""Linux test voices. Read phoneme boundaries from the utterance that produced the samples."""

import ctypes as c
import re
from functools import cache
from xml.etree import ElementTree

import numpy as np
from scipy.signal import resample_poly


class Wave(c.Structure):
    _fields_ = [("type", c.c_char_p), ("rate", c.c_int), ("count", c.c_int), ("channels", c.c_int), ("samples", c.POINTER(c.c_short))]


@cache
def engine(voice):
    name = "cmu_us_" + {"david": "rms", "zira": "slt", "hazel": "awb"}[voice]
    try:
        lib = c.CDLL("libflite.so.1", mode=c.RTLD_GLOBAL)
        lib.flite_init()
        for part in ("usenglish", "cmulex"):
            c.CDLL(f"libflite_{part}.so.1", mode=c.RTLD_GLOBAL)
        register = getattr(c.CDLL(f"libflite_{name}.so.1"), "register_" + name)
    except OSError as error:
        raise RuntimeError("Install libflite1 for the Linux test voices") from error
    ptr, text = c.c_void_p, c.c_char_p
    for func, result, *args in (
        (register, ptr, text),
        (lib.flite_synth_text, ptr, text, ptr),
        (lib.utt_wave, c.POINTER(Wave), ptr),
        (lib.utt_relation, ptr, ptr, text),
        (lib.relation_head, ptr, ptr),
        (lib.item_next, ptr, ptr),
        (lib.flite_ffeature_float, c.c_float, ptr, text),
        (lib.delete_utterance, None, ptr),
    ):
        func.restype, func.argtypes = result, args
    return lib, register(None)


def phrase(voice, text, speed):
    lib, speaker = engine(voice)
    utt = lib.flite_synth_text(text.encode(), speaker)
    if not utt:
        raise ValueError(f"Flite could not speak {text!r}")
    try:
        wave = lib.utt_wave(utt).contents
        rate = round(wave.rate * speed)
        x = resample_poly(np.ctypeslib.as_array(wave.samples, (wave.count,)) / 32768, 48000, rate)
        word = lib.relation_head(lib.utt_relation(utt, b"Word"))
        marks = []
        for token in re.findall(r"[\w']+", text):
            if not word:
                raise ValueError(f"Missing Flite word in {text!r}")
            start = lib.flite_ffeature_float(word, b"R:SylStructure.daughter1.daughter1.R:Segment.p.end")
            end = lib.flite_ffeature_float(word, b"R:SylStructure.daughtern.daughtern.end")
            a, b = (round(t * wave.rate * 48000 / rate) for t in (start, end))
            marks.append((token, a, b))
            word = lib.item_next(word)
        if word:
            raise ValueError(f"Unexpected Flite word in {text!r}")
        return x, marks
    finally:
        lib.delete_utterance(utt)


def speak(voice, text):
    root = ElementTree.fromstring(f"<line>{text}</line>")
    pieces, words = [], []

    def add(line, speed=1):
        if line and line.strip():
            x, marks = phrase(voice, line.strip(), speed)
            offset = sum(map(len, pieces))
            words.extend((w, (a + offset) / 48, (b + offset) / 48) for w, a, b in marks)
            pieces.append(x)

    add(root.text)
    for tag in root:
        if tag.tag == "break":
            pieces.append(np.zeros(int(tag.attrib["time"].removesuffix("ms")) * 48))
        elif tag.tag == "prosody":
            speed = {"fast": 1.3, "x-slow": 0.65, "x-high": 1.2, "x-low": 0.8}
            add(tag.text, speed[tag.get("rate") or tag.get("pitch")])
        else:
            raise ValueError(tag.tag)
        add(tag.tail)
    return np.concatenate(pieces), words
