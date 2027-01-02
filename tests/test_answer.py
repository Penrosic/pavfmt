import base64
import io
import json
import wave

import cv2
import numpy as np
import pytest
from test_pack import FPS, SIZE, video  # noqa: F401  (a fixture)

from pavfmt.answer import answer
from pavfmt.cli import main


def call(**more) -> dict:
    return {"type": "video_read_call", "id": "vrc_1", "call_id": "call_1", "execution": "client", "status": "completed", "video_id": "clip", "start_seconds": 0.5, "end_seconds": 1.5, "modalities": ["frames", "audio"], "frames": {"fps": 4, "size": {"width": 60, "height": 80}}, "compression": 0.05} | more


def image(frame: dict) -> np.ndarray:
    head, _, data = frame["image_url"].partition(",")
    assert head == "data:image/jpeg;base64"
    return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def test_a_read_gives_the_frames_on_screen_at_their_times_and_the_sound(video):  # noqa: F811
    told = json.loads(answer(video, json.dumps(call())))
    assert {k: told[k] for k in ("type", "call_id", "execution", "status")} == {"type": "video_read_call_output", "call_id": "call_1", "execution": "client", "status": "completed"}
    frames = told["output"]["frames"]
    assert [f["timestamp_seconds"] for f in frames] == [0.5, 0.75, 1.0, 1.25]  # the end does not belong to it
    assert [image(f).shape for f in frames] == [(80, 60, 3)] * 4
    assert [int(image(f)[70, 50, 2] > 130) for f in frames] == [0, 0, 1, 1]  # blue from the very frame of the cut
    with wave.open(io.BytesIO(base64.b64decode(told["output"]["audio"]["audio_url"].partition(",")[2]))) as sound:
        samples = np.frombuffer(sound.readframes(sound.getnframes()), "<i2")
        assert sound.getnframes() == sound.getframerate() and told["output"]["audio"]["start_seconds"] == 0.5
    quiet, loud = np.split(np.abs(samples.astype(int)), 2)
    assert quiet[:-200].max() < 300 < 5000 < loud[200:].max()


def test_a_crop_is_cut_out_of_the_original_before_it_is_made_small(video):  # noqa: F811
    bar = call(start_seconds=2.5, end_seconds=2.6, modalities=["frames"], frames={"fps": 1, "size": {"width": 40, "height": 20}, "crop": {"x": 40, "y": 240, "width": 100, "height": 40}})
    told = json.loads(answer(video, json.dumps(bar)))["output"]
    assert "audio" not in told and image(told["frames"][0]).min() > 200


def test_no_frame_is_told_before_the_start_or_twice(video):  # noqa: F811
    for start, fps in ((0.427083333333, 23.976), (0.1, 30), (1.0000004, 60)):
        ends = start + 1.2
        times = [f["timestamp_seconds"] for f in json.loads(answer(video, json.dumps(call(modalities=["frames"], start_seconds=start, end_seconds=ends, frames={"fps": fps, "size": {"width": 32, "height": 32}}))))["output"]["frames"]]
        assert start <= times[0] < start + 2e-6 and times[-1] <= ends and all(a < b for a, b in zip(times, times[1:])) and len(times) == int(np.ceil(1.2 * fps - 1e-6))


def test_frames_without_a_size_stay_small_and_a_crop_keeps_its_own(video):  # noqa: F811
    size = lambda **more: [image(f).shape[1::-1] for f in json.loads(answer(video, json.dumps(call(modalities=["frames"], start_seconds=0, end_seconds=3, **more))))["output"]["frames"]]
    many = size(frames={"fps": 25})
    assert len(many) == 75 and len(many) * -(-many[0][0] // 32) * -(-many[0][1] // 32) * 1.2 <= 3000 and abs(many[0][0] / many[0][1] - SIZE[0] / SIZE[1]) < 0.06
    assert size(frames={"fps": 0.5}) == [SIZE] * 2
    assert size(frames={"fps": 0.5, "crop": {"x": 40, "y": 100, "width": 100, "height": 40}}) == [(100, 40)] * 2
    from pavfmt.answer import fitting

    assert fitting(1080, 1920, 116)[1] < 200 and fitting(4, 4, 9999) == (4, 4)


def test_what_the_video_is_and_every_call_of_a_response(video, capsys, tmp_path):  # noqa: F811
    asked = [{"type": "reasoning"}, {"type": "video_metadata_call", "call_id": "m", "video_id": "clip"}, call(call_id="r", modalities=["audio"])]
    (tmp_path / "asked.json").write_text(json.dumps(asked), "utf-8")
    main(["mcp", "video_read", str(video), str(tmp_path / "asked.json")])
    about, heard = json.loads(capsys.readouterr().out)
    assert about["output"] == {"duration_seconds": 3.0, "width": SIZE[0], "height": SIZE[1], "source_fps": FPS, "has_audio": True}
    assert (heard["call_id"], list(heard["output"])) == ("r", ["audio"])


@pytest.mark.parametrize("more, says", [({"start_seconds": 9, "end_seconds": 10}, "3.000 seconds long"), ({"frames": {"fps": 1e6, "size": {"width": 999, "height": 999}}}, "too large"), ({"frames": {"fps": 1, "size": {"width": 0, "height": 9}}}, "no size"), ({"modalities": None}, "understood"), ({"start_seconds": "now"}, "understood")])
def test_what_cannot_be_read_is_said_to_the_ai(video, more, says):  # noqa: F811
    told = json.loads(answer(video, json.dumps(call(**more))))
    assert told["status"] == "completed" and says in told["output"]


@pytest.mark.parametrize("maker, picture", [("gemini", lambda b: b["data"]), ("claude", lambda b: b["source"]["data"]), ("chat", lambda b: b["image_url"]["url"].partition(",")[2])])
def test_other_models_get_the_same_as_a_function(video, maker, picture, capsys, tmp_path):  # noqa: F811
    main(["mcp", "video_read", f"--for={maker}"])
    offered = json.loads(capsys.readouterr().out)
    schema = offered.get("input_schema") or offered.get("parameters") or offered["function"]["parameters"]
    (tmp_path / "a.json").write_text(json.dumps({k: v for k, v in call().items() if k in schema["properties"]}), "utf-8")
    main(["mcp", "video_read", str(video), str(tmp_path / "a.json"), f"--for={maker}"])
    told = json.loads(capsys.readouterr().out)
    assert [b["text"] for b in told[:8:2]] == ["0.5 s", "0.75 s", "1 s", "1.25 s"] and told[1]["type"].startswith("image")
    assert base64.b64decode(picture(told[1]))[:2] == b"\xff\xd8" and (told[-1]["type"] == "audio") == (maker == "gemini")
    with pytest.raises(SystemExit, match="--for=gemini"):
        main(["mcp", "video_read", str(video), "--for=abacus"])


def test_what_is_no_call_is_said_to_the_program(video):  # noqa: F811
    for wrong in ("", "[1]", '"watch"'):
        with pytest.raises(SystemExit, match="as JSON"):
            answer(video, wrong)
