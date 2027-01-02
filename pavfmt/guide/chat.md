# For a chat that cannot run anything, or a program of your own

An AI in the browser or on a phone cannot start pavfmt, but it can read what pavfmt wrote. (An app on this computer can do more: `pavfmt help mcp`.)

1. `pavfmt VIDEO` makes the pack.
2. Tell the user to drag `PACK/brief.md` and all files of `PACK/sheets/` into the chat, in one go, and then to ask. Give both paths in full.
3. A long video: its brief is an overview. For a question about one stretch, also `PACK/parts/03.md` and the pictures it names.
4. The chat wants to see something closer: `pavfmt look VIDEO 0:12 --save FOLDER`, and the user drags that picture in.

If the chat does not take `brief.md`, the user pastes its text. Too many files at once: the brief first, then the sheets in order.

Say this to the user: the video itself stays here, but the words and frames in these files go to the company behind that chat.

## In a program of your own
Every model that takes text and pictures will do, from any maker. One message: the pictures, then the brief, then the question.

```python
import base64
from pathlib import Path
from openai import OpenAI

pack = Path("reel.mp4.pavfmt")
pictures = [{"type": "input_image", "detail": "original", "image_url": "data:image/webp;base64," + base64.b64encode(f.read_bytes()).decode()} for f in sorted(pack.glob("sheets/*.webp"))]
text = (pack / "brief.md").read_text("utf-8") + "\n\nWhat happens in this video?"
reply = OpenAI().responses.create(model="gpt-6.3-astra", input=[{"role": "user", "content": [*pictures, {"type": "input_text", "text": text}]}])
```

- Send the sheets in full size: made smaller, their small print is lost. The brief says beside each what it costs.
- Let the model look again by itself: `pavfmt help mcp` shows how. In a test with eight models of five makers each of them, small ones too, answered more questions right that way.
- A model that takes no pictures gets the brief alone, and a low reasoning effort: else it tries for a long time to work out what it cannot see.
