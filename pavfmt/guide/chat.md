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

- Send the sheets in full size: made smaller, their small print is lost. One costs about 3,000 tokens, a brief about 2,500.
- Let the model look closer: give it `at`, `look`, `listen`, `find` and `open` of `pavfmt mcp` as its tools. That brings more right answers than any other step, small models included. A server that takes only text as the answer of a tool gets the pictures in a message after it.
- A model that takes no pictures gets the brief alone. Tell it so: "You cannot see the video. Who and what is to be seen is not in this text." Else it guesses at length.
