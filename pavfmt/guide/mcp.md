# pavfmt in an app without a shell

For a user who wants to ask Claude Desktop, the ChatGPT app, Cursor, VS Code, LM Studio or another AI app about videos.

1. `pavfmt mcp setup` prints the entry for the app's settings, with the right path on this computer, and where each app wants it. Put it there if you may, else show the user. Keep the servers that are in the file already.
2. The user quits the app and starts it again, then asks it: "What happens in reel.mp4 in my Downloads?"

Never run `pavfmt mcp` itself: the app does.

## What the app gets
A tool for each command: watch (for `pavfmt VIDEO`), at, look, listen and the others, open for the sheets and parts of a pack, help for these pages. Pictures come back as pictures. A file is named by its path, or only by its name when it lies on the Desktop or in Downloads, Videos or Documents.

A new video is measured in the background. Until it is done, each call answers after at most 45 seconds with how far it is, and the same call goes on from there. The measuring ends with the app; what is finished is kept.

## A program that calls a model itself
Put the brief in front of the question, and let the model look again by itself. The video is never uploaded: only the frames and the sound it asks for leave this computer.

**GPT-6.3 Astra** has a tool for that, `video_read`, which the program answers:

```python
import json, subprocess
from openai import OpenAI

def run(*line, given=None):
    return subprocess.run(["pavfmt", *line], input=given, capture_output=True, encoding="utf-8", check=True).stdout

client, video, question = OpenAI(), "reel.mp4", "When does she open the box?"
asks = {"model": "gpt-6.3-astra", "tools": [{"type": "video_read", "execution": "client"}]}
answer = client.responses.create(**asks, input=[{"role": "user", "content": [
    {"type": "input_video_reference", "execution": "client", "video_id": "clip"},
    {"type": "input_text", "text": run(video) + "\n\n" + question},
]}])
while any(item.type in ("video_read_call", "video_metadata_call") for item in answer.output):
    told = run("mcp", "video_read", video, given=json.dumps([item.model_dump() for item in answer.output]))
    answer = client.responses.create(**asks, previous_response_id=answer.id, input=json.loads(told))
print(answer.output_text)
```

It mostly asks for many tiny frames and then for a crop or the sound. When it gives no size, all frames of one answer together are kept to about 3,000 tokens, and only one or two come as large as they are.

Send the sheets along as pictures too: `pavfmt help chat` shows that line. Most questions are answered by then.

**Gemini, Claude, and models behind a chat API** get the same as a function of your own. `pavfmt mcp video_read --for=gemini` (or `claude`, `chat`) prints it for the list of tools. When the model calls it, `pavfmt mcp video_read VIDEO --for=gemini` takes the arguments of the call as JSON on standard input and prints the content of the result: `result` for Gemini, `content` of a `tool_result` for Claude, `content` of a tool message for the rest. Only Gemini takes the sound too.

Tried for real: GPT, and two open models behind a chat API, which take pictures in a tool message. The forms for Gemini and Claude follow what their makers write and were not tried.

## When it does not work
- The app says that the server failed: compare the path in the app's file with what `pavfmt mcp setup` prints, then read the app's log. Claude Desktop writes `mcp-server-pavfmt.log` in `%APPDATA%\Claude\logs` or `~/Library/Logs/Claude`.
- The app runs in a browser or on a phone: it cannot start programs on this computer, so it cannot use pavfmt.
