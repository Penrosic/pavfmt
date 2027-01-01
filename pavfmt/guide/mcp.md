# pavfmt in an app without a shell

For a user who wants to ask Claude Desktop, the ChatGPT app, Cursor, VS Code, LM Studio or another AI app about videos.

1. `pavfmt mcp setup` prints the entry for the app's settings, with the right path on this computer, and where each app wants it. Put it there if you may, else show the user. Keep the servers that are in the file already.
2. The user quits the app and starts it again, then asks it: "What happens in reel.mp4 in my Downloads?"

Never run `pavfmt mcp` itself: the app does.

## What the app gets
A tool for each command: watch (for `pavfmt VIDEO`), at, look, listen and the others, open for the sheets and parts of a pack, help for these pages. Pictures come back as pictures. A file is named by its path, or only by its name when it lies on the Desktop or in Downloads, Videos or Documents.

A new video is measured in the background. Until it is done, each call answers after at most 45 seconds with how far it is, and the same call goes on from there. The measuring ends with the app; what is finished is kept.

## When it does not work
- The app says that the server failed: compare the path in the app's file with what `pavfmt mcp setup` prints, then read the app's log. Claude Desktop writes `mcp-server-pavfmt.log` in `%APPDATA%\Claude\logs` or `~/Library/Logs/Claude`.
- The app runs in a browser or on a phone: it cannot start programs on this computer, so it cannot use pavfmt.
