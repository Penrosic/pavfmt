# Security

Please report it in private: [open a report](https://github.com/Penrosic/pavfmt/security/advisories/new). Only the maintainers see it. Do not write an issue about it.

Say what an attacker needs, what happens, and how to see it. A small made-up file that shows it helps most. Mends go into the newest version only.

## What counts

Videos and packs come from strangers. These must never happen:

- A video, its name, a pack, subtitles or a page makes pavfmt run a program, or read or write outside the places the user named.
- A command that pavfmt prints does something else when it is pasted, because of a name or a text in it.
- A page made by `report` or `build` runs code that came from the video or the pack.
- Words in a video appear in the brief as if pavfmt had said them, so that an AI could take them for orders.
- The MCP server gives an app more than the user allowed.
- Something of the user leaves the computer. pavfmt goes to the network for one thing only: to fetch its models from Hugging Face, at fixed revisions.

A wrong measurement is no security problem, but still a fault: please [open an issue](https://github.com/Penrosic/pavfmt/issues/new/choose).
