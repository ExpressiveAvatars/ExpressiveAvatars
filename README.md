# Expressive Avatars

Expressive Avatars helps educators turn a lesson idea into a short avatar video. The avatar stands in front of a chalk board and points at each step of the lesson while it explains it. The board, the text, and the props are drawn around the avatar so they look like part of one scene.

This is the final product. It combines the three prototypes:

| Prototype | Branch | What the final product takes from it |
| --- | --- | --- |
| Background integration | `main` (merged from `background-integration`) | The scene: slate board with a wooden frame, chalk text that writes itself on, code-drawn props, green-screen keying with shadow and edge light, and a quality report for every step. |
| Greater expressiveness | `yoojj-greater-expressiveness` | The avatar's movement: the right arm extends toward the board and sweeps from the top line to the middle to the bottom, at HeyGen's `high` expressiveness. Also the timestamped history of every review and lesson. |
| Frontier prompting | `prototypes/frontier-prompting` | The planning flow: describe the lesson, plan up to three pointing steps, then review a full video prompt with editable board text, narration, and motion. Ported from GPT-6 Luna to Claude, so one Anthropic key runs everything. |

The BERT pipeline from the MVP has been removed. Claude does the prompt work, so `torch` and `transformers` are no longer needed.

## How it works

1. **Video description.** Type a full description, or a short topic for Claude to expand.
2. **Blackboard pointing steps.** Type up to three steps (`Step 1: p = m x v — point at the formula`), or let Claude suggest them.
3. **Review the video prompt.** Claude writes a title, a director prompt, and a board line and narration for each step, kept within the speech cap (about 2 words per second). Each step gets the expressive pointing motion for its place on the board. Claude does not write the motion, because free-written motion drifted back to small gestures held at the chest. Every field can be edited. The scene director (one more Claude call) plans each step's board title, lines, and props, and the plan is shown before any HeyGen credits are spent.
4. **Generate.** Each step is rendered by HeyGen as its own green-screen plate (Dante photo avatar, Avatar IV). When the plates finish, a hand tracker finds the fingertip, the layout places the text just beyond the outstretched finger (or just above or below the arm when the reach leaves too little room), and the compositor keys the avatar onto the board and joins the steps.

The avatar does not walk, write, pick up objects, or read an equation symbol by symbol. Props sit on the board beside the avatar and do not attach to the hand.

HeyGen bills each render by the second. Three plates cost about the same as one video of the same total length. There is no watermarked test mode.

## Requirements

- Python 3.10 or newer
- `ffmpeg` and `ffprobe` on `PATH`
- A HeyGen API key with pay-as-you-go credits. App plans do not pay for API renders.
- An Anthropic API key for the Claude prompt stages and the scene director. Optional: without it you type the description and steps yourself, and offline rules plan the scene.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `HEYGEN_API_KEY` and `ANTHROPIC_API_KEY`. Any value that still starts with `your-` is ignored. The sample avatar and voice are used unless you set your own.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001) for the product overview and follow the link to `/studio` to step through the four stages. The first composite downloads a small hand-tracking model into `.cache/`. Finished lessons play from `outputs/`, and a timestamped copy of every review and lesson is kept in `outputs/history/`.

## Command line

```bash
python scripts/refine_prompt.py --prompt "The concept of momentum in physics" --expand
python scripts/create_video.py
```

`refine_prompt.py` runs the three stages and the scene director and writes `outputs/review.json`. Pass `--actions` to supply your own pointing steps and `--max-seconds` to change the speech cap. `create_video.py` prints the plan and asks before submitting. Pass `--yes` to submit from a non-interactive shell, `--script` to replace the spoken text, or `--no-scene` for the original single-board composite.

## Try the scene with no HeyGen credits

```bash
python scripts/scene_demo.py --seconds 3
```

The demo draws a stand-in avatar on a green screen that reaches toward the upper, middle, and lower board, like the motion prompts sent to HeyGen (`--pose raised` for the arm raised beside the head). It writes `outputs/scene_demo/lesson_scene.mp4`, a `stills.png` contact sheet, the scene plan, and `quality.json`. To test real HeyGen plates saved from a paid run, pass them in step order: `python scripts/scene_demo.py --plate outputs/<id1>.mp4 outputs/<id2>.mp4 outputs/<id3>.mp4`.

## Code map

| Piece | File | What it does |
| --- | --- | --- |
| Prompt stages | `frontier_prompt.py` | Three Claude calls that return JSON matching a schema, validated with pydantic and retried once if malformed. Offline stage 3 reads typed steps. |
| Script and motion | `scripting.py` | Word budget, step parsing, prompt filter, and the expressive pointing motions. |
| HeyGen | `heygen_client.py` | Green-screen plates at `high` expressiveness, polling, and downloads. |
| Scene director | `scene/director.py`, `scene/plan.py` | One Claude call plans titles, lines, and props. The plan is validated before anything is drawn. |
| Board and props | `scene/board.py`, `scene/props.py` | Slate board, chalk text, Newton's cradle, wrench, ball, textbook, vector arrow. |
| Keying | `scene/keying.py` | Green matte, edge unmixing, spill removal, shadow, and edge light. |
| Layout | `scene/layout.py` | Reads the avatar's silhouette row by row and places text beside the fingertip and props in free space. |
| Compositor | `scene/render.py` | Streams frames between ffmpeg and numpy, then joins the steps. |
| History | `archive.py` | Timestamped copies of reviews and lessons. |
| Web app | `web.py`, `templates/home.html`, `templates/index.html` | The product homepage at `/` and four-stage local studio at `/studio`. |

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `HEYGEN_API_KEY` | API key from HeyGen Developers |
| `HEYGEN_AVATAR_ID` | Photo avatar look. Default Dante Office 1 |
| `HEYGEN_VOICE_ID` | That look's default voice |
| `HEYGEN_ENGINE` | `avatar_iv` |
| `HEYGEN_MAX_SECONDS` | Default speech cap across all steps. Default `10` |
| `HEYGEN_ASPECT_RATIO` | `16:9`, `9:16`, `1:1`, `4:5`, `5:4`, or `auto` |
| `HEYGEN_RESOLUTION` | `720p` or `1080p`. Default `1080p` |
| `ANTHROPIC_API_KEY` | Claude key for the prompt stages and the scene director |
| `ANTHROPIC_MODEL` | Default `claude-sonnet-5-5` |
| `SCENE_INTEGRATION` | `0` turns the scene module off |
| `PORT` | Local server port. Default `5001` (5000 is taken by AirPlay Receiver on recent macOS) |
| `OUTPUT_DIR` | Reviews, plates, lessons, and history. Default `outputs` |

## Known limits

- The motion prompt asks HeyGen for a wide reach. How far Dante actually reaches varies by render, so the layout reads each plate rather than assuming a pose. Check `quality.json` or the warning shown after a render.
- Props sit beside the avatar and do not attach to the hand.
- A green shirt would be keyed out.
- Compositing takes about 20 seconds per 3-second step at 1080p.

## Tests

```bash
python -m unittest discover -s tests
```
