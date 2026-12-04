# Expressive Avatars

Expressive Avatars helps educators turn a lesson prompt into a short avatar video. You describe three steps on a blackboard. A BERT model reads the prompt, pulls out the pointing and the blackboard, and writes a short spoken script you can edit. The script is then rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar, on the Avatar IV engine. There is no footage upload and no personal avatar to train. Each step is a separate green-screen plate, and the plates share one speech cap of about 10 seconds. After the renders finish, a local hand tracker finds the fingertip and draws that step's line beside it, then keys the avatar onto the blackboard. The pointing hand stays close to the chest. The avatar does not walk, write, demonstrate, or read an equation.

HeyGen bills each render by the second. Three plates cost about the same as one video of the same total length. There is no watermarked test mode.

## Requirements

- Python 3.10 or newer
- A HeyGen API key with pay-as-you-go credits. App plans do not pay for API renders.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `HEYGEN_API_KEY`. The sample avatar and voice are already filled in.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The page has two steps:

1. **Refine the prompt.** Describe the lesson and the actions you want. BERT tokenizes the text, scores actions and objects, and writes a spoken script. The first run downloads `bert-base-uncased`.
2. **Generate the video.** Edit the script and submit. The page starts one green-screen plate per step, polls until they finish, places each line beside the fingertip, and plays the joined file from `outputs/`. The first composite downloads a small hand-tracking model into `.cache/`.

## Command line

The same steps are available without the web page. Review files default to `outputs/review.json`.

```bash
python scripts/refine_prompt.py --prompt "Point to step 1 on the blackboard: momentum is mass times velocity. Then point to step 2: force changes momentum. Then point to step 3: the cradle keeps moving."
python scripts/create_video.py
```

`create_video.py` prints the script and asks for confirmation before submitting. Pass `--yes` to submit from a non-interactive shell, or `--script` to replace the spoken text.

## Scene integration (background prototype)

This prototype makes the board, text, and props look like part of the same scene as the avatar. The first version drew one flat green board with the default font, keyed the avatar with ffmpeg's `chromakey` (green fringe on the edges), and could put text behind the avatar. The scene module replaces that composite.

| Piece | File | What it does |
| --- | --- | --- |
| Scene director | `scene/director.py` | One Claude call plans each step: a title, up to three short lines, and up to two props. Without a key it falls back to offline rules. |
| Plan validation | `scene/plan.py` | Keeps only allowed prop kinds, short text, and clamped numbers. The prompt filter also runs on the model's text. |
| Props | `scene/props.py` | Newton's cradle (it swings), wrench, ball, textbook, and a chalk vector arrow, all drawn in code. |
| Board | `scene/board.py` | Slate board, wooden frame, chalk tray, and chalk-style text that writes itself on. |
| Keying | `scene/keying.py` | Green matte, edge unmixing, spill removal, shadow, and edge light. |
| Layout | `scene/layout.py` | Finds where the avatar stands, then places text and props in free space. |
| Compositor | `scene/render.py` | Streams frames between ffmpeg and numpy, then joins the steps. |

Setup: copy `.env.example` to `.env`. Replace the placeholders `HEYGEN_API_KEY`, `HEYGEN_AVATAR_ID`, `HEYGEN_VOICE_ID`, and `ANTHROPIC_API_KEY` with your own values. Any value that still starts with `your-` is ignored, and the avatar falls back to the sample Dante look. The placeholder in `.env.example` is ignored. Set `SCENE_INTEGRATION=0` to go back to the original composite.

Try it with no HeyGen credits. The demo draws a stand-in avatar on a green screen:

```bash
python scripts/scene_demo.py --seconds 3
```

It writes `outputs/scene_demo/lesson_scene.mp4`, a `stills.png` contact sheet, the scene plan, and `quality.json`. To test on real HeyGen plates (saved from one paid run), pass them in step order: `python scripts/scene_demo.py --plate outputs/<id1>.mp4 outputs/<id2>.mp4 outputs/<id3>.mp4`. Real renders return the same quality report: layout overlap, edge spill, and a flag when a plate has no green background or the avatar was not found.

Known limits: the pointer line only appears when there is room between the text and the hand. Props sit beside the avatar and do not attach to the hand. A green shirt would be keyed out. Compositing takes about 20 seconds per 3-second step at 1080p.

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `HEYGEN_API_KEY` | API key from HeyGen Developers |
| `HEYGEN_AVATAR_ID` | Photo avatar look. Default Dante Office 1 |
| `HEYGEN_VOICE_ID` | That look's default voice |
| `HEYGEN_ENGINE` | `avatar_iv`. Each scene points at one line on the blackboard |
| `HEYGEN_MAX_SECONDS` | Speech cap before the API call. Default `10` |
| `HEYGEN_BACKGROUND` | Unused by the lesson render. The background is a generated blackboard image |
| `HEYGEN_ASPECT_RATIO` | `16:9`, `9:16`, `1:1`, `4:5`, `5:4`, or `auto` |
| `HEYGEN_RESOLUTION` | `720p` or `1080p`. Default `1080p` |
| `BERT_MODEL` | Hugging Face checkpoint. Default `bert-base-uncased` |
| `BERT_DEVICE` | `cpu`, `cuda`, or `mps` |
| `ANTHROPIC_API_KEY` | Your key for the scene director. Optional |
| `ANTHROPIC_MODEL` | Model for the scene director. Default `claude-sonnet-5-5` |
| `SCENE_INTEGRATION` | `0` turns the scene module off |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest discover -s tests
```
