# Expressive Avatars

Expressive Avatars helps educators turn a lesson idea into a short avatar video. Claude helps at each step: it expands a topic into a lesson description, suggests up to three things to point at on the blackboard, then writes the spoken line and delivery cue for each step and plans the board text and props. You can edit everything before it is rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar, on the Avatar IV engine. There is no footage upload and no personal avatar to train. The lesson is rendered as **one continuous green-screen take** (set `CONTINUOUS_TAKE=0` for the old per-step plates). A shared timeline drives board write-ons, pointing, and props. After the plate finishes, a local hand tracker follows the fingertip over time, and the compositor keys the avatar onto a persistent blackboard. The avatar does not walk, write with chalk, demonstrate, or read an equation from symbols.

HeyGen bills each render by the second. There is no watermarked test mode. Use **Free draft preview** on the review step for a pose-driven synthetic stand-in that spends no credits.

## Requirements

- Python 3.10 or newer
- A HeyGen API key with pay-as-you-go credits. App plans do not pay for API renders.

## Railway demo

A mobile-friendly public demo (prompt → sample lesson video, no HeyGen/Replicate calls) deploys from this repo:

```bash
# local preview
pip install -r requirements-demo.txt
python scripts/serve_demo.py
```

On Railway: connect the repo, use the included `Procfile` / `railway.toml` (Nixpacks installs `requirements-demo.txt`). Health check: `/health`.

## Full local app

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `HEYGEN_API_KEY` and `ANTHROPIC_API_KEY`. The sample avatar and voice are already filled in.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). A sidebar tracks four steps, and each one unlocks when the one before it is done:

1. **Describe.** Write the lesson, or write a topic and click "Help me write it" (`POST /api/describe`, one Claude call) to expand it into a full description.
2. **Plan the board.** Write up to three lines such as `Step 1: p = m x v — Point to the formula.`, or click "Suggest steps" (`POST /api/suggest-actions`, one Claude call). This step is optional.
3. **Review.** "Build my lesson" (`POST /api/refine`, one Claude call) turns the description and planned steps into up to three steps: the spoken line, a short delivery cue (expression and pacing, added after the fixed pointing gesture), a board title and lines, and props. Edit the board and the spoken lines, and set the video length. A meter shows when the speech runs past it.
4. **Create.** The page sends the edited steps and board to `POST /api/generate`, which starts one green-screen plate per step, polls until they finish, places each line beside the fingertip, and plays the joined file from `outputs/`. The first composite downloads a small hand-tracking model into `.cache/`.

Without an Anthropic key, steps 1 and 2 ask the user to write the text themselves, and step 3 falls back to offline rules: it splits the planned steps (or the description) on "step N" marks and chooses props from keywords.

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
| Scene director | `scene/director.py` | Claude writing help (`describe`, `suggest_actions`), then one call that splits the lesson into steps and plans each one: the spoken line, a delivery cue, a title, up to three short board lines, and up to two props. Without a key the plan falls back to offline rules. |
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

Known limits: props sit beside the avatar and do not attach to the hand. A green shirt would be keyed out. Compositing takes about 20 seconds per 3-second step at 1080p.

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `HEYGEN_API_KEY` | API key from HeyGen Developers |
| `HEYGEN_AVATAR_ID` | Photo avatar look. Default Dante Office 1 |
| `HEYGEN_VOICE_ID` | That look's default voice |
| `HEYGEN_ENGINE` | `avatar_iv`. Each scene points at one line on the blackboard |
| `HEYGEN_MAX_SECONDS` | Speech cap before the API call. Default `45` |
| `HEYGEN_EXPRESSIVENESS` | `low`, `medium`, or `high`. Default `medium` |
| `HEYGEN_AVATAR_KIND` | `photo` (still) or `video` (video-trained look) |
| `CONTINUOUS_TAKE` | `1` = one plate for the whole lesson. `0` = one plate per step |
| `HEYGEN_BACKGROUND` | Unused by the lesson render. The background is a generated blackboard image |
| `HEYGEN_ASPECT_RATIO` | `16:9`, `9:16`, `1:1`, `4:5`, `5:4`, or `auto` |
| `HEYGEN_RESOLUTION` | `720p` or `1080p`. Default `1080p` |
| `ANTHROPIC_API_KEY` | Your key for the prompt refine and scene director. Without it, offline rules are used |
| `ANTHROPIC_MODEL` | Model for the prompt refine and scene director. Default `claude-sonnet-5-5` |
| `SCENE_INTEGRATION` | `0` turns the scene module off |
| `RENDERER` | `heygen` (default), `mimic` (RunPod MimicMotion), or `pose` (synthetic) |
| `RUNPOD_API_KEY` | RunPod API key when `RENDERER=mimic` |
| `RUNPOD_MIMIC_ENDPOINT_ID` | Serverless endpoint id for the MimicMotion worker |
| `MIMIC_APPEARANCE_IMAGE` | Reference photo path or URL for MimicMotion |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## MimicMotion pointing (RunPod)

HeyGen cannot aim arms at board lines. For aimed pointing, set `RENDERER=mimic` and deploy `workers/mimicmotion/` to RunPod Serverless. The local planner builds an OpenPose/DWPose track, exports a colored pose MP4, and the worker runs MimicMotion with your reference appearance image. See `workers/mimicmotion/README.md`.

## Quality eval and pose bakeoff

```bash
python scripts/eval.py --synthetic
python scripts/bakeoff.py --backends synthetic --seconds 3
```

`scripts/eval.py` scores finished MP4s for A/V offset, hard cuts, lip-sync proxy, and pointing error. `scripts/bakeoff.py` compares pose-conditioned backends (synthetic stand-in by default; Mimic when RunPod is configured).

## Tests

```bash
python -m unittest discover -s tests
```
