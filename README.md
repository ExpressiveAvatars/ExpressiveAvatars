# Expressive Avatars

Expressive Avatars helps educators turn a lesson idea into a short avatar video. Claude helps at each step: it expands a topic into a lesson description, suggests up to three things to point at on the blackboard, then writes the spoken line and delivery cue for each step and plans the board text and props. You can edit everything before it is rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

Turn a lesson idea into a short avatar video you can review and edit. Claude expands the topic, plans blackboard steps, and writes each spoken line, delivery cue, board text, and prop. HeyGen renders one continuous take onto a persistent blackboard, with pointing, write-on text, and a free credit-free preview.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar. Copying `.env.example` selects the Avatar V engine (`HEYGEN_ENGINE=avatar_v`). There is no footage upload and no personal avatar to train. The lesson is rendered as **one continuous green-screen take** (set `CONTINUOUS_TAKE=0` for the old per-step plates). A shared timeline drives board write-ons, pointing, and props. After the plate finishes, a local hand tracker follows the fingertip over time, and the compositor keys the avatar onto a persistent blackboard. The avatar does not walk, write with chalk, demonstrate, or read an equation from symbols.

HeyGen bills each render by the second. There is no watermarked test mode. Use **Free draft preview** on the review step for a pose-driven synthetic stand-in that spends no credits.

## Product Roadmap

[Product roadmap document](https://drive.google.com/file/d/1FT-962Nd-kBtpw70XgGdXyIVEr-TyTTs/view)

## Requirements

- Python 3.10 or newer
- ffmpeg and ffprobe on `PATH` (scene demo, quality eval, and the compositor)
- A HeyGen API key with pay-as-you-go credits. App plans do not pay for API renders. The public demo and the free draft preview do not need one.

## Live demo

A mobile-friendly public demo (prompt → sample lesson video, no API keys) is deployed on Railway:

**[https://expressiveavatars-production.up.railway.app/](https://expressiveavatars-production.up.railway.app/)**

<p align="center">
  <a href="https://expressiveavatars-production.up.railway.app/">
    <img src="assets/qrcode.png" alt="QR code for the Expressive Avatars demo" width="180">
  </a>
  <br>
  <sub>Scan to open the demo on a phone.</sub>
</p>

On Railway: connect the repo. Nixpacks creates a venv, installs `requirements-demo.txt`, and starts gunicorn via `Procfile` / `railway.toml`. Health check: `/health`.

### Run the full product locally

The lesson studio is the full product. It plans the lesson, then renders it.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `HEYGEN_API_KEY` and `ANTHROPIC_API_KEY`. Leave `HEYGEN_AVATAR_ID` and `HEYGEN_VOICE_ID` as the `your-` placeholders. Those are ignored, and the sample Dante look and voice are used.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). This process binds only to `127.0.0.1`, so port 5000 still works on macOS while AirPlay Receiver is using that port on other interfaces.

Describe, Plan the board, Review, and Create are covered in [Run locally](#run-locally).

## Screenshots

### Web

<p>
  <img src="assets/web1.png" alt="Landing page: turn a lesson idea into a chalkboard avatar video" width="49%">
  <img src="assets/web2.png" alt="What the product does, and the four steps from idea to finished lesson" width="49%">
</p>
<p>
  <img src="assets/web3.png" alt="Lesson Studio step 1: write or expand the video description" width="49%">
  <img src="assets/web4.png" alt="Lesson Studio step 3: review board text, narration, and the motion prompt" width="49%">
</p>
<p>
  <img src="assets/web5.png" alt="Finished lesson: Dante pointing at a Newton's cradle beside chalk text" width="70%">
</p>

### Mobile

<p>
  <img src="assets/mobile1.png" alt="Mobile landing page" width="18%">
  <img src="assets/mobile2.png" alt="Mobile view of the four-step workflow" width="18%">
  <img src="assets/mobile3.png" alt="Mobile lesson description step" width="18%">
  <img src="assets/mobile4.png" alt="Mobile review of the video generation prompt" width="18%">
  <img src="assets/mobile5.png" alt="Mobile finished lesson with Newton's cradle on the board" width="18%">
</p>

## Architecture

The lesson studio is a local Flask app. The browser collects a lesson, the server asks Claude for a plan (or uses offline rules), HeyGen renders a green-screen avatar, and a local compositor keys that plate onto a blackboard. The public Railway app is a smaller Flask app that plays one sample video and does not call those APIs.

### Technologies

| Layer | Choice |
| --- | --- |
| Language | Python 3.10 or newer. Railway uses Python 3.11 (`runtime.txt`, `nixpacks.toml`) |
| Web server | Flask. The dev server locally, gunicorn on Railway |
| Frontend | One HTML file per app, with CSS and JavaScript in that file. No Node build and no frontend framework |
| Planning | Anthropic Messages API, default model `claude-sonnet-5-5`, called with `requests` |
| Avatar | HeyGen video API v3 |
| Picture | Pillow, NumPy, a MediaPipe hand landmarker, ffmpeg, and ffprobe |
| Config | `python-dotenv` loads `.env` |

`requirements.txt` is the studio. `requirements-demo.txt` is Flask, gunicorn, and python-dotenv only.

### Frontend

Flask renders both pages from `expressive_avatars/templates/`.

- **Lesson studio** (`index.html`, started by `scripts/serve.py`). A sticky sidebar and four stages. The page uses `fetch` for the studio JSON API and polls until the MP4 is ready. Styles use a CSS grid and system serif fonts.
- **Public demo** (`demo.html`, started by `scripts/serve_demo.py`). One prompt field and a video player, laid out for a phone (including safe-area insets). It posts the prompt, polls for about four seconds, then plays the sample file. Display fonts load from Google Fonts.

### Backend

`expressive_avatars/web.py` is the studio. `expressive_avatars/demo.py` is the public demo.

Studio path:

1. `SceneDirector` (`expressive_avatars/scene/director.py`) calls Claude. Without a key, or if that call fails on refine, offline rules in `scripting.py` and `scene/plan.py` build the plan.
2. `POST /api/generate` asks HeyGen for one green-screen plate when `CONTINUOUS_TAKE=1`.
3. `GET /api/videos/<id>` polls HeyGen, saves the plate under `outputs/`, then `scene/render.py` tracks the fingertip, keys out the green, and draws the board, text, and props.
4. **Free draft preview** and `RENDERER=pose` skip HeyGen. `pipeline.py` synthesizes speech, plans a pose, and composites a stand-in.

`scripts/refine_prompt.py` and `scripts/create_video.py` call the same planning and HeyGen code without the browser. `create_video.py` still submits one plate per step.

### Database

Lesson state is files on disk. There is no database server.

| Path | Contents |
| --- | --- |
| `outputs/review.json` | Latest lesson plan |
| `outputs/jobs/<id>.json` | Render job state |
| `outputs/<id>.mp4` | Finished lesson |
| `outputs/cache/<hash>.mp4` | Cached render for the same script, avatar, scene, and resolution |
| `.cache/hand_landmarker.task` | MediaPipe hand model, downloaded on the first composite |

`OUTPUT_DIR` changes the `outputs/` location. Demo jobs live in a dictionary inside the process and are dropped when it exits. The sample video shipped with the demo is `expressive_avatars/static/demo/lesson.mp4`.

### APIs

**Lesson studio** (`scripts/serve.py`, bound to `127.0.0.1`):

| Method | Path | Role |
| --- | --- | --- |
| `GET` | `/` | Studio page |
| `GET` | `/api/config` | Avatar, engine, and limits for the page |
| `POST` | `/api/describe` | Expand a topic. One Claude call. `503` when writing help is unavailable |
| `POST` | `/api/suggest-actions` | Up to three board lines. One Claude call. `503` when writing help is unavailable |
| `POST` | `/api/refine` | Lesson plan. Claude, or offline rules |
| `POST` | `/api/draft` | Free pose preview. No HeyGen call |
| `POST` | `/api/generate` | Start a HeyGen plate, or a pose render when `RENDERER=pose` |
| `GET` | `/api/videos/<id>` | Poll the job, download the plate, composite, and return a local URL |
| `GET` | `/downloads/<id>.mp4` | Finished file from `outputs/` |

**Public demo** (`scripts/serve_demo.py`):

| Method | Path | Role |
| --- | --- | --- |
| `GET` | `/` | Demo page |
| `GET` | `/health` | `{"ok": true}` plus whether the sample video is on disk |
| `POST` | `/api/demo/generate` | Accept a prompt of 3–800 characters and start an in-memory job |
| `GET` | `/api/demo/status/<id>` | Progress, then the sample video URL |
| `GET` | `/demo-video` | The sample MP4 |

**External services**

| Service | Call | Used for |
| --- | --- | --- |
| Anthropic | `POST https://api.anthropic.com/v1/messages` | Describe, suggest, and refine. Optional |
| HeyGen | `POST /v3/videos`, `GET /v3/videos/{id}` | Green-screen avatar plates. The finished MP4 is downloaded from HeyGen's presigned URL |
| ElevenLabs | `POST /v1/text-to-speech/{voice}` | Speech for the pose pipeline when `ELEVENLABS_API_KEY` is set. Otherwise the draft uses a silent track |
| Sync Labs | `POST /v2/generate` | Optional lip-sync on the pose pipeline when `SYNC_LABS_API_KEY` is set |

`HeyGenClient` can also upload a blackboard with `POST /v3/assets` and submit a multi-scene studio video. The Create button uses the green-screen plate, then composites locally.

### Deployment

Railway serves the demo app, not the lesson studio. Nixpacks (`nixpacks.toml`) installs Python 3.11, creates `/opt/venv`, and installs `requirements-demo.txt`. `railway.toml` and `Procfile` start gunicorn on `0.0.0.0:$PORT` with 2 workers, 4 threads, and a 60-second timeout:

```text
expressive_avatars.demo:create_demo_app()
```

The health check is `GET /health` with a 30-second timeout. The restart policy is on failure. Railway does not need HeyGen or Anthropic keys. The sample video is in the repo.

Run the studio yourself with `scripts/serve.py`. That process needs `requirements.txt`, ffmpeg, and the keys in `.env`.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `HEYGEN_API_KEY` and `ANTHROPIC_API_KEY`. Leave `HEYGEN_AVATAR_ID` and `HEYGEN_VOICE_ID` as the `your-` placeholders. Those are ignored, and the sample Dante look and voice are used.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). A sidebar tracks four steps. Describe comes first. After the lesson is built, Review and Create both open.

1. **Describe.** Write the lesson, or write a topic and click "Help me write it" (`POST /api/describe`, one Claude call) to expand it into a full description. "Continue" moves on.
2. **Plan the board.** Write up to three lines such as `Step 1: p = m x v — Point to the formula.`, or click "Suggest steps" (`POST /api/suggest-actions`, one Claude call). Leaving the box empty is fine. "Build my lesson" (`POST /api/refine`, one Claude call) turns the description and planned steps into up to three steps: the spoken line, a short delivery cue (expression and pacing, added after the fixed pointing gesture), a board title and lines, and props.
3. **Review.** Edit the board and the spoken lines, and set the video length. A meter shows when the speech runs past it. "Rebuild from my plan" runs the same refine call again. **Free draft preview** (`POST /api/draft`) builds a pose-driven stand-in and spends no HeyGen credits.
4. **Create.** "Create video" sends the edited steps and board to `POST /api/generate`. With `CONTINUOUS_TAKE=1` (set in `.env.example`) this starts one green-screen take for the whole lesson, polls until it finishes, places each line beside the fingertip, and plays the file from `outputs/`. Set `CONTINUOUS_TAKE=0` for one plate per step. The first composite downloads a small hand-tracking model into `.cache/`.

Without an Anthropic key, steps 1 and 2 ask the user to write the text themselves, and step 3 falls back to offline rules: it splits the planned steps (or the description) on "step N" marks and chooses props from keywords.

## Command line

The same steps are available without the web page. Review files default to `outputs/review.json`.

```bash
python scripts/refine_prompt.py --prompt "Point to step 1 on the blackboard: momentum is mass times velocity. Then point to step 2: force changes momentum. Then point to step 3: the cradle keeps moving."
python scripts/create_video.py
```

`create_video.py` prints the script and asks for confirmation before submitting. Pass `--yes` to submit from a non-interactive shell, or `--script` to replace the spoken text. Unlike the web app, this script submits one HeyGen plate per lesson step and ignores `CONTINUOUS_TAKE`.

## Scene integration (background prototype)

This prototype makes the board, text, and props look like part of the same scene as the avatar. The first version drew one flat green board with the default font, keyed the avatar with ffmpeg's `chromakey` (green fringe on the edges), and could put text behind the avatar. The scene module replaces that composite.

| Piece | File | What it does |
| --- | --- | --- |
| Scene director | `expressive_avatars/scene/director.py` | Claude writing help (`describe`, `suggest_actions`), then one call that splits the lesson into steps and plans each one: the spoken line, a delivery cue, a title, up to three short board lines, and up to two props. Without a key the plan falls back to offline rules. |
| Plan validation | `expressive_avatars/scene/plan.py` | Keeps only allowed prop kinds, short text, and clamped numbers. The prompt filter also runs on the model's text. |
| Props | `expressive_avatars/scene/props.py` | Newton's cradle (it swings), wrench, ball, textbook, and a chalk vector arrow, all drawn in code. |
| Board | `expressive_avatars/scene/board.py` | Slate board, wooden frame, chalk tray, and chalk-style text that writes itself on. |
| Keying | `expressive_avatars/scene/keying.py` | Green matte, edge unmixing, spill removal, shadow, and edge light. |
| Layout | `expressive_avatars/scene/layout.py` | Finds where the avatar stands, then places text and props in free space. |
| Compositor | `expressive_avatars/scene/render.py` | Streams frames between ffmpeg and numpy, then joins the steps. |

Setup: copy `.env.example` to `.env`. Replace the placeholders `HEYGEN_API_KEY`, `HEYGEN_AVATAR_ID`, `HEYGEN_VOICE_ID`, and `ANTHROPIC_API_KEY` with your own values. Any value that still starts with `your-` is ignored, and the avatar falls back to the sample Dante look. The placeholder in `.env.example` is ignored. Set `SCENE_INTEGRATION=0` to go back to the original composite.

Try it with no HeyGen credits. The demo draws a stand-in avatar on a green screen:

```bash
python scripts/scene_demo.py --seconds 3
```

It writes `outputs/scene_demo/lesson_scene.mp4`, a `stills.png` contact sheet, the scene plan, and `quality.json`. To test on real HeyGen plates (saved from one paid run), pass them in step order: `python scripts/scene_demo.py --plate outputs/<id1>.mp4 outputs/<id2>.mp4 outputs/<id3>.mp4`. Real renders return the same quality report: layout overlap, edge spill, and a flag when a plate has no green background or the avatar was not found.

Known limits: props sit beside the avatar and do not attach to the hand. A green shirt would be keyed out. Compositing takes about 30 seconds per 3-second step at 1080p.

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `HEYGEN_API_KEY` | API key from HeyGen Developers |
| `HEYGEN_AVATAR_ID` | Photo avatar look. Default Dante Office 1 |
| `HEYGEN_VOICE_ID` | That look's default voice |
| `HEYGEN_ENGINE` | `avatar_iv` when unset, or `avatar_v` (higher fidelity; Dante supports it). `.env.example` sets `avatar_v` |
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
| `RENDERER` | `heygen` (default) or `pose` (synthetic draft, no credits) |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Quality eval

```bash
python scripts/eval.py --synthetic
```

`scripts/eval.py` scores finished MP4s for A/V offset, hard cuts, lip-sync proxy, and pointing error. It exits with status 2 when any video is flagged. The synthetic stand-ins have no real mouth, so `--synthetic` flags them on the lip-sync proxy and exits 2. That is the score, not a crash.

## Tests

```bash
python -m unittest discover -s tests
```
