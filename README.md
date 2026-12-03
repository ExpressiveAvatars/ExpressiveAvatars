# Expressive Avatars

Expressive Avatars helps educators turn a lesson prompt into a short avatar video. You describe three steps on a blackboard. A BERT model reads the prompt, pulls out the pointing and the blackboard, and writes a short spoken script you can edit. The script is then rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar, on the Avatar IV engine. There is no footage upload and no personal avatar to train. Each step is a separate green-screen plate, and the plates share one speech cap of about 10 seconds. After the renders finish, a local hand tracker finds the fingertip and draws that step's line beside it, then keys the avatar onto the blackboard. The pointing hand stays close to the chest. The avatar does not walk, demonstrate, or read an equation.

## Chalk writing (prototype)

On this branch the lesson is written on the board while the avatar teaches, instead of each line simply being there:

- **Hand-paced writing.** Each plate is tracked frame by frame. The line is written character by character, with chalk dust at the writing point, only while the avatar's hand is raised. It pauses when the hand drops and picks up when it rises again. If no hand is found, or it is up for under a second, the line is written at an even pace across the plate.
- **Placed beside the avatar.** A green-screen mask finds the avatar's body. The lines go in one column next to the body, on the side the hand points to, so the avatar never covers the text.
- **A board that fills up.** Earlier steps stay on the board. Text shrinks to fit when a lesson runs long.
- **Typeset equations.** Equations in a step (`p = mv`, `E = mc^2`, `F = m*a`, `KE = (1/2)*m*v^2`) are typeset as math on their own line, with powers, fractions and products, instead of plain text.

All of it happens after the HeyGen render, so it adds no render cost. Set `CHALK_WRITING=off` to get the MVP's static board back. The avatar's hand still makes a pointing gesture, not real writing strokes, so the text reads as written from where the avatar points.

To try it for free, without a HeyGen render:

```bash
python scripts/preview_chalk.py --demo
```

That builds stand-in green-screen plates (a gray figure whose hand rises and falls) and writes `outputs/chalk-preview.mp4`. To run it on plates you already downloaded, one per step:

```bash
python scripts/preview_chalk.py outputs/<plate-1>.mp4 outputs/<plate-2>.mp4 outputs/<plate-3>.mp4 --prompt "Point to step 1 on the blackboard: momentum is p = mv. Then point to step 2: ..."
```

HeyGen bills each render by the second. Three plates cost about the same as one video of the same total length. There is no watermarked test mode.

## Requirements

- Python 3.10 to 3.12 (MediaPipe has no wheels for newer versions yet)
- ffmpeg and ffprobe on your PATH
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
| `CHALK_WRITING` | `on` (default) writes each step in chalk while the hand is raised. `off` restores the static board |
| `CHALK_FONT` | Optional path to a handwriting `.ttf`/`.ttc`. Defaults to Chalkduster on macOS, Segoe Print or Ink Free on Windows |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest discover -s tests
```
