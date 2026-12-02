# Expressive Avatars

Expressive Avatars helps educators turn a lesson prompt into a short avatar video. You describe three steps on a blackboard. A BERT model reads the prompt, pulls out the pointing and the blackboard, and writes a short spoken script you can edit. The script is then rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar, on the Avatar IV engine. There is no footage upload and no personal avatar to train. Each step is a separate green-screen plate, and the plates share one speech cap of about 10 seconds. After the renders finish, a local hand tracker finds the fingertip and draws that step's line beside it, then keys the avatar onto the blackboard. The pointing hand stays close to the chest. By default every lesson walks, with no need to ask for it in the prompt (set `AVATAR_WALK=never` for the original stationary video): the composite scales the avatar down, walks it in for step 1, and walks it across the board once, midway through the lesson, at a slow teacher's pace. Each step's motion prompt asks the avatar to point toward the open board, and after the render the composite checks the actual gesture: it starts the lesson on the side that suits the most plates and mirrors any plate that still points away. Each line is drawn on the side the hand points to and fades in when the avatar arrives. The walk is done after the render, so it adds no HeyGen cost, but the photo avatar's legs do not move: it glides, cropped at the waist. The avatar does not write, demonstrate, or read an equation.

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

To try the walking composite on plates you already downloaded, without a new render:

```bash
python scripts/preview_walk.py outputs/<plate-1>.mp4 outputs/<plate-2>.mp4 outputs/<plate-3>.mp4 --out outputs/walk-lesson.mp4
```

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
| `AVATAR_WALK` | `always` (default), `auto` (only when the prompt mentions walking), or `never` |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest discover -s tests
```
