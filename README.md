# Expressive Avatars

Expressive Avatars helps educators turn a lesson prompt into a short avatar video. You describe what the avatar should teach and what it should do. A BERT model reads the prompt, pulls out actions, objects, and equations, and writes a spoken script you can edit. The script is then rendered with your [Synthesia](https://www.synthesia.io/) personal avatar.

The current product is a local review tool. It does not train the avatar itself. Synthesia creates the personal avatar from reference footage you upload in the Synthesia app, after a live consent recording. This project checks that footage, refines the prompt, and submits the approved script to the Synthesia Video API.

Physical actions such as walking, writing, or handling objects are recorded as direction notes and kept out of the spoken script. A Synthesia personal avatar speaks the script and uses the gestures it learned from the reference footage. Equations are listed so they can be added as on-screen graphics after the render.

## Requirements

- Python 3.10 or newer
- A Synthesia legacy (v2) API key. Interactive Avatars keys are rejected by video generation.
- A personal avatar created in Synthesia from video (legacy). EXPRESS-2 avatars do not work with this API.
- Optional: [ffprobe](https://ffmpeg.org/) if you want footage duration checks. Without it, the file is still accepted and the duration is left for you to confirm.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `SYNTHESIA_API_KEY` and `SYNTHESIA_AVATAR_ID`. Leave `SYNTHESIA_TEST=true` to render a free watermarked video that does not spend credits.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The page has three steps:

1. **Check footage.** Upload a 1–5 minute `.mp4`, `.mov`, or `.webm`. The check stays local and does not send the file to Synthesia. In Synthesia, create a personal avatar from that continuous take, record the live consent video as the same person, and paste the avatar ID into `.env`.
2. **Refine the prompt.** Describe the lesson and the actions you want. BERT tokenizes the text, scores actions and objects, and writes a spoken script. The first run downloads `bert-base-uncased`.
3. **Generate the video.** Edit the script, choose a background, and submit. The page polls until the render finishes, then plays the downloaded file from `outputs/`.

## Command line

The same steps are available without the web page. Review files default to `outputs/review.json`.

```bash
python scripts/check_footage.py path/to/footage.mp4
python scripts/refine_prompt.py --prompt "Walk to the blackboard and write F = ma. Then explain momentum."
python scripts/create_video.py
```

`create_video.py` prints the script and asks for confirmation before submitting. Pass `--yes` to submit from a non-interactive shell, or `--script` to replace the spoken text.

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `SYNTHESIA_API_KEY` | Legacy v2 API key |
| `SYNTHESIA_AVATAR_ID` | Personal avatar ID from the Synthesia avatar menu |
| `SYNTHESIA_BACKGROUND` | Stock background, asset ID, or image URL. Default `white_studio` |
| `SYNTHESIA_TEST` | `true` renders a watermarked test video. Default `true` |
| `SYNTHESIA_VISIBILITY` | `private` or `public`. Default `private` |
| `SYNTHESIA_ASPECT_RATIO` | `16:9`, `9:16`, `1:1`, `4:5`, or `5:4` |
| `SYNTHESIA_VOICE` | Optional voice ID. Empty keeps the avatar's own voice |
| `BERT_MODEL` | Hugging Face checkpoint. Default `bert-base-uncased` |
| `BERT_DEVICE` | `cpu`, `cuda`, or `mps` |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON, footage copies, and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest
```
