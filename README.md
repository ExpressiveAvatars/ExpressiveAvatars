# Expressive Avatars

Expressive Avatars helps educators turn a lesson idea into a short avatar video. Using OpenAI **GPT-6 Luna** (`gpt-6-luna`) and the [HeyGen](https://www.heygen.com/) Avatar IV API, the prototype walks you through three stages:

1. **Video description.** Write a detailed lesson description yourself, or enter a brief topic (e.g. *momentum in physics*) and expand it with GPT-6 Luna.
2. **Blackboard pointing actions.** Once the description is ready, specify up to three blackboard steps for the avatar to point at as the video progresses, or let GPT-6 Luna suggest actions grounded in your description.
3. **Video generation prompt & render.** GPT-6 Luna combines both fields into a complete, editable video prompt (overall direction, blackboard lines, spoken narration within the duration cap, and HeyGen `motion_prompt` cues). After you review and optionally edit, HeyGen renders green-screen plates for each step, MediaPipe detects the raised fingertip, and `ffmpeg` keys the avatar onto a blackboard with each step's line drawn beside the fingertip.

HeyGen bills each render by the second. Three plates cost about the same as one video of the same total length. There is no watermarked test mode.

## Requirements

- Python 3.10 or newer
- `ffmpeg` on `PATH` for green-screen keying and video concatenation
- An OpenAI API key (`OPENAI_API_KEY`) for GPT-6 Luna
- A HeyGen API key (`HEYGEN_API_KEY`) with pay-as-you-go credits (app plans do not pay for API renders)

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `OPENAI_API_KEY` and `HEYGEN_API_KEY`. The sample avatar and voice are already filled in.

```bash
python scripts/serve.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) and step through the three stages.

## Command line

The same stages are available from the CLI. Review files default to `outputs/review.json`.

```bash
python scripts/refine_prompt.py --prompt "The concept of momentum in physics" --expand
python scripts/create_video.py
```

You can also pass `--actions` to supply your own blackboard pointing sequence, `--max-seconds` to override the speech cap, and `--yes` to `create_video.py` for non-interactive submission.

## Configuration

Settings are read from the environment and from `.env`. See `.env.example` for the full list.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI API key for GPT-6 Luna |
| `OPENAI_MODEL` | OpenAI model ID. Default `gpt-6-luna` |
| `OPENAI_REASONING_EFFORT` | Reasoning effort for Responses API. Default `low` |
| `HEYGEN_API_KEY` | API key from HeyGen Developers |
| `HEYGEN_AVATAR_ID` | Photo avatar look. Default Dante Office 1 |
| `HEYGEN_VOICE_ID` | That look's default voice |
| `HEYGEN_ENGINE` | `avatar_iv`. Each scene points at one line on the blackboard |
| `HEYGEN_MAX_SECONDS` | Default speech cap in seconds before the API call. Default `10` |
| `HEYGEN_BACKGROUND` | Unused by the lesson render. The background is a generated blackboard image |
| `HEYGEN_ASPECT_RATIO` | `16:9`, `9:16`, `1:1`, `4:5`, `5:4`, or `auto` |
| `HEYGEN_RESOLUTION` | `720p` or `1080p`. Default `1080p` |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest discover -s tests
```
