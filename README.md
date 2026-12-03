# Expressive Avatars

Expressive Avatars helps educators turn a lesson prompt into a short avatar video. You describe three steps on a blackboard. A BERT model reads the prompt, pulls out the pointing and the blackboard, and writes a short spoken script you can edit. The script is then rendered with a [HeyGen](https://www.heygen.com/) sample avatar.

The current product is a local review tool. It uses Dante, a public HeyGen photo avatar, on the Avatar IV engine. There is no footage upload and no personal avatar to train. Each step is a separate green-screen plate, and the plates share one speech cap of about 10 seconds. After the renders finish, a local hand tracker finds the fingertip and draws that step's line beside it, then keys the avatar onto the blackboard. The pointing hand stays close to the chest. The avatar does not walk, demonstrate, or read an equation.

## Chalk writing (prototype)

On this branch the avatar writes the lesson on the board with its own arm:

- **The arm is taken over.** A pose tracker finds the board-side shoulder, elbow, wrist and hand, and that arm is cut out of the footage in three pieces, so the sleeve and skin are the avatar's own pixels. The original arm is erased (the board shows through, and where it crossed the body the body is filled in) except at the shoulder, which stays so the new arm grows out of it.
- **Turned avatars.** When the board-side arm is hidden behind the body, as with Dante, who stands turned with a bag in his other hand, the visible arm is borrowed and mirrored (minus the bag), and drawn behind the body, so it comes out from behind the shoulder to write.
- **HeyGen's gestures are held back.** HeyGen gestures even when asked not to. Only the head and neck come from HeyGen's live video (so the lip sync is untouched); everything below comes from the calmest frame of the plate for the whole clip, moved smoothly with the body's sway. The seam runs across the neck under the jaw and rises beside it, so the collar is never split, and the two layers overlap there so no gap shows. Nothing switches between live and still mid-clip, so nothing pops, and the drawn arm is the only arm that moves.
- **The hand writes.** Every character is traced into pen strokes in a natural order. Each frame, the arm is posed with two-joint inverse kinematics so a stick of chalk at the fingertips sits on the pen, and chalk appears only where the pen has been, with a little dust. The pen lifts between strokes, and the arm rests where the original arm was, raises to the first stroke, writes, and lowers again.
- **Placed within reach.** The lines go in one column beside the body, inside the arm's reach, as "1. Momentum". Earlier steps stay on the board, and the text shrinks to fit.
- **Typeset equations.** Equations in a step (`p = mv`, `E = mc^2`, `F = m*a`, `KE = (1/2)*m*v^2`) are written as typeset math on their own line.

All of it happens after the HeyGen render, so it adds no render cost. When no pose is found, a stand-in arm is drawn in colors sampled from the plate.

`WRITING_SIDE` picks which side of the frame the avatar writes on: `left` (default, Dante's free hand), `right`, or `auto` (the side with more open board). `CHALK_WRITING` picks the mode: `arm` (default) as above, `reveal` for text that appears while the avatar's own hand is raised (no drawn arm), or `off` for the MVP's static board.

To try it for free, without a HeyGen render:

```bash
python scripts/preview_chalk.py --demo
```

That builds stand-in green-screen plates (a simple figure with its arms at its sides) and writes `outputs/chalk-preview.mp4`. To run it on plates you already downloaded, one per step:

```bash
python scripts/preview_chalk.py outputs/<plate-1>.mp4 outputs/<plate-2>.mp4 outputs/<plate-3>.mp4 --prompt "Point to step 1 on the blackboard: momentum is p = mv. Then point to step 2: ..."
```

Known limits: it has been tuned on one real Dante plate and on stand-in plates. The fingers do not curl around the chalk, the drawn arm does not change its lighting as it turns, and with the 10-second speech cap each step is written in about three seconds, faster than a person writes. Raising `HEYGEN_MAX_SECONDS` gives the arm more time.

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
| `CHALK_WRITING` | `arm` (default): the avatar writes with its own arm. `reveal`: text appears while its hand is raised. `off`: the MVP's static board |
| `WRITING_SIDE` | `left` (default), `right`, or `auto`: the side of the frame the avatar writes on |
| `CHALK_FONT` | Optional path to a handwriting `.ttf`/`.ttc`. Defaults to Chalkboard SE on macOS, Segoe Print or Ink Free on Windows |
| `PORT` | Local server port. Default `5000` |
| `OUTPUT_DIR` | Review JSON and downloaded videos. Default `outputs` |

## Tests

```bash
python -m unittest discover -s tests
```
