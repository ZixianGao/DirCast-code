# DirCast data pipeline

Scripts that build the ten-camera Dota 2 directing data for [DirCast](https://github.com/ZixianGao/DirCast-code) (model, training and evaluation code are on the `main` branch): they render each professional match replay from ten hero-chase cameras and label, second by second, which hero the real broadcast was showing.

```
1_collect/   download replays and broadcast videos, align them in time
2_render/    render ten hero cameras per match, align the captures, package clips
3_label/     per-second director labels, commentary transcripts and polishing, checks, dataset index
common/      shared modules (replay clock with pauses, OCR thread limits, match line-ups)
configs/     camera set and match-level train / val / test split
```

## Requirements

- Linux with an NVIDIA GPU, `ffmpeg`, `bwrap`, `xdotool`, `nc`, `zstd`, and Go 1.23 or newer (builds the replay parser)
- `pip install numpy opencv-python rapidocr-onnxruntime faster-whisper av yt-dlp openai`
- For rendering, under `.conda/dota-render/opt/` (or a link to it):
  - `dota2/`: a Dota 2 client with a signed-in Steam home in `dota2/home`
  - `xvfb/`: an Xvfb build (`xvfb/usr/bin/Xvfb`)
  - `isolation/libsource_lock_shim.so`, built with `gcc -shared -fPIC -o libsource_lock_shim.so 2_render/source_lock_shim.c -ldl`
- `data/s4/hero_constants.json`, saved from `https://api.opendota.com/api/constants/heroes`

The client, replays, videos and rendered data are not included.

Settings are environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `PD_ROOT` | folder that holds `data/` (replays, videos, metadata) | this folder |
| `PYTHON_BIN` | Python used by the shell scripts | `python3` |
| `GO` | Go binary | `go` |
| `GPUS` | GPUs used for rendering; only 0 and 1 are accepted, see the checks in `render_multicamera_window.sh` and `render_dota_camera.sh` | `0,1` |
| `YTDLP` | yt-dlp binary | `yt-dlp` |

Run every command from this folder. Results go to `outputs/`.

## 1. Collect

```bash
python 1_collect/crawl_replays.py 1000     # replays and metadata from OpenDota / Valve; argument = number of matches
python 1_collect/find_vods.py 60           # find and download the broadcast videos
python 1_collect/align_vods.py             # read the game clock, align replay and video

# verify that each match is paired with the right part of the right broadcast
python 1_collect/scan_vod_heroes.py --vod <video.mp4> --out outputs/vod_scan/<video name>.jsonl   # once per video
python 1_collect/reassign_alignment.py     # writes outputs/alignment_verified/
```

Do not skip the verification: a different game with a similar clock can be matched by mistake. The queue below skips unverified matches.

## 2. Render

```bash
MATCHES="<id> <id>" 2_render/run_match_queue.sh          # several matches, failed cameras are retried
MATCH=<id> 2_render/build_real_multicam_match.sh         # one match
```

A match is split into 5-minute windows. For each window the script renders the ten cameras, aligns them to the replay ticks, builds the labels of step 3 and packages the clips. Finished windows are skipped, so it can be restarted.

`run_match_queue.sh` kills every Dota client of the current user after each match, so do not run other clients next to it.

## 3. Label

The build script already runs the labelling. To redo only the labels of a rendered match (this overwrites them):

```bash
MATCH=<id> 3_label/relabel_match.sh
```

| Script | Role |
|---|---|
| `build_window_labels.py` | per-second labels from the replay, broadcast clip and audio of the window |
| `label_vod_focus.py` | hero selected in the broadcast HUD |
| `label_vod_screen.py` | hero name tags on screen, gives the final director label |
| `label_vod_state.py` | live play, replay or production shot |
| `select_primary_observer.py` | which observer was on air, used when the HUD cannot be read |

When all matches are labelled:

```bash
python 3_label/check_covisible_alignment.py                      # are cameras and labels in sync?
python 3_label/transcribe_commentary.py --window-dir <window>    # once per window
python 3_label/build_dataset_index.py                            # outputs/real_herocam_dataset/{train,val,test}.jsonl
python 3_label/add_commentary_to_index.py
```

Optional check of the labels with a vision LLM (paid API; set `AZURE_OPENAI_BASE_URL` and `AZURE_OPENAI_API_KEY`):

```bash
python 3_label/verify_labels_gpt.py --sample <sample.json> --out outputs/gpt_verify/verify_<name>.jsonl
python 3_label/apply_llm_verification.py
```

Polish the transcripts with an LLM (paid API, same two variables; GPT-5-mini by default). It fixes misheard names and terms, removes fillers and keeps the speech timing:

```bash
python 3_label/polish_commentary.py
python 3_label/add_commentary_to_index.py --polished             # outputs/real_herocam_dataset_polished/
```

Rebuilding the index overwrites it, so run `apply_llm_verification.py` and both `add_commentary_to_index.py` commands again afterwards. `relink_index.py` rewrites the paths after the data has been moved.

## 4. Use with the training code

The code on `main` reads one folder, `DIRCAST_DATA`. Link the results into that layout:

```bash
D=/path/to/dataset; PD="${PD_ROOT:-$PWD}"
mkdir -p "$D/matches" "$D/meta/constants"
ln -s "$PWD/outputs/real_herocam_dataset" "$D/index"
ln -s "$PWD/outputs/real_herocam_dataset_polished" "$D/index_polished"
for m in outputs/real_herocam_[0-9]*; do [ -d "$m" ] && ln -s "$PWD/$m" "$D/matches/${m##*_}"; done
ln -s "$PD/data/meta/matches" "$D/meta/matches"
cp "$PD/data/s4/hero_constants.json" "$D/meta/constants/heroes.json"
curl -o "$D/meta/constants/items.json" https://api.opendota.com/api/constants/items
```

Then set `DIRCAST_DATA=$D` and `DIRCAST_INDEX=$D/index_polished`, and run `python -m dircast.game_state` on `main` before training.
