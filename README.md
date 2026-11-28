# VN-AV-DF Demo

Interactive Gradio demo of the VN-AV-DF detectors: **test a video** with M3-R, M2 and the baselines, and **make a fake** from a real video with the same generators and voices as the benchmark, then send it back to the detector.

| Tab | What it does |
|---|---|
| 1. Test a video | normalize (25 fps, <= 720p, <= 60 s), measure and (by default) correct the audio-video offset with SyncNet, extract the training features, score every detector over 7 s windows; M3-R verdict with reasons (AI? = max(visual, audio); lip-audio mismatch alone is only a note), annotated video, table of every detector x 4 questions (score / 5% FPR threshold), suspicious segments, timeline, mouth crops at the peak, spectrogram, JSON report; with a ground truth it compares the found segments to the edited ones (IoU, hit / miss / false alarm) |
| 2. Make a fake | from a real video: sham (other real speech, no AI), AI voice, lip-sync source / donor / both, full or partial, or delayed audio; original and fake side by side, the answer key, visual / audio differences; one click sends it to tab 1 |

The detection pipeline, encoders, models, generators and TTS engines come from [vn-av-df-forensics](https://github.com/VN-AV-DF-Capstone/vn-av-df-forensics); this repository only holds the demo (`src/vnav_demo`).

## Weights

- Ours: the private Kaggle dataset `linhxm/vn-av-df-weights-2seeds`, seed 42 (v005) and seed 43 (v006): M3-R, M3-R without pairing, M2, BL-M/sup, BL-A2, BL-M, SpeechForensics, BL-V, and BL-Ens-AV (`ensemble.json`: members and validation-real z-score stats). `SEED` picks the checkpoint.
- Downloaded by the notebook: AV-HuBERT Large, XLS-R 300M, SyncNet / YuNet, the lip-sync tools and TTS engines listed in `GENERATORS` / `VOICES`.
- No weights attached: only SpeechForensics (training-free) runs.

## Run on Kaggle

Three notebooks (`notebooks/demo_detect.ipynb`, `demo_lipsync.ipynb`, `demo_voice.ipynb`, regenerate with `python tools/make_notebook.py`): one Kaggle session cannot hold the detector and all 12 generation tools. Each notebook can build its own tool cache once in a CPU session (`ONLY_BUILD_CACHE`). Interactive session, GPU T4, Internet on; open the printed link (gradio.live, or trycloudflare.com when gradio.live fails). Guide in Vietnamese: [docs/HUONGDAN_vi.md](docs/HUONGDAN_vi.md).

## Run locally

```bash
pip install -e ../vn-av-df-forensics[data,generation,training] -e .[test]
python - <<'PY'
import settings  # from the vn-av-df-forensics checkout
from vnav_demo.app import build_app
from vnav_demo.detect import Detector
cfg = settings.config()
detector = Detector(cfg, "path/to/vn-av-df-weights-2seeds", seed=42)
build_app(cfg, detector, ["wav2lip_gan"], ["f5_vi"]).launch()
PY
pytest
```

The tests use the synthetic helpers of vn-av-df-forensics (`tests/test_pipeline.py`: fake TTS, ASR, generators), found through `VNAVDF_ROOT` or the installed `vn_av_df` package.

## Layout

| Path | Content |
|---|---|
| `src/vnav_demo/app.py` | Gradio app (two tabs, HTML verdict, tables, comparison with the answer key) |
| `src/vnav_demo/detect.py` | `Detector`: checkpoints of one seed, BL-Ens-AV late fusion, windowed scoring, resolution gate |
| `src/vnav_demo/explain.py` | segments, findings, model agreement, comparison with the ground truth |
| `src/vnav_demo/visual.py` | timeline, annotated video, mouth key frames, spectrogram, side-by-side and difference views |
| `src/vnav_demo/fake.py` | one fake of any cell from a real video (generation pipeline functions), delayed audio |
| `src/vnav_demo/media.py` | normalization and SyncNet offset correction (data pipeline rules) |
| `tools/make_notebook.py` | Kaggle notebook |

## Use limits

Only videos of yourself or used with permission. The `gradio.live` link is public while the session runs: stop the session when done. Detector scores are suspicion levels, not calibrated probabilities. Generated fakes are for research and must not be published.
