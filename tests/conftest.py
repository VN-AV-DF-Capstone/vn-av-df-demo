"""The demo tests reuse the synthetic helpers of vn-av-df-forensics (tests/test_pipeline.py: fake TTS,
ASR, generator and clips): put that folder on sys.path."""

import os
import sys
from pathlib import Path

import vn_av_df

MAIN = Path(os.environ.get("VNAVDF_ROOT") or Path(vn_av_df.__file__).resolve().parents[2])
sys.path.insert(0, str(MAIN / "tests"))
