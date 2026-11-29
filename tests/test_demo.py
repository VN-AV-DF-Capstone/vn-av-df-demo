"""Demo v003: tạo fake từ một video real (mọi ô) và phân tích theo cửa sổ (TTS / ASR / generator /
encoder / SyncNet giả lập, CPU)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from test_pipeline import FakeTranscriber, fake_call, fake_synthesize, make_clip, options

from vnav_demo.detect import Detector, windows
from vnav_demo.fake import generate_one
from vn_av_df.generation.voice.engines import Engine


def demo_cfg(tmp):
    return {"generation": options(), "device": "cpu", "root": str(tmp)}


@pytest.mark.parametrize(
    "cell,kind",
    [
        ("sham", "full"),
        ("sham", "partial"),
        ("voice", "full"),
        ("voice", "partial"),
        ("source", "partial"),
        ("donor", "full"),
        ("both", "full"),
        ("both", "partial"),
    ],
)
def test_generate_one_every_cell(tmp_path, cell, kind):
    from vn_av_df.data.media import decode

    cfg = demo_cfg(tmp_path)
    real = make_clip(tmp_path / "real.mp4", seconds=6, freq=300)
    donor = make_clip(tmp_path / "donor.mp4", seconds=8, freq=500)
    path, label = generate_one(
        cfg,
        real,
        cell,
        kind=kind,
        generator="g_a",
        voice="f5_vi",
        donor=donor if cell in ("sham", "donor") else None,
        output=tmp_path / "out" / "fake.mp4",
        engine=Engine(cfg, call=fake_call),
        transcriber=FakeTranscriber(),
        synthesize=fake_synthesize,
    )
    media = decode(path, max_side=320, sample_rate=48000)
    assert len(media["frames"]) == 150 and label["label"] == int(cell != "sham")
    assert path.with_suffix(".json").is_file()
    if kind == "partial":
        spans = label["av_mismatch_intervals"] if cell == "sham" else label["fake_intervals"]
        assert spans and spans != [[0.0, 6.0]]
    if cell == "voice":
        assert label["audio_fake_intervals"] and not label["visual_fake_intervals"]
        assert label["av_mismatch_intervals"] == label["audio_fake_intervals"]
    if cell == "both":
        assert label["visual_fake_intervals"] and label["audio_fake_intervals"]
        assert label["edit"]["new"]
    if cell == "donor":
        assert label["visual_fake_intervals"] == [[0.0, 6.0]] and not label["av_mismatch_intervals"]
    if cell == "sham":  # đối chứng: lệch môi nhưng không AI
        assert label["label"] == 0 and label["av_mismatch_intervals"] and not label["fake_intervals"]


@pytest.mark.parametrize("kind", ["full", "partial"])
def test_both_in_two_steps_matches_one_step_labels(tmp_path, kind):
    from vnav_demo.fake import both_from_voice

    cfg = demo_cfg(tmp_path)
    real = make_clip(tmp_path / "real.mp4", seconds=6, freq=300)
    common = {"engine": Engine(cfg, call=fake_call), "transcriber": FakeTranscriber(), "synthesize": fake_synthesize}
    voiced, voice_label = generate_one(cfg, real, "voice", kind="partial", voice="f5_vi",
                                       output=tmp_path / "v" / "voice.mp4", **common)
    _, two = both_from_voice(cfg, voiced, voice_label, "g_a", kind, tmp_path / "b" / "both.mp4", fake_synthesize)
    _, one = generate_one(cfg, real, "both", kind=kind, generator="g_a", voice="f5_vi",
                          output=tmp_path / "o" / "both.mp4", **common)
    for key in ("label", "fake_intervals", "visual_fake_intervals", "audio_fake_intervals", "av_mismatch_intervals"):
        assert two[key] == one[key], key
    assert two["cell"] == "both" and two["voice_method"] == "f5_vi" and two["edit"] == voice_label["edit"]
    with pytest.raises(ValueError):
        both_from_voice(cfg, real, {"cell": "source"}, "g_a")


def test_user_span_and_text(tmp_path):
    cfg = demo_cfg(tmp_path)
    real = make_clip(tmp_path / "real.mp4", seconds=6, freq=300)
    _, label = generate_one(
        cfg,
        real,
        "voice",
        kind="partial",
        span=(2.0, 3.0),
        new_text="ba nghìn",
        output=tmp_path / "o.mp4",
        engine=Engine(cfg, call=fake_call),
        transcriber=FakeTranscriber(),
    )
    assert label["audio_fake_intervals"] == [[2.0, 3.0]] and label["edit"]["new"] == "ba nghìn"
    with pytest.raises(ValueError, match="không hợp lệ"):
        generate_one(
            cfg,
            real,
            "source",
            kind="partial",
            span=(0.1, 0.4),
            output=tmp_path / "p.mp4",
            synthesize=fake_synthesize,
        )


def test_windows_cover_every_frame():
    for length in (60, 175, 176, 400, 1500):
        spans = windows(length)
        covered = np.zeros(length, int)
        for a, b in spans:
            covered[a:b] += 1
            assert b - a <= 175
        assert covered.min() >= 1 and spans[-1][1] == length


class FakeAligner:
    def align(self, video, output):
        import shutil

        shutil.copy2(video, output)
        return Path(output), {"status": "ok", "audio_lag_frames": 0, "audio_lag_ms": 0, "conf": 5.0}


def fake_features(dim=32):
    """features(): ghi cache giả cùng bố cục với lúc train (độ dài = số frame của video)."""

    def features(self, video, cache, sample_id):
        from test_pipeline import write_fake_caches

        from vn_av_df.data.media import probe

        for name in ("avhubert", "xlsr", "mouth", "lipinc", "wave"):
            (cache / name).mkdir(parents=True, exist_ok=True)
        row = {"sample_id": sample_id, "duration_s": probe(video)["duration_s"]}
        write_fake_caches({"cache": str(cache)}, [row], dim)

    return features


def test_detector_scores_long_video_in_windows(tmp_path, monkeypatch):
    from vn_av_df.common.runtime import write_json
    from vn_av_df.training.models import build
    from vn_av_df.training.train import save

    runs = tmp_path / "runs"
    names = ("avh_align_plus", "lipinc_v2", "trihead_v2", "speechforensics")
    for name in names:
        model = build(name, dim=32, hidden=16)
        folder = runs / f"{name}_seed42"
        folder.mkdir(parents=True)
        config = {"name": name, "dim": 32, "hidden": 16, "dropout": 0.1}
        config["assets"] = model.rebuild_assets()
        save(folder / "best.pt", {"config": config, "state": model.state_dict(), "epoch": 1})
    write_json(
        runs / "avh_align_plus_seed42/metrics.json", {"tasks": {"mismatch": {"threshold": 0.0}}}
    )
    monkeypatch.setattr(Detector, "features", fake_features())
    video = make_clip(tmp_path / "long.mp4", seconds=12)
    ref = make_clip(tmp_path / "ref.mp4", seconds=4, freq=700)
    detector = Detector(
        {"training": {"audio_lag_aug": [0, 0]}}, runs, device="cpu", aligner=FakeAligner()
    )
    with torch.no_grad():
        result = detector.analyze(video, [ref], tmp_path / "work")
    assert result["references"] == 1 and set(result["models"]) == set(names)
    m2 = result["models"]["avh_align_plus"]
    assert set(m2["video"]) >= {"mismatch", "ai"}
    assert len(m2["frames"]["mismatch"]) == 300  # 12 s × 25 fps, ghép từ các cửa sổ 7 s
    assert m2["decision"]["mismatch"] in (True, False) and m2["decision"]["ai"] is None
    assert len(result["models"]["lipinc_v2"]["frames"]["visual"]) == 300
    from vnav_demo.app import comparison_html, verdict_html
    from vnav_demo.explain import findings
    from vnav_demo.visual import timeline_figure

    found = findings(result, primary="avh_align_plus")
    assert "M2" in comparison_html(result) and "verdict" in verdict_html(found, result)
    figure = timeline_figure(result, found, {"fake_intervals": [[2.0, 4.0]]})
    assert figure.axes


def test_segments_merge_gaps_and_drop_short():
    from vnav_demo.explain import segments

    curve = np.zeros(100)
    curve[10:20] = 1.0  # 0,4 s
    curve[22:30] = 0.8  # khe 2 frame → gộp
    curve[50:53] = 1.0  # 3 frame → bỏ
    segs = segments(curve, 0.5)
    assert len(segs) == 1 and segs[0]["start"] == 0.4 and segs[0]["end"] == 1.2
    assert segs[0]["peak"] == 1.0 and segs[0]["peak_t"] == 0.4


def fake_result(visual=0.9, audio=0.1, mismatch=0.9):
    """Kết quả giả của M3-R: đầu visual và mismatch vượt ngưỡng ở 1-2 s."""
    frames = {t: np.zeros(100) for t in ("visual", "audio", "mismatch")}
    frames["visual"][25:50] = visual
    frames["mismatch"][25:50] = mismatch
    frames["ai"] = np.maximum(frames["visual"], frames["audio"])
    video = {"visual": visual, "audio": audio, "mismatch": mismatch, "ai": max(visual, audio)}
    thr = dict.fromkeys(video, 0.5)
    return {
        "video": None,
        "duration_s": 4.0,
        "sync": {"status": "ok", "audio_lag_ms": 80, "corrected": True},
        "short_side": 240,
        "mouth_boxes": None,
        "models": {
            "trihead_v5": {
                "label": "M3-R",
                "video": video,
                "frames": frames,
                "thresholds": thr,
                "visual_gated": False,
                "decision": {t: v >= 0.5 for t, v in video.items()},
            }
        },
    }


def test_findings_reasons_truth_and_mismatch_only():
    from vnav_demo.explain import compare_truth, findings

    found = findings(fake_result())
    assert found["ai"] and [r["task"] for r in found["reasons"]] == ["visual", "mismatch"]
    assert found["segments"]["visual"][0]["start"] == 1.0 and any("80 ms" in n for n in found["notes"])
    truth = {
        "visual_fake_intervals": [[1.0, 2.0]],
        "audio_fake_intervals": [],
        "fake_intervals": [[1.0, 2.0]],
        "av_mismatch_intervals": [],
    }
    rows = {r["task"]: r for r in compare_truth(found["segments"], truth)}
    assert rows["visual"]["verdict"] == "bắt đúng chỗ" and rows["visual"]["iou"] == 1.0
    assert rows["mismatch"]["verdict"] == "báo nhầm"
    calm = findings(fake_result(visual=0.1))  # chỉ lệch môi → không AI, chỉ ghi chú
    assert not calm["ai"] and calm["reasons"][0].get("note_only") and calm["notes"]
    assert found["level"] == "ai" and calm["level"] == "clean"


def test_head_over_its_threshold_but_ai_below_is_suspect():
    """Đầu visual vượt ngưỡng riêng, AI? (max) chưa tới ngưỡng AI? cao hơn → mức nghi ngờ (vàng)."""
    from vnav_demo.app import verdict_html
    from vnav_demo.explain import findings

    result = fake_result(visual=0.6, mismatch=0.1)
    m = result["models"]["trihead_v5"]
    m["thresholds"]["ai"] = 0.9
    m["decision"]["ai"] = False
    found = findings(result)
    assert not found["ai"] and found["level"] == "suspect"
    assert [r["task"] for r in found["reasons"]] == ["visual"]
    assert any("chưa tới ngưỡng" in n for n in found["notes"])
    page = verdict_html(found, result)
    assert "NGHI NGỜ" in page and "verdict warn" in page and "Nghi ngờ: <b>Môi bị vẽ lại" in page


def test_ensemble_is_max_of_member_zscores(tmp_path, monkeypatch):
    from vn_av_df.common.runtime import write_json
    from vn_av_df.training.models import build
    from vn_av_df.training.train import save

    runs = tmp_path / "runs"
    for name in ("avh_align_sup", "xlsr_frozen"):
        model = build(name, dim=32, hidden=16)
        folder = runs / f"{name}_seed42"
        folder.mkdir(parents=True)
        config = {"name": name, "dim": 32, "hidden": 16, "dropout": 0.1}
        config["assets"] = model.rebuild_assets()
        save(folder / "best.pt", {"config": config, "state": model.state_dict(), "epoch": 1})
    ens = runs / "bl_ens_av_seed42"
    ens.mkdir()
    stats = {"visual": [0.1, 2.0], "audio": [-0.2, 0.5]}
    write_json(ens / "ensemble.json", {"visual": "avh_align_sup", "audio": "xlsr_frozen", "stats": stats})
    write_json(ens / "metrics.json", {"tasks": {"ai": {"threshold": 0.0}}})
    monkeypatch.setattr(Detector, "features", fake_features())
    video = make_clip(tmp_path / "v.mp4", seconds=5)
    detector = Detector(
        {"training": {"audio_lag_aug": [0, 0]}}, runs, ["bl_ens_av"], device="cpu", aligner=FakeAligner()
    )
    assert detector.names() == ["bl_ens_av", "avh_align_sup", "xlsr_frozen"]
    with torch.no_grad():
        result = detector.analyze(video, (), tmp_path / "work")
    ens, sup, a2 = (result["models"][k] for k in ("bl_ens_av", "avh_align_sup", "xlsr_frozen"))
    zv, za = (sup["video"]["ai"] - 0.1) / 2.0, (a2["video"]["audio"] + 0.2) / 0.5
    assert ens["label"] == "BL-Ens-AV" and np.isclose(ens["video"]["ai"], max(zv, za))
    assert len(ens["frames"]["ai"]) == 125 and ens["decision"]["ai"] in (True, False)


def test_ensemble_members_of_different_length():
    # AV-HuBERT và XLS-R có thể cắt lệch vài frame (lỗi thật trên Kaggle 28/11)
    spec = {"visual": "avh_align_sup", "audio": "xlsr_frozen", "stats": {"visual": [0.0, 1.0], "audio": [0.0, 1.0]}}
    results = {"avh_align_sup": {"video": {"ai": 0.5}, "frames": {"ai": np.full(123, 0.5)}},
               "xlsr_frozen": {"video": {"audio": 0.9}, "frames": {"audio": np.full(125, 0.9)}}}
    combined = Detector.combine(None, spec, results)
    assert len(combined["frames"]["ai"]) == 125 and np.allclose(combined["frames"]["ai"], 0.9)
    assert np.isclose(combined["video"]["ai"], 0.9)


def test_visuals_render(tmp_path):
    from vn_av_df.data.media import decode
    from vnav_demo import visual
    from vnav_demo.app import label_html, segments_html, truth_html, verdict_html
    from vnav_demo.explain import findings
    from vnav_demo.fake import delay_audio

    video = make_clip(tmp_path / "v.mp4", seconds=4)
    result = fake_result()
    result["video"] = str(video)
    result["mouth_boxes"] = np.tile([[160, 160, 40]], (100, 1)).astype(np.float32)
    found = findings(result)
    truth = {
        "label": 1,
        "fake_intervals": [[1.0, 2.0]],
        "visual_fake_intervals": [[1.0, 2.0]],
        "audio_fake_intervals": [],
        "av_mismatch_intervals": [],
    }
    assert visual.timeline_figure(result, found, truth).axes
    shots = visual.keyframes(result, found)
    assert shots and shots[0][0].ndim == 3 and "Môi bị vẽ lại" in shots[0][1]
    assert visual.audio_figure(str(video), found, truth).axes
    out = visual.annotate_video(result, found, tmp_path / "a.mp4")
    assert len(decode(out, max_side=320)["frames"]) == 100
    for text in (verdict_html(found, result), segments_html(found, result), truth_html(found, truth)):
        assert text.startswith("<")
    cfg = demo_cfg(tmp_path)
    delayed, label = delay_audio(cfg, video, 120, tmp_path / "d.mp4")
    assert label["label"] == 0 and label["av_mismatch_intervals"] == [[0.0, 4.0]]
    assert "KHÔNG AI" in label_html(label)
    pair = visual.side_by_side(video, delayed, label, tmp_path / "pair.mp4")
    assert decode(pair, max_side=1000)["frames"][0].shape[1] == 2 * 320
    assert visual.difference_figure(video, delayed, label).axes


def test_detector_picks_the_requested_seed(tmp_path):
    from vn_av_df.training.models import build
    from vn_av_df.training.train import save

    for seed in (42, 43):
        folder = tmp_path / f"speechforensics_seed{seed}"
        folder.mkdir()
        model = build("speechforensics", dim=8)
        save(folder / "best.pt", {"config": {"name": "speechforensics", "dim": 8, "hidden": 128, "dropout": 0.1},
                                  "state": model.state_dict(), "epoch": 0})
    cfg = {"device": "cpu"}
    assert Detector(cfg, tmp_path, device="cpu").checkpoints == {"speechforensics": "speechforensics_seed42"}
    assert Detector(cfg, tmp_path, device="cpu", seed=43).checkpoints == {"speechforensics": "speechforensics_seed43"}
    assert Detector(cfg, tmp_path, device="cpu", seed=7).checkpoints == {"speechforensics": "speechforensics_seed42"}
