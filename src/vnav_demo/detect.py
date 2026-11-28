"""Demo: phân tích một video bằng các model đã train (checkpoint trong `runs/<RUN>/` hoặc dataset
weight của demo, cùng bố cục `<model>_seed<k>/best.pt + metrics.json`).

1. Chuẩn hoá (25 fps, ≤ 720p, ≤ 60 s) và (mặc định) sửa độ lệch tiếng-hình bằng SyncNet như bước dữ
   liệu. Tắt sửa để thử độ bền với video trễ tiếng.
2. Trích đặc trưng như lúc train (encoder mà các model cần: AV-HuBERT, crop miệng, khung LIPINC-V2,
   XLS-R, waveform), nạp bằng chính bộ nạp của train.
3. Chạy model trên cửa sổ 7 s chồng nửa (model được train trên clip 4-7 s); điểm frame lấy trung
   bình các cửa sổ phủ frame đó, điểm video = cửa sổ cao nhất.
4. Ngưỡng mỗi tác vụ lấy từ `metrics.json`: điểm vận hành FPR 5 % trên video không có AI của
   validation (ngưỡng F1 tối đa chỉ dùng khi thiếu điểm vận hành).
5. Ghép muộn BL-Ens-AV (không train): thư mục `bl_ens_av_seed<k>/` có `ensemble.json` (hai thành
   viên + TB / độ lệch điểm real validation của mỗi thành viên; dataset `linhxm/vn-av-df-weights-2seeds`
   tạo bằng vn-av-df-crossdata/tools/export_weights.py) và
   `metrics.json`; ai = max(z_visual, z_audio) như evaluate.evaluate_one_ensemble.
Video tham chiếu (tuỳ chọn, real của cùng người): chỉ dùng cho model có tham chiếu người.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from vn_av_df.common.runtime import read_json
from vn_av_df.training.data import STATIC_KEYS, BenchData, collate, to_device
from vn_av_df.training.evaluate import TASKS, frame_head, task_scores
from vn_av_df.training.models import pool_scores
from vn_av_df.training.prepare import NEEDS, ORDER, make
from vn_av_df.training.train import load_model

WINDOW, STRIDE, REF_FRAMES = 175, 88, 50
# Tên như trong bài báo; thứ tự hiển thị = thứ tự khoá.
NAMES = {
    "trihead_v5": "M3-R",
    "trihead_v5_no_pair": "M3-R −pair",
    "avh_align_plus": "M2",
    "bl_ens_av": "BL-Ens-AV",
    "avh_align_sup": "BL-M/sup",
    "xlsr_frozen": "BL-A2",
    "avh_align": "BL-M",
    "speechforensics": "SpeechForensics",
    "lipinc_v2": "BL-V",
}
DEFAULT_MODELS = ["trihead_v5", "avh_align_plus", "bl_ens_av", "avh_align", "speechforensics"]


def display(name):
    return NAMES.get(name, name)


def windows(length):
    if length <= WINDOW:
        return [(0, length)]
    starts = list(range(0, length - WINDOW + 1, STRIDE))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return [(s, s + WINDOW) for s in starts]


def blank_targets(item, length):
    for task in TASKS:
        item[f"y_{task}"] = np.zeros(length, np.float32)
    item["video"] = dict.fromkeys(TASKS, 0.0)
    return item


def thresholds_of(metrics):
    if not Path(metrics).is_file():
        return {}
    return {
        t: (m.get("operating_points", {}).get("fpr_0.05") or {}).get("threshold", m.get("threshold"))
        for t, m in read_json(metrics)["tasks"].items()
    }


def order_key(name):
    keys = list(NAMES)
    return (keys.index(name) if name in keys else len(keys), name)


class Detector:
    def __init__(self, cfg, run_dir, models=None, device=None, aligner=None, encoders=None, seed=None):
        """seed: chọn checkpoint của seed này (vd. 42 hoặc 43) khi thư mục có nhiều seed; None hoặc
        không có seed đó thì lấy seed nhỏ nhất của từng model."""
        self.cfg = dict(cfg)
        self.seed = None if seed is None else str(seed)

        def preferred(paths):
            return sorted(paths, key=lambda p: (p.name.rsplit("_seed", 1)[1] != self.seed, p.name))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        run_dir = Path(run_dir)
        wanted = set(models) if models else None
        self.ensembles = {}
        for folder in preferred(run_dir.glob("*_seed*")):
            spec = folder / "ensemble.json"
            name = folder.name.rsplit("_seed", 1)[0]
            if spec.is_file() and (wanted is None or name in wanted) and name not in self.ensembles:
                ensemble = read_json(spec)
                ensemble["thresholds"] = thresholds_of(folder / "metrics.json")
                self.ensembles[name] = ensemble
        if wanted is not None:  # thành viên của ghép muộn phải được chấm
            for ensemble in self.ensembles.values():
                wanted |= {ensemble["visual"], ensemble["audio"]}
        folders = sorted(p for p in run_dir.iterdir() if (p / "best.pt").is_file())
        if wanted is not None:
            folders = [p for p in folders if p.name.rsplit("_seed", 1)[0] in wanted]
        if not folders:
            raise FileNotFoundError(f"Không có checkpoint nào trong {run_dir}")
        first = {}
        for folder in preferred(folders):  # mỗi model một seed: seed đã chọn, không có thì seed nhỏ nhất
            first.setdefault(folder.name.rsplit("_seed", 1)[0], folder)
        self.models = {}
        self.checkpoints = {name: folder.name for name, folder in first.items()}  # thư mục (seed) đã dùng
        for name in sorted(first, key=order_key):
            folder = first[name]
            self.models[name] = (load_model(folder / "best.pt", self.device), thresholds_of(folder / "metrics.json"))
        self.needs = set().union(*(m.needs for m, _ in self.models.values()))
        self.aligner = aligner
        self.encoders = encoders or {}

    def names(self):
        return sorted([*self.models, *self.ensembles], key=order_key)

    def encoder(self, name):
        if name not in self.encoders:
            self.encoders[name] = make(self.cfg, name, self.device)
        return self.encoders[name]

    def features(self, video, cache, sample_id):
        """Trích đặc trưng vào `cache/<encoder>/<sample_id>.npz` (cùng bố cục lúc train)."""
        needs = {e for need in self.needs for e in NEEDS[need]}
        for name in ORDER:
            if name not in needs:
                continue
            (cache / name).mkdir(parents=True, exist_ok=True)
            request = {"video": str(video)}
            if name in ("mouth", "lipinc"):
                request["box_cache"] = str(cache / "avhubert" / f"{sample_id}.npz")
            self.encoder(name).extract(request, cache / name / f"{sample_id}.npz")

    def prepare(self, video, work, name, align=True):
        """Chuẩn hoá + (tuỳ chọn) sửa độ lệch → (video đã xử lý, thông tin độ lệch)."""
        from vnav_demo.media import Aligner, normalize

        normal = normalize(video, work / f"{name}_normal.mp4")
        if self.aligner is None:
            self.aligner = Aligner()
        if not align:
            sync = self.aligner.measure(normal) if hasattr(self.aligner, "measure") else {"status": "skipped"}
            lag = sync.get("audio_lag_frames", 0) if sync.get("status") in ("ok", "few") else 0
            return normal, {**sync, "audio_lag_ms": lag * 40, "corrected": False,
                            "noticeable": bool(lag * 40 > 125 or -lag * 40 > 45)}
        return self.aligner.align(normal, work / f"{name}_aligned.mp4")

    @torch.no_grad()
    def score(self, model, item, length, refs):
        frames = {}
        counts = np.zeros(length)
        best = {}
        for a, b in windows(length):
            # Khung LIPINC-V2 chọn trên cả video, dùng chung cho mọi cửa sổ (không cắt theo frame).
            part = {k: v if k in STATIC_KEYS else v[a:b] for k, v in item.items()}
            part = blank_targets(part, b - a)
            part["index"] = 0
            if model.references:
                part["refs"] = refs[: model.references]
            batch = to_device(collate([part]), self.device)
            heads = model(batch)
            mask = batch["mask"]
            values = {
                h: v[0].float().cpu().numpy() for h, v in heads.items() if not h.startswith("_")
            }
            pooled = {
                h: float(pool_scores(v[:1], mask[:1], model.pool)[0])
                for h, v in heads.items()
                if not h.startswith("_")
            }
            prediction = {"frames": values, "video": pooled}
            for task, value in task_scores(model, prediction).items():
                best[task] = max(best.get(task, -np.inf), value)
            for task in TASKS:
                curve = frame_head(model, prediction, task)
                if curve is not None:
                    frames.setdefault(task, np.zeros(length))[a:b] += curve[: b - a]
            counts[a:b] += 1
        return best, {t: v / np.maximum(counts, 1) for t, v in frames.items()}

    def combine(self, spec, results):
        """Ghép muộn từ điểm của hai thành viên (z-score theo real validation)."""
        parts_video, parts_frames = {}, {}
        for task in ("visual", "audio"):
            member = results.get(spec[task])
            if member is None:
                return None
            # BL-M/sup chỉ có một điểm (gán cho mọi tác vụ); BL-A2 có đầu audio.
            key = task if task in member["video"] else "ai"
            mean, std = spec["stats"][task]
            value = member["video"].get(key)
            parts_video[task] = None if value is None else (value - mean) / std
            curve = member["frames"].get(key)
            parts_frames[task] = None if curve is None else (np.asarray(curve) - mean) / std
        video = dict(parts_video)
        known = [v for v in parts_video.values() if v is not None]
        video["ai"] = max(known) if known else None
        frames = {t: v for t, v in parts_frames.items() if v is not None}
        if frames:
            # Hai thành viên có thể dài lệch vài frame (mỗi model cắt theo đặc trưng của nó): kéo về dài nhất.
            longest = max(len(v) for v in frames.values())
            frames = {t: np.pad(v, (0, longest - len(v)), mode="edge") for t, v in frames.items()}
            frames["ai"] = np.maximum.reduce(list(frames.values()))
        return {"video": video, "frames": frames}

    def analyze(self, video, references=(), work=None, align=True):
        from vn_av_df.data.media import probe
        from vn_av_df.training.evaluate import resolution_gate

        work = Path(work or tempfile.mkdtemp(prefix="vnav-demo-"))
        cache = work / "cache"
        info = probe(video)
        short_side = min(info["width"], info["height"])
        aligned, sync = self.prepare(video, work, "input", align)
        self.features(aligned, cache, "input")
        ref_ids = []
        if any(m.references for m, _ in self.models.values()):
            for i, ref in enumerate(references):
                ref_aligned, _ = self.prepare(ref, work, f"ref{i}")
                self.features(ref_aligned, cache, f"ref{i}")
                ref_ids.append(f"ref{i}")
        raw, length = {}, 0
        for name, (model, thresholds) in self.models.items():
            # Mỗi model nạp đúng đặc trưng nó cần (mask hợp lệ giống lúc train).
            data = BenchData({**self.cfg, "cache": str(cache)}, [], model.needs)
            item, size = data.load({"sample_id": "input"})
            refs = [data.load({"sample_id": r}, None, REF_FRAMES)[0] for r in ref_ids]
            length = max(length, size)
            video_scores, frame_scores = self.score(model, item, size, refs)
            raw[name] = {"video": video_scores, "frames": frame_scores, "thresholds": dict(thresholds)}
        for name, spec in self.ensembles.items():
            combined = self.combine(spec, raw)
            if combined is not None:
                raw[name] = {**combined, "thresholds": dict(spec["thresholds"])}
        results = {}
        for name in sorted(raw, key=order_key):
            entry = raw[name]
            # Cổng độ phân giải: video nhỏ hơn mức train thấp nhất → không xét hình, AI? theo đầu audio.
            video_scores, gated = resolution_gate(
                entry["video"], short_side, self.cfg.get("visual_min_short_side")
            )
            used = dict(entry["thresholds"])
            frame_scores = entry["frames"]
            if gated:
                used["ai"] = used.get("audio")
                frame_scores = {t: v for t, v in frame_scores.items() if t == "audio"}
                if "audio" in frame_scores:
                    frame_scores["ai"] = frame_scores["audio"]
            results[name] = {
                "label": display(name),
                "video": video_scores,
                "frames": frame_scores,
                "thresholds": used,
                "visual_gated": gated,
                "decision": {
                    t: (v >= used[t]) if v is not None and used.get(t) is not None else None
                    for t, v in video_scores.items()
                },
            }
        boxes = None  # hộp miệng [cx, cy, cạnh] trên frame đã decode, để vẽ chỗ nghi ngờ
        for stage in ("landmarks", "avhubert"):
            path = cache / stage / "input.npz"
            if boxes is None and path.is_file():
                with np.load(path) as z:
                    boxes = z["mouth_boxes"] if "mouth_boxes" in z.files else None
        return {
            "video": str(aligned),
            "duration_s": length / 25,
            "sync": sync,
            "references": len(ref_ids),
            "short_side": short_side,
            "decode_side": self.cfg.get("encoders", {}).get("avhubert", {}).get("max_side", 640),
            "mouth_boxes": boxes,
            "models": results,
        }


def training_free_run(folder, dim=1024):
    """Chưa có checkpoint: thư mục run chỉ có speechforensics (không cần train) để thử luồng."""
    from vn_av_df.training.models import build
    from vn_av_df.training.train import save

    target = Path(folder) / "speechforensics_seed0"
    target.mkdir(parents=True, exist_ok=True)
    model = build("speechforensics", dim=dim)
    config = {"name": "speechforensics", "dim": dim, "hidden": 128, "dropout": 0.1}
    save(target / "best.pt", {"config": config, "state": model.state_dict(), "epoch": 0})
    return Path(folder)
