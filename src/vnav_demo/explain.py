"""Demo: biến điểm của detector thành kết luận đọc được và chỉ ra đoạn có vấn đề.

- `segments`: đoạn liên tục có điểm frame ≥ ngưỡng (gộp khe ngắn, bỏ đoạn quá ngắn) cho một tác vụ.
- `findings`: kết luận của model chính (M3-R): AI? = max(visual, audio) như lúc đánh giá; mỗi đầu
  vượt ngưỡng cho một lý do và các đoạn của nó. Mismatch một mình KHÔNG làm video thành "có AI"
  (video thật lồng tiếng / trễ tiếng cũng lệch môi) nên chỉ là ghi chú.
  Ba mức (`level`): "ai" khi AI? ≥ ngưỡng AI?; "suspect" khi AI? chưa tới nhưng đầu visual hay
  audio vượt ngưỡng riêng của nó; "clean" khi không đầu nào vượt. Ngưỡng AI? (của max) cao hơn ngưỡng
  từng đầu vì mỗi ngưỡng giữ FPR 5 % cho câu hỏi của nó, nên hai kết luận có thể vênh; mức "suspect"
  nói rõ chỗ vênh thay vì báo "không thấy" cạnh một lý do vượt ngưỡng. Kết luận AI? giữ nguyên.
- `agreement`: các model khác có cùng kết luận ở câu hỏi AI? không.
- `compare_truth`: khi có nhãn thật (video tạo ở tab "Tạo video giả"), đo đoạn tìm được trùng đoạn
  bị sửa bao nhiêu (IoU theo thời gian, bắt / sót / báo nhầm).

Ngưỡng = điểm vận hành FPR 5 % trên video không có AI của validation (metrics.json), cùng ngưỡng ở
bài báo. Điểm frame của M3-R được gộp top-5 thành điểm video, nên so frame với ngưỡng video là
cách đọc gần đúng: dùng để chỉ chỗ, không phải phép đo định vị đã kiểm định.
"""

import numpy as np

FPS = 25
TASKS = ("ai", "visual", "audio", "mismatch")
TASK_TEXT = {
    "ai": ("AI?", "có thành phần do AI tạo"),
    "visual": ("Môi bị vẽ lại", "vùng miệng có dấu vết của công cụ lip-sync"),
    "audio": ("Giọng tổng hợp", "tiếng nói có dấu vết giọng AI / nhân bản giọng"),
    "mismatch": ("Tiếng lệch môi", "tiếng nói không khớp chuyển động môi"),
}
TRUTH_KEYS = {
    "ai": "fake_intervals",
    "visual": "visual_fake_intervals",
    "audio": "audio_fake_intervals",
    "mismatch": "av_mismatch_intervals",
}


def clock(seconds):
    m, s = divmod(max(0.0, float(seconds)), 60)
    return f"{int(m)}:{s:04.1f}"


def segments(curve, threshold, min_frames=5, gap_frames=3):
    """→ [{start, end, peak, peak_t, mean}] (giây) cho các đoạn curve ≥ threshold."""
    if curve is None or threshold is None:
        return []
    curve = np.asarray(curve, float)
    above = np.nan_to_num(curve, nan=-np.inf) >= threshold
    runs, start = [], None
    for i, flag in enumerate(np.append(above, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start, i])
            start = None
    merged = []
    for a, b in runs:  # gộp khe ngắn hơn gap_frames
        if merged and a - merged[-1][1] <= gap_frames:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        if b - a < min_frames:
            continue
        part = curve[a:b]
        k = int(np.nanargmax(part))
        out.append(
            {
                "start": a / FPS,
                "end": b / FPS,
                "peak": float(part[k]),
                "peak_t": (a + k) / FPS,
                "mean": float(np.nanmean(part)),
            }
        )
    return out


def model_segments(out):
    """Đoạn vượt ngưỡng cho mọi tác vụ một model có điểm frame."""
    return {
        task: segments(out["frames"].get(task), out["thresholds"].get(task))
        for task in TASKS
        if out["frames"].get(task) is not None
    }


def margin(score, threshold):
    if score is None or threshold is None:
        return None
    return float(score) - float(threshold)


def findings(result, primary="trihead_v5"):
    """Kết luận của model chính + các đoạn có vấn đề + ghi chú (độ lệch, cổng độ phân giải)."""
    models = result["models"]
    if primary not in models:
        primary = next(iter(models))
    out = models[primary]
    decision = out["decision"]
    segs = model_segments(out)
    reasons = []
    for task in ("visual", "audio"):
        if decision.get(task):
            reasons.append(
                {
                    "task": task,
                    "title": TASK_TEXT[task][0],
                    "text": TASK_TEXT[task][1],
                    "score": out["video"][task],
                    "threshold": out["thresholds"][task],
                    "segments": segs.get(task, []),
                }
            )
    ai = decision.get("ai")
    level = "ai" if ai else ("suspect" if reasons else "clean")
    if ai and not reasons:  # model chỉ có một điểm AI? (không tách đầu)
        reasons.append(
            {
                "task": "ai",
                "title": TASK_TEXT["ai"][0],
                "text": TASK_TEXT["ai"][1],
                "score": out["video"]["ai"],
                "threshold": out["thresholds"]["ai"],
                "segments": segs.get("ai", []),
            }
        )
    notes = []
    if level == "suspect" and None not in (out["video"].get("ai"), out["thresholds"].get("ai")):
        notes.append(
            f"Một câu hỏi riêng vượt ngưỡng của nó nhưng điểm AI? {out['video']['ai']:.3f} chưa tới ngưỡng "
            f"{out['thresholds']['ai']:.3f}: chưa đủ để kết luận có AI ở mức báo nhầm 5 %, nên xem thêm "
            "các tab Đoạn & thời gian và Miệng & tiếng."
        )
    if decision.get("mismatch"):
        mm = {
            "task": "mismatch",
            "title": TASK_TEXT["mismatch"][0],
            "text": TASK_TEXT["mismatch"][1],
            "score": out["video"]["mismatch"],
            "threshold": out["thresholds"]["mismatch"],
            "segments": segs.get("mismatch", []),
        }
        if ai:
            reasons.append(mm)
        else:
            notes.append(
                "Tiếng lệch môi nhưng không thấy dấu vết AI ở hình lẫn tiếng: có thể là video thật "
                "bị lồng tiếng, ghép tiếng hoặc trễ tiếng. Mô hình cố ý không coi riêng điều này là AI."
            )
            reasons.append({**mm, "note_only": True})
    sync = result.get("sync") or {}
    if sync.get("status") in ("ok", "few") and sync.get("audio_lag_ms"):
        ms = sync["audio_lag_ms"]
        notes.append(
            f"Tiếng {'trễ' if ms > 0 else 'sớm'} {abs(ms)} ms so với hình"
            + (" (đã dịch về 0 trước khi chấm)" if sync.get("corrected") else "")
            + ("; mức này người xem nhận ra được (ITU-R BT.1359)." if sync.get("noticeable") else ".")
        )
    if out.get("visual_gated"):
        notes.append(
            f"Video có cạnh ngắn {result.get('short_side')} px, nhỏ hơn mức thấp nhất lúc huấn luyện: "
            "không xét hình, câu hỏi AI? chỉ dựa vào tiếng."
        )
    return {
        "model": primary,
        "ai": ai,
        "level": level,
        "ai_score": out["video"].get("ai"),
        "ai_threshold": out["thresholds"].get("ai"),
        "reasons": reasons,
        "segments": segs,
        "notes": notes,
        "agreement": agreement(result),
    }


def agreement(result):
    """Số model báo AI? trên số model có kết luận cho câu hỏi đó."""
    votes = {n: m["decision"].get("ai") for n, m in result["models"].items()}
    known = {n: v for n, v in votes.items() if v is not None}
    return {"flagged": sorted(n for n, v in known.items() if v), "total": len(known)}


def overlap(a, b):
    """Tổng thời gian giao của hai danh sách đoạn [s, e]."""
    return sum(max(0.0, min(x[1], y[1]) - max(x[0], y[0])) for x in a for y in b)


def length(spans):
    return sum(max(0.0, e - s) for s, e in spans)


def compare_truth(found, truth):
    """found: {tác vụ: [segment]}; truth: nhãn của mẫu tạo ở tab 2. → mỗi tác vụ một dòng."""
    rows = []
    for task in TASKS:
        true = [list(map(float, s)) for s in (truth or {}).get(TRUTH_KEYS[task]) or []]
        got = [[s["start"], s["end"]] for s in found.get(task, [])]
        if task not in found and not true:
            continue
        inter = overlap(true, got)
        union = length(true) + length(got) - inter
        if true and got:
            verdict = "bắt đúng chỗ" if inter > 0 else "báo sai chỗ"
        elif true:
            verdict = "bỏ sót"
        elif got:
            verdict = "báo nhầm"
        else:
            verdict = "đúng (không có gì)"
        rows.append(
            {
                "task": task,
                "truth": true,
                "found": got,
                "iou": inter / union if union > 0 else None,
                "covered": inter / length(true) if true else None,
                "verdict": verdict,
            }
        )
    return rows
