"""Demo: hình trực quan cho kết quả phân tích và cho mẫu giả vừa tạo.

Phân tích (tab "Kiểm tra video"):
- `timeline_figure`: hàng đầu = điểm AI? của mọi model (điểm − ngưỡng, > 0 = nghi ngờ); các hàng sau =
  từng đầu của model chính với đoạn vượt ngưỡng tô màu và nhãn thật (nếu có) gạch chéo.
- `keyframes`: ảnh vùng miệng tại điểm cao nhất của từng đoạn nghi ngờ (khung đỏ = hộp miệng).
- `audio_figure`: dạng sóng + phổ, tô đoạn giọng tổng hợp / lệch môi.
- `annotate_video`: video có viền màu và chú thích trong lúc phát tới đoạn nghi ngờ, thanh thời gian
  ở đáy (vạch trắng = vị trí đang phát).
Mẫu giả (tab "Tạo video giả"):
- `side_by_side`: gốc | giả cạnh nhau, viền đỏ ở đoạn bị sửa.
- `difference_figure`: mức khác biệt hình theo thời gian + bản đồ khác biệt ở frame khác nhiều nhất,
  phổ tiếng gốc / giả.
Chữ tiếng Việt vẽ bằng PIL với font DejaVu Sans của matplotlib (OpenCV không có dấu).
"""

from pathlib import Path

import numpy as np

from vnav_demo.explain import FPS, TASK_TEXT, TRUTH_KEYS, clock

COLORS = {"ai": "#c62828", "visual": "#c62828", "audio": "#6a1b9a", "mismatch": "#ef6c00"}
BGR = {"ai": (40, 40, 198), "visual": (40, 40, 198), "audio": (154, 27, 106), "mismatch": (0, 108, 239)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _font(size):
    from matplotlib import font_manager
    from PIL import ImageFont

    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def _text(image, items):
    """Vẽ chữ (có dấu) lên ảnh BGR. items: [(x, y, text, size, (b, g, r), nền hay không)]."""
    from PIL import Image, ImageDraw

    pil = Image.fromarray(image[:, :, ::-1])
    draw = ImageDraw.Draw(pil)
    for x, y, text, size, color, boxed in items:
        font = _font(size)
        if boxed:
            box = draw.textbbox((x, y), text, font=font)
            draw.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=tuple(int(c) for c in color[::-1]))
    return np.asarray(pil)[:, :, ::-1].copy()


def _shade(ax, spans, color, hatch=None, alpha=0.25, label=None):
    for i, (a, b) in enumerate(spans):
        style = {"facecolor": color, "alpha": alpha} if hatch is None else {
            "facecolor": "none", "edgecolor": color, "hatch": hatch}
        ax.axvspan(a, b, lw=0, label=label if i == 0 else None, **style)


def timeline_figure(result, found, truth=None):
    plt = _plt()
    primary = result["models"][found["model"]]
    tasks = [t for t in ("visual", "audio", "mismatch") if t in primary["frames"]]
    fig, axes = plt.subplots(1 + len(tasks), 1, figsize=(12, 1.9 * (1 + len(tasks))), sharex=True)
    axes = np.atleast_1d(axes)
    duration = result["duration_s"]
    ax = axes[0]
    for name, out in result["models"].items():
        curve, thr = out["frames"].get("ai"), out["thresholds"].get("ai")
        if curve is None or thr is None:
            continue
        lw = 2.2 if name == found["model"] else 1.0
        ax.plot(np.arange(len(curve)) / FPS, np.asarray(curve) - thr, lw=lw, label=out.get("label", name))
    _shade(ax, (truth or {}).get(TRUTH_KEYS["ai"]) or [], "#c62828", hatch="///", label="nhãn thật")
    ax.axhline(0, color="#444", lw=0.8, ls="--")
    ax.set_ylabel("AI?\nđiểm − ngưỡng")
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.set_title("Điểm theo thời gian: trên vạch đứt = vượt ngưỡng (nghi ngờ). Tô màu = đoạn "
                 f"{primary.get('label', found['model'])} chỉ ra; gạch chéo = đoạn bị sửa thật", fontsize=10)
    for ax, task in zip(axes[1:], tasks):
        curve = np.asarray(primary["frames"][task])
        thr = primary["thresholds"].get(task)
        t = np.arange(len(curve)) / FPS
        ax.plot(t, curve, color=COLORS[task], lw=1.6)
        if thr is not None:
            ax.axhline(thr, color="#444", lw=0.8, ls="--")
        _shade(ax, [(s["start"], s["end"]) for s in found["segments"].get(task, [])], COLORS[task])
        _shade(ax, (truth or {}).get(TRUTH_KEYS[task]) or [], "#222", hatch="///")
        ax.set_ylabel(f"{TASK_TEXT[task][0]}\n({primary.get('label', '')})", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xlim(0, max(duration, 0.04))
    axes[-1].set_xlabel("thời gian (giây)")
    fig.tight_layout()
    return fig


def _frames(video, max_side=720, sample_rate=48000):
    from vn_av_df.data.media import decode

    return decode(video, max_duration=61, max_side=max_side, sample_rate=sample_rate)


def _box(result, index, shape):
    """Hộp miệng [x0, y0, x1, y1] (pixel của frame shape) tại frame index; None nếu không có."""
    boxes = result.get("mouth_boxes")
    if boxes is None or index >= len(boxes) or boxes[index][2] <= 0:
        return None
    h, w = shape[:2]
    scale = max(h, w) / min(max(h, w), result.get("decode_side") or 640)
    cx, cy, side = boxes[index] * scale
    return [int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)]


def keyframes(result, found, video=None, limit=6):
    """→ [(ảnh RGB, chú thích)] tại điểm cao nhất của mỗi đoạn nghi ngờ (ưu tiên đầu visual)."""
    import cv2

    items = []
    for reason in found["reasons"]:
        for seg in reason["segments"]:
            items.append((reason["task"], seg))
    items.sort(key=lambda x: (x[0] != "visual", -x[1]["peak"]))
    items = items[:limit]
    if not items:
        return []
    frames = _frames(video or result["video"])["frames"]
    out = []
    for task, seg in items:
        i = min(len(frames) - 1, int(round(seg["peak_t"] * FPS)))
        image = frames[i].copy()
        box = _box(result, i, image.shape)
        if box is not None:
            x0, y0, x1, y1 = box
            side = x1 - x0
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            cv2.rectangle(image, (x0, y0), (x1, y1), BGR[task], max(2, image.shape[0] // 240))
            half = int(side * 1.6)
            a, b = max(0, cy - half), min(image.shape[0], cy + half)
            c, d = max(0, cx - half), min(image.shape[1], cx + half)
            image = image[a:b, c:d]
        image = cv2.resize(image, (320, int(320 * image.shape[0] / max(1, image.shape[1]))))
        caption = (f"{clock(seg['peak_t'])} · {TASK_TEXT[task][0]} · đoạn {clock(seg['start'])}-"
                   f"{clock(seg['end'])} · điểm {seg['peak']:.3f}")
        out.append((image[:, :, ::-1], caption))
    return out


def spectrogram(pcm, rate, hop=0.01, win=0.025):
    n, h = int(rate * win), int(rate * hop)
    if len(pcm) < n:
        pcm = np.pad(pcm, (0, n - len(pcm)))
    frames = np.lib.stride_tricks.sliding_window_view(pcm, n)[::h] * np.hanning(n)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return 10 * np.log10(power.T + 1e-10), np.fft.rfftfreq(n, 1 / rate)


def audio_figure(video, found, truth=None, rate=16000):
    from vn_av_df.data.media import decode_audio

    plt = _plt()
    pcm = decode_audio(video, rate)
    t = np.arange(len(pcm)) / rate
    spec, freqs = spectrogram(pcm, rate)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    a1.plot(t, pcm, lw=0.4, color="#333")
    a1.set_ylabel("dạng sóng")
    a2.imshow(spec, origin="lower", aspect="auto", cmap="magma",
              extent=[0, len(pcm) / rate, freqs[0] / 1000, freqs[-1] / 1000], vmin=spec.max() - 80)
    a2.set_ylabel("tần số (kHz)")
    a2.set_xlabel("thời gian (giây)")
    for task in ("audio", "mismatch"):
        spans = [(s["start"], s["end"]) for s in found["segments"].get(task, [])]
        for ax in (a1, a2):
            _shade(ax, spans, COLORS[task], alpha=0.3 if ax is a1 else 0.0,
                   label=TASK_TEXT[task][0] if ax is a1 else None)
        for s in spans:
            a2.axvline(s[0], color=COLORS[task], lw=1.5)
            a2.axvline(s[1], color=COLORS[task], lw=1.5)
    _shade(a1, (truth or {}).get(TRUTH_KEYS["audio"]) or [], "#222", hatch="///", label="tiếng bị sửa thật")
    if a1.get_legend_handles_labels()[0]:
        a1.legend(loc="upper right", fontsize=8, ncol=3)
    a1.set_title("Tiếng: đoạn tô / kẻ vạch = đoạn model chỉ ra", fontsize=10)
    fig.tight_layout()
    return fig


def _bar(width, duration, spans, t, height=18):
    """Thanh thời gian (BGR): nền xám, đoạn nghi ngờ theo màu, vạch trắng = vị trí đang phát."""
    bar = np.full((height, width, 3), 60, np.uint8)
    rank = {"mismatch": 0, "audio": 1, "ai": 2, "visual": 3}  # đoạn hình vẽ sau cùng (nằm trên)
    for task, a, b in sorted(spans, key=lambda s: rank.get(s[0], 0)):
        x0, x1 = int(a / duration * width), max(int(a / duration * width) + 1, int(b / duration * width))
        bar[:, x0:x1] = BGR[task]
    x = min(width - 1, int(t / duration * width))
    bar[:, max(0, x - 1) : x + 2] = 255
    return bar


def annotate_video(result, found, output, video=None, crf=20):
    """Video phân tích có chú thích: viền + nhãn khi đang ở đoạn nghi ngờ, hộp miệng ở đoạn visual."""
    import cv2

    from vn_av_df.data.render import encode

    media = _frames(video or result["video"])
    frames, pcm = media["frames"], media["pcm"]
    duration = len(frames) / FPS
    spans = []
    for reason in found["reasons"]:
        for s in reason["segments"]:
            spans.append((reason["task"], s["start"], s["end"]))
    out = []
    for i, frame in enumerate(frames):
        t = i / FPS
        image = frame.copy()
        active = [task for task, a, b in spans if a <= t < b]
        h, w = image.shape[:2]
        thick = max(4, h // 90)
        if active:
            color = BGR[active[0]]
            cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, thick)
            if "visual" in active:
                box = _box(result, i, image.shape)
                if box is not None:
                    cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), BGR["visual"], max(2, h // 240))
            text = " + ".join(TASK_TEXT[a][0] for a in dict.fromkeys(active))
            image = _text(image, [(thick + 8, thick + 6, f"⚠ {text}", max(16, h // 22), (255, 255, 255), True)])
        verdict = {"ai": "CÓ DẤU HIỆU AI", "suspect": "NGHI NGỜ, CẦN XEM THÊM"}.get(
            found.get("level", "ai" if found["ai"] else "clean"), "KHÔNG THẤY DẤU HIỆU AI")
        image = _text(image, [(thick + 8, h - thick - max(16, h // 26) - 30, f"{clock(t)} · {verdict}",
                               max(14, h // 30), (255, 255, 255), True)])
        out.append(np.vstack([image, _bar(w, duration, spans, t)]))
    encode(out, pcm, output, crf)
    return Path(output)


def side_by_side(real, fake, label, output, crf=20):
    """Gốc | giả cạnh nhau (tiếng của bản giả), viền đỏ phía bản giả trong đoạn bị sửa."""
    import cv2

    from vn_av_df.data.render import encode

    a = _frames(real, max_side=480)["frames"]
    fake_media = _frames(fake, max_side=480)
    b, pcm = fake_media["frames"], fake_media["pcm"]
    n = min(len(a), len(b))
    edited = [(k, s, e) for k in ("visual", "audio") for s, e in label.get(TRUTH_KEYS[k]) or []]
    out = []
    for i in range(n):
        t = i / FPS
        left, right = a[i].copy(), b[i]
        if right.shape != left.shape:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))
        right = right.copy()
        h, w = left.shape[:2]
        active = [k for k, s, e in edited if s <= t < e]
        if active:
            cv2.rectangle(right, (0, 0), (w - 1, h - 1), BGR[active[0]], max(4, h // 80))
        size = max(14, h // 22)
        left = _text(left, [(10, 8, "GỐC", size, (255, 255, 255), True)])
        tag = "GIẢ" + (" · đang sửa: " + " + ".join({"visual": "hình", "audio": "tiếng"}[k] for k in active) if active else "")
        right = _text(right, [(10, 8, tag, size, (255, 255, 255), True)])
        row = np.hstack([left, right])
        out.append(np.vstack([row, _bar(row.shape[1], n / FPS, [(k, s, e) for k, s, e in edited], t)]))
    encode(out, pcm, output, crf)
    return Path(output)


def difference_figure(real, fake, label):
    """Khác biệt hình (theo thời gian + bản đồ ở frame khác nhiều nhất) và phổ tiếng gốc / giả."""
    plt = _plt()
    ra, fa = _frames(real, max_side=360, sample_rate=16000), _frames(fake, max_side=360, sample_rate=16000)
    n = min(len(ra["frames"]), len(fa["frames"]))
    diff = np.abs(ra["frames"][:n].astype(np.int16) - fa["frames"][:n].astype(np.int16)).mean(-1)
    per_frame = diff.reshape(n, -1).mean(1)
    k = int(per_frame.argmax())
    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.3, 1.3])
    ax = fig.add_subplot(grid[0, :])
    ax.plot(np.arange(n) / FPS, per_frame, color="#c62828")
    _shade(ax, label.get(TRUTH_KEYS["visual"]) or [], "#c62828", label="hình bị sửa")
    _shade(ax, label.get(TRUTH_KEYS["audio"]) or [], "#6a1b9a", hatch="///", label="tiếng bị sửa")
    ax.set_ylabel("khác biệt hình\n(TB tuyệt đối)")
    ax.set_xlabel("thời gian (giây)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Bản giả khác bản gốc ở đâu", fontsize=10)
    for j, (img, title) in enumerate(((ra["frames"][k], f"gốc · {clock(k / FPS)}"),
                                       (fa["frames"][k], f"giả · {clock(k / FPS)}"))):
        a = fig.add_subplot(grid[1, j])
        a.imshow(img[:, :, ::-1])
        a.set_title(title, fontsize=9)
        a.axis("off")
    a = fig.add_subplot(grid[1, 2])
    a.imshow(diff[k], cmap="inferno")
    a.set_title("bản đồ khác biệt (sáng = khác nhiều)", fontsize=9)
    a.axis("off")
    for j, (media, title) in enumerate(((ra, "phổ tiếng gốc"), (fa, "phổ tiếng giả"))):
        a = fig.add_subplot(grid[2, j])
        spec, freqs = spectrogram(media["pcm"], 16000)
        a.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=spec.max() - 80,
                 extent=[0, len(media["pcm"]) / 16000, 0, freqs[-1] / 1000])
        for s, e in label.get(TRUTH_KEYS["audio"]) or []:
            a.axvline(s, color="w", lw=1.2)
            a.axvline(e, color="w", lw=1.2)
        a.set_title(title, fontsize=9)
        a.set_ylabel("kHz", fontsize=8)
    a = fig.add_subplot(grid[2, 2])
    m = min(len(ra["pcm"]), len(fa["pcm"]))
    a.plot(np.arange(m) / 16000, np.abs(ra["pcm"][:m] - fa["pcm"][:m]), lw=0.4, color="#6a1b9a")
    a.set_title("khác biệt dạng sóng", fontsize=9)
    fig.tight_layout()
    return fig
