"""Giao diện demo (Gradio, một màn hình, nền tối). Mỗi chế độ = cột điều khiển + kết luận bên trái, kết quả
chi tiết chia tab con bên phải (không phải cuộn).

Trên Kaggle chạy thành 3 notebook (đĩa một phiên không chứa đủ detector + 12 công cụ, xem
tools/make_notebook.py), mỗi notebook một `mode`:
- "detect": kiểm tra video. Kết luận của M3-R kèm lý do, video có chú thích đoạn nghi ngờ, bảng so mọi
  model × 4 câu hỏi, đoạn có vấn đề, timeline, ảnh vùng miệng, phổ tiếng; nạp file nhãn JSON (tạo ở hai
  notebook kia) để so đoạn model chỉ ra với đoạn bị sửa thật.
- "lipsync": ④ source, ⑤ donor, ⑥ both bước 2 (vẽ môi theo mẫu ③ voice partial của notebook hệ giọng).
- "voice": ② sham, ③ voice, trễ tiếng.
- "all": cả hai chế độ trong một app (chạy local), ⑥ both một bước, nút gửi mẫu giả sang Kiểm tra.
"""

import html
import json
import tempfile
import time
from pathlib import Path

from vnav_demo.explain import TASK_TEXT, TASKS, clock, compare_truth, findings

CELL_CHOICES = {
    "② sham: giữ hình, thay bằng tiếng THẬT khác (không AI, chỉ lệch môi)": "sham",
    "③ voice: giữ hình, thay tiếng bằng giọng AI": "voice",
    "④ source: vẽ lại môi theo tiếng gốc": "source",
    "⑤ donor: vẽ lại môi theo tiếng thật khác": "donor",
    "⑥ both: sửa một cụm thành giọng AI rồi vẽ môi theo": "both",
    "⑥ both (bước 2): vẽ môi theo mẫu ③ voice partial": "both2",
    "Trễ tiếng (video thật, không AI)": "delay",
}
MODE_CELLS = {
    "lipsync": ["source", "donor", "both2"],
    "voice": ["voice", "sham", "delay"],
    "all": ["sham", "voice", "source", "donor", "both", "delay"],
}
CELL_TEXT = {
    "sham": "Tiếng được thay bằng tiếng thật của một bản ghi khác. Không có AI: đáp án đúng là KHÔNG AI, dù tiếng lệch môi.",
    "voice": "Hình giữ nguyên; tiếng là giọng AI nhân bản từ chính người nói.",
    "source": "Tiếng giữ nguyên; môi được công cụ lip-sync vẽ lại theo chính tiếng đó.",
    "donor": "Môi được vẽ lại theo một đoạn tiếng thật khác: lời nói mới, môi khớp tiếng.",
    "both": "Một cụm từ được đổi bằng giọng AI, rồi môi được vẽ lại theo tiếng đã sửa.",
    "both2": ("Bước 2 của ⑥: video là mẫu ③ voice partial (tạo ở notebook hệ giọng) kèm file nhãn JSON của nó; "
              "môi được vẽ lại theo tiếng đã sửa, nhãn ghép thành ô ⑥."),
    "delay": "Video thật, chỉ dịch tiếng chậm lại. Không có AI: đáp án đúng là KHÔNG AI.",
}
# Một màn hình: thanh nút trên cùng đổi chế độ; mỗi chế độ = cột điều khiển + khung kết quả có tab con.
CELL_NEEDS = {  # ô nhập nào dùng cho kiểu mẫu nào (các ô khác ẩn đi)
    "generator": {"source", "donor", "both", "both2"},
    "voice_label": {"both2"},
    "voice": {"voice", "both"},
    "text": {"voice", "both"},
    "donor": {"sham", "donor"},
    "delay": {"delay"},
    "span": {"sham", "voice", "source", "donor", "both"},
}
CSS = """
.gradio-container {max-width:1500px !important}
#brand {display:flex;align-items:baseline;gap:14px;margin:4px 0 2px 0}
#brand h1 {margin:0;font-size:22px;letter-spacing:.5px}
#brand h1 b {color:#ff8a3d}
#brand span {color:#9a9aa3;font-size:13px}
#help {max-width:420px;margin-left:auto}
#verdict {max-height:calc(100vh - 420px);min-height:180px;overflow-y:auto}
#answer {max-height:230px;overflow-y:auto}
.verdict {border-radius:14px;padding:14px 18px;font-size:14px;line-height:1.55;border:1px solid #2c2c33;
          background:#17171c}
.verdict h2 {margin:0 0 8px 0;font-size:22px;letter-spacing:.3px}
.bad {border-left:5px solid #ff5a3d;box-shadow:0 0 28px rgba(255,90,61,.18)} .bad h2 {color:#ff7a5c}
.good {border-left:5px solid #3ccf7e;box-shadow:0 0 28px rgba(60,207,126,.14)} .good h2 {color:#5fe39a}
.warn {border-left:5px solid #f5b83d;box-shadow:0 0 28px rgba(245,184,61,.16)} .warn h2 {color:#ffcc66}
.chips {display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 8px 0}
.chip {background:#22222a;border:1px solid #33333d;border-radius:999px;padding:3px 10px;font-size:12.5px;color:#d6d6dc}
.chip b {color:#ffb37a}
.reason {margin:4px 0;padding:6px 10px;border-radius:8px;background:#1f1f26}
.empty {color:#8a8a93;border:1px dashed #33333d;border-radius:14px;padding:26px;text-align:center}
.cmp {border-collapse:collapse;width:100%;font-size:13.5px}
.cmp th,.cmp td {border:1px solid #2e2e36;padding:6px 8px;text-align:center}
.cmp th {background:#1c1c22;color:#c9c9d1}
.cmp td.n {text-align:left;font-weight:600}
.hit {background:rgba(255,90,61,.16)} .ok {background:rgba(60,207,126,.10)} .na {color:#77777f}
.seg {margin:4px 0 10px 0;padding-left:18px}
small {color:#9a9aa3}
"""
# Kaggle/gradio.live mở theo theme máy người xem: ép nền tối cho đồng bộ với hình.
DARK_JS = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.href = url.href;
  }
}
"""
EMPTY_DETECT = "<div class='empty'>Tải video lên bên trái rồi bấm <b>Phân tích</b>.<br>Kết luận, lý do và các số chính hiện ở đây.</div>"
EMPTY_FAKE = "<div class='empty'>Chọn video thật và kiểu mẫu bên trái rồi bấm <b>Tạo video</b>.<br>Đáp án (đoạn nào bị sửa) hiện ở đây.</div>"
HELP = """
**M3-R** (model chính) trả lời riêng ba câu hỏi: *môi có bị vẽ lại*, *giọng có phải AI*, *tiếng có khớp môi*.
Điểm **AI?** = điểm cao hơn trong hai câu đầu. Video **có AI** khi AI? vượt ngưỡng của nó; AI? chưa tới nhưng một câu riêng vượt ngưỡng riêng thì báo **nghi ngờ, cần xem thêm**. Tiếng lệch môi một mình chỉ là ghi chú, không đủ để kết luận AI.

- **Tổng quan**: video có viền màu ở đoạn nghi ngờ (thanh đáy = dòng thời gian) và kết luận.
- **Đoạn & thời gian**: các đoạn vượt ngưỡng theo từng câu hỏi và đường điểm theo thời gian.
- **So model**: mọi model × 4 câu hỏi, mỗi ô = điểm / ngưỡng (FPR 5 % trên video không AI của validation).
- **Miệng & tiếng**: ảnh vùng miệng ở chỗ nghi ngờ nhất, phổ tiếng.
- **Đáp án**: chỉ có khi có nhãn thật (file JSON tải từ notebook tạo giả, nạp ở mục *Nhãn thật* bên trái);
  so đoạn model chỉ ra với đoạn bị sửa thật.
- **Tạo giả** chia hai notebook: *lip-sync* (④ source, ⑤ donor, ⑥ both bước 2) và *hệ giọng* (③ voice,
  ② sham, trễ tiếng). ⑥ both: tạo ③ voice partial ở notebook hệ giọng, tải video + nhãn JSON, đưa sang
  notebook lip-sync chọn "⑥ both (bước 2)".

Điểm là mức nghi ngờ, không phải xác suất đã hiệu chỉnh. Video dưới 360p: M3-R bỏ phần hình, chỉ chấm tiếng.
Chỉ dùng video của mình hoặc đã được phép; link công khai trong lúc phiên chạy, tắt khi xong.
"""


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def chips(result, primary):
    """Các số chính của lần chấm, gói trên một dòng."""
    sync = result.get("sync") or {}
    lag = sync.get("audio_lag_ms")
    items = [f"dài <b>{result.get('duration_s', 0):.1f} s</b>",
             f"cạnh ngắn <b>{result.get('short_side', '-')} px</b>"]
    if lag is not None:
        items.append(f"lệch tiếng-hình <b>{lag:+.0f} ms</b> ({'đã sửa' if sync.get('corrected') else 'giữ nguyên'})")
    if primary.get("visual_gated"):
        items.append("<b>dưới 360p</b>: bỏ hình, chỉ chấm tiếng")
    return "<div class='chips'>" + "".join(f"<span class='chip'>{i}</span>" for i in items) + "</div>"


LEVELS = {
    "ai": ("CÓ DẤU HIỆU AI", "bad"),
    "suspect": ("NGHI NGỜ, CẦN XEM THÊM", "warn"),
    "clean": ("KHÔNG THẤY DẤU HIỆU AI", "good"),
}


def verdict_html(found, result):
    primary = result["models"][found["model"]]
    flagged, total = len(found["agreement"]["flagged"]), found["agreement"]["total"]
    level = found.get("level", "ai" if found["ai"] else "clean")
    head, css = LEVELS[level]
    score = (f"<span class='chip'>{html.escape(primary['label'])}: AI? <b>{fmt(found['ai_score'])}</b>"
             f" / ngưỡng {fmt(found['ai_threshold'])}</span><span class='chip'><b>{flagged}/{total}</b> model báo AI</span>")
    lines = [f"<h2>{head}</h2>", f"<div class='chips'>{score}</div>", chips(result, primary)]
    for r in found["reasons"]:
        when = ", ".join(f"{clock(s['start'])}-{clock(s['end'])}" for s in r["segments"]) or "rải rác, không thành đoạn"
        prefix = "Ghi chú" if r.get("note_only") else ("Nghi ngờ" if level == "suspect" else "Lý do")
        lines.append(f"<div class='reason'>{prefix}: <b>{r['title']}</b> ({r['text']}), điểm {fmt(r['score'])} ≥ "
                     f"ngưỡng {fmt(r['threshold'])}; ở {when}</div>")
    for note in found["notes"]:
        lines.append(f"<div class='reason'>{html.escape(note)}</div>")
    return f"<div class='verdict {css}'>{''.join(lines)}</div>"


def comparison_html(result):
    rows = ["<table class='cmp'><tr><th>Model</th>"
            + "".join(f"<th>{TASK_TEXT[t][0]}</th>" for t in TASKS) + "</tr>"]
    for name, out in result["models"].items():
        cells = [f"<td class='n'>{html.escape(out['label'])}</td>"]
        for task in TASKS:
            score, thr, dec = out["video"].get(task), out["thresholds"].get(task), out["decision"].get(task)
            if score is None:
                cells.append("<td class='na'>-</td>")
            elif dec is None:
                cells.append(f"<td class='na'>{fmt(score)}<br><small>chưa có ngưỡng</small></td>")
            else:
                mark = "⚠ nghi ngờ" if dec else "bình thường"
                cells.append(f"<td class='{'hit' if dec else 'ok'}'>{fmt(score)} / {fmt(thr)}<br><small>{mark}</small></td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    rows.append("</table><small>Mỗi ô: điểm video / ngưỡng (FPR 5% trên video không có AI của validation). "
                "Model chỉ có một điểm được chấm ở mọi câu hỏi; câu hỏi nó không được thiết kế để trả lời "
                "chỉ để tham khảo.</small>")
    return "".join(rows)


def segments_html(found, result):
    primary = result["models"][found["model"]]
    parts = [f"<b>Đoạn có vấn đề theo {html.escape(primary['label'])}</b> (điểm frame ≥ ngưỡng, gộp khe < 0,12 s, bỏ đoạn < 0,2 s):"]
    any_seg = False
    for task in ("visual", "audio", "mismatch"):
        segs = found["segments"].get(task) or []
        if not segs:
            continue
        any_seg = True
        items = "".join(f"<li>{clock(s['start'])} → {clock(s['end'])} ({s['end'] - s['start']:.1f} s), "
                        f"cao nhất {fmt(s['peak'])} lúc {clock(s['peak_t'])}</li>" for s in segs)
        parts.append(f"<div><b>{TASK_TEXT[task][0]}</b>: {TASK_TEXT[task][1]}<ul class='seg'>{items}</ul></div>")
    if not any_seg:
        parts.append("<br>Không có đoạn nào vượt ngưỡng.")
    parts.append("<small>Điểm frame được gộp top-5 thành điểm video; so frame với ngưỡng video là cách chỉ chỗ gần đúng.</small>")
    return "".join(parts)


def truth_html(found, truth):
    if not truth:
        return "<div class='empty'>Video này không có nhãn thật. Nạp file nhãn JSON (tải từ notebook tạo giả) ở mục <b>Nhãn thật</b> bên trái để so.</div>"
    rows = compare_truth(found["segments"], truth)
    good = {"bắt đúng chỗ", "đúng (không có gì)"}
    body = "".join(
        f"<tr class='{'ok' if r['verdict'] in good else 'hit'}'><td class='n'>{TASK_TEXT[r['task']][0]}</td>"
        f"<td>{', '.join(f'{clock(a)}-{clock(b)}' for a, b in r['truth']) or 'không'}</td>"
        f"<td>{', '.join(f'{clock(a)}-{clock(b)}' for a, b in r['found']) or 'không'}</td>"
        f"<td>{fmt(r['iou'], 2)}</td><td>{r['verdict']}</td></tr>"
        for r in rows
    )
    expected = "CÓ AI" if truth.get("label") else "KHÔNG AI"
    right = bool(found["ai"]) == bool(truth.get("label"))
    return (f"<b>So với nhãn thật</b> (mẫu tạo ở tab 2, đáp án: {expected}; detector "
            f"{'ĐÚNG' if right else 'SAI'}):<table class='cmp'><tr><th>Câu hỏi</th><th>Đoạn bị sửa thật</th>"
            f"<th>Đoạn model chỉ ra</th><th>IoU</th><th>Đánh giá</th></tr>{body}</table>")


def label_html(label):
    cell = label.get("cell")
    spans = {k: label.get(v) or [] for k, v in (("hình", "visual_fake_intervals"), ("tiếng", "audio_fake_intervals"),
                                                 ("lệch môi", "av_mismatch_intervals"))}
    where = "".join(f"<li><b>{k}</b>: {', '.join(f'{clock(a)}-{clock(b)}' for a, b in v) or 'không'}</li>" for k, v in spans.items())
    extra = []
    if label.get("generator"):
        extra.append(f"công cụ lip-sync: <b>{label['generator']}</b>")
    if label.get("voice_method"):
        extra.append(f"hệ giọng: <b>{label['voice_method']}</b>")
    if label.get("edit"):
        e = label["edit"]
        extra.append(f"cụm sửa: “{html.escape(e.get('old', ''))}” → “{html.escape(e.get('new', ''))}”")
    if label.get("delay_ms") is not None:
        extra.append(f"trễ tiếng {label['delay_ms']} ms")
    kind = "cả clip" if label.get("kind") == "full" else "một đoạn"
    answer = "CÓ AI" if label.get("label") else "KHÔNG AI"
    return (f"<div class='verdict {'bad' if label.get('label') else 'good'}'><h2>Đáp án: {answer}</h2>"
            f"{html.escape(CELL_TEXT.get(cell, cell or ''))} Sửa {kind}.<br>{' · '.join(extra)}"
            f"<ul class='seg'>{where}</ul></div>")


def build_app(cfg, detector, generators, voices, work=None, mode="all"):
    """mode: "detect" | "lipsync" | "voice" | "all" (xem đầu file). detector = None khi mode không kiểm tra."""
    import gradio as gr
    import matplotlib.pyplot as plt

    from vnav_demo import visual
    from vnav_demo.fake import both_from_voice, delay_audio, generate_one
    from vnav_demo.media import normalize

    work = Path(work or tempfile.mkdtemp(prefix="vnav-app-"))
    detecting, faking = mode in ("detect", "all"), mode in ("lipsync", "voice", "all")
    cells = [label for label, cell in CELL_CHOICES.items() if cell in MODE_CELLS.get(mode, [])]

    def analyze(video, align, truth, progress=gr.Progress()):
        if not video:
            raise gr.Error("Chưa có video")
        folder = work / f"detect-{int(time.time() * 1000)}"
        progress(0.05, desc="Chuẩn hoá, đo độ lệch, trích đặc trưng (AV-HuBERT, XLS-R, miệng)...")
        try:
            result = detector.analyze(video, (), folder, align=align)
        except Exception as exc:  # lỗi đầu vào (không thấy mặt, không có tiếng...) hiện cho người dùng
            raise gr.Error(f"Không phân tích được: {exc}") from exc
        found = findings(result)
        progress(0.6, desc="Vẽ kết quả...")
        annotated = visual.annotate_video(result, found, folder / "annotated.mp4")
        report = folder / "report.json"
        report.write_text(json.dumps(
            {"findings": found, "truth": truth, "sync": result["sync"], "duration_s": result["duration_s"],
             "models": {n: {k: v for k, v in m.items() if k != "frames"} for n, m in result["models"].items()}},
            ensure_ascii=False, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
            encoding="utf-8")
        with plt.style.context("dark_background"):  # hình cùng nền tối với giao diện
            figures = (visual.timeline_figure(result, found, truth), visual.audio_figure(result["video"], found, truth))
        return (
            verdict_html(found, result),
            str(annotated),
            comparison_html(result),
            segments_html(found, result),
            truth_html(found, truth),
            figures[0],
            visual.keyframes(result, found),
            figures[1],
            str(report),
        )

    def read_label(file):
        if not file:
            return None
        try:
            return json.loads(Path(getattr(file, "name", file)).read_text(encoding="utf-8"))
        except Exception as exc:
            raise gr.Error(f"File nhãn không đọc được: {exc}") from exc

    def load_truth(file):
        """Nhãn JSON tải về từ notebook tạo giả → nhãn thật; mẫu trễ tiếng thì tắt sửa độ lệch."""
        label = read_label(file)
        return label, (label or {}).get("cell") != "delay"

    def make_fake(video, cell_label, kind, generator, voice, start, end, text, donor, delay_ms, voice_label,
                  progress=gr.Progress()):
        if not video:
            raise gr.Error("Chưa có video")
        cell = CELL_CHOICES[cell_label]
        folder = work / f"fake-{int(time.time() * 1000)}"
        progress(0.05, desc="Chuẩn hoá video...")
        source = normalize(video, folder / "source.mp4")
        progress(0.15, desc="Đang tạo (lip-sync / TTS có thể mất vài phút)...")
        try:
            if cell == "delay":
                path, label = delay_audio(cfg, source, int(delay_ms), folder / "fake.mp4")
            elif cell == "both2":
                previous = read_label(voice_label)
                if previous is None:
                    raise ValueError("Cần file nhãn JSON của mẫu ③ voice partial")
                path, label = both_from_voice(cfg, source, previous, generator, kind, folder / "fake.mp4")
            else:
                span = (float(start), float(end)) if start is not None and end else None
                path, label = generate_one(
                    cfg, source, cell, kind=kind, generator=generator, voice=voice, span=span,
                    new_text=(text or "").strip() or None, donor=getattr(donor, "name", donor),
                    output=folder / "fake.mp4",
                )
        except Exception as exc:
            raise gr.Error(f"Không tạo được: {exc}") from exc
        progress(0.8, desc="Ghép gốc | giả và vẽ khác biệt...")
        pair = visual.side_by_side(source, path, label, folder / "side_by_side.mp4")
        with plt.style.context("dark_background"):
            difference = visual.difference_figure(source, path, label)
        return (str(pair), str(path), str(Path(path).with_suffix(".json")), label_html(label), difference, label,
                {"video": str(path), "truth": label})

    def fields_for(cell_label, kind):
        """Chỉ hiện ô nhập mà kiểu mẫu đang chọn cần."""
        cell = CELL_CHOICES[cell_label]
        show = {k: cell in cells_ for k, cells_ in CELL_NEEDS.items()}
        partial = show["span"] and kind == "partial"
        return (gr.update(visible=show["generator"]), gr.update(visible=show["voice"]),
                gr.update(visible=show["text"]), gr.update(visible=show["donor"]),
                gr.update(visible=show["delay"]), gr.update(visible=show["span"] or cell == "both2"),
                gr.update(visible=partial), gr.update(visible=partial),
                gr.update(visible=show["voice_label"]), f"<small>{html.escape(CELL_TEXT[cell])}</small>")

    subtitle = {"detect": "kiểm tra video · M3-R và các baseline", "lipsync": "tạo mẫu giả · công cụ lip-sync",
                "voice": "tạo mẫu giả · hệ giọng AI", "all": "phát hiện và tạo lip-sync deepfake tiếng Việt"}[mode]
    theme = gr.themes.Base(primary_hue=gr.themes.colors.orange, neutral_hue=gr.themes.colors.zinc,
                           font=[gr.themes.GoogleFont("Inter"), "sans-serif"])
    with gr.Blocks(title="VN-AV-DF demo", css=CSS, theme=theme, js=DARK_JS) as app:
        last = gr.State({})
        with gr.Row(equal_height=True):
            gr.HTML(f"<div id='brand'><h1>VN-AV-DF · <b>Deepfake Lab</b></h1><span>{subtitle}</span></div>")
            with gr.Accordion("ⓘ Cách đọc kết quả", open=False, elem_id="help"):
                gr.Markdown(HELP)
        with gr.Tabs() as tabs:
            # ---------------------------------------------------------------- kiểm tra
            with gr.Tab("🔍 Kiểm tra video", id="detect", visible=detecting):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        target = gr.Video(label="Video cần kiểm tra (≤ 60 s, một người nói, thấy rõ mặt)", height=210)
                        with gr.Row(equal_height=True):
                            align = gr.Checkbox(value=True, label="Sửa lệch tiếng-hình trước khi chấm", scale=3)
                            run_detect = gr.Button("Phân tích", variant="primary", scale=2)
                        verdict = gr.HTML(EMPTY_DETECT, elem_id="verdict")
                        with gr.Accordion("Nhãn thật (file JSON từ notebook tạo giả)", open=False):
                            truth_file = gr.File(label="Nạp file nhãn .json", file_types=[".json"], height=90)
                            truth = gr.JSON(value=None, show_label=False)
                    with gr.Column(scale=7):
                        with gr.Tabs() as views:
                            with gr.Tab("Tổng quan", id="overview"):
                                annotated = gr.Video(label="Viền màu + nhãn = đoạn nghi ngờ; thanh đáy = dòng thời gian",
                                                     height=430)
                            with gr.Tab("Đoạn & thời gian", id="time"):
                                timeline = gr.Plot(show_label=False, format="png")
                                segs = gr.HTML()
                            with gr.Tab("So model", id="models"):
                                compare = gr.HTML()
                            with gr.Tab("Miệng & tiếng", id="mouth"):
                                gallery = gr.Gallery(label="Vùng miệng tại chỗ nghi ngờ nhất (khung = hộp miệng)",
                                                     columns=6, height=190, format="png")
                                audio = gr.Plot(show_label=False, format="png")
                            with gr.Tab("Đáp án", id="truth"):
                                versus = gr.HTML(truth_html(None, None))
                            with gr.Tab("Báo cáo", id="report"):
                                report = gr.File(label="Báo cáo đầy đủ (JSON): kết luận, đoạn, điểm mọi model")
            # ---------------------------------------------------------------- tạo giả
            with gr.Tab("🎭 Tạo video giả", id="fake", visible=faking):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        real = gr.Video(label="Video thật (≤ 60 s, một người nói, thấy rõ mặt)", height=170)
                        first = cells[0] if cells else list(CELL_CHOICES)[0]
                        with gr.Row(equal_height=True):
                            cell = gr.Dropdown(cells or list(CELL_CHOICES), value=first, label="Kiểu mẫu", scale=4)
                            run_fake = gr.Button("Tạo video", variant="primary", scale=1, min_width=100)
                        cell_text = gr.HTML(f"<small>{html.escape(CELL_TEXT[CELL_CHOICES[first]])}</small>")
                        with gr.Row():
                            generator = gr.Dropdown(generators, value=generators[0] if generators else None,
                                                    label="Công cụ lip-sync")
                            voice = gr.Dropdown(voices, value=voices[0] if voices else None, label="Hệ giọng AI")
                        voice_label = gr.File(label="Nhãn JSON của mẫu ③ voice partial (từ notebook hệ giọng)",
                                              file_types=[".json"], height=90)
                        with gr.Row():
                            kind = gr.Radio(["full", "partial"], value="partial", label="Cả clip / một đoạn", min_width=140)
                            start = gr.Number(value=None, label="Từ giây", placeholder="tự chọn", min_width=80)
                            end = gr.Number(value=None, label="Đến giây", placeholder="tự chọn", min_width=80)
                        text = gr.Textbox(label="Câu mới cho cụm bị sửa (trống = tự đổi)")
                        donor = gr.File(label="Tiếng thật khác (video hoặc audio)", height=90)
                        delay = gr.Slider(-200, 400, value=120, step=40, label="Trễ tiếng (ms)")
                    with gr.Column(scale=7):
                        answer = gr.HTML(EMPTY_FAKE, elem_id="answer")
                        send = gr.Button("Kiểm tra video giả này bằng detector →", variant="secondary",
                                         visible=mode == "all")
                        with gr.Tabs():
                            with gr.Tab("Gốc | giả"):
                                pair = gr.Video(label="Viền = đoạn bị sửa; thanh đáy: đỏ = hình, tím = tiếng", height=360)
                            with gr.Tab("Video giả + nhãn"):
                                fake_video = gr.Video(label="Video giả (tải về)", height=300)
                                label_file = gr.File(label="Nhãn thật (JSON): tải về, nạp ở notebook Kiểm tra "
                                                           "(hoặc ở notebook lip-sync cho ⑥ bước 2)")
                            with gr.Tab("Khác biệt"):
                                diff = gr.Plot(show_label=False, format="png")
                            with gr.Tab("Nhãn thật"):
                                fake_label = gr.JSON(show_label=False)
        detect_out = [verdict, annotated, compare, segs, versus, timeline, gallery, audio, report]
        run_detect.click(analyze, [target, align, truth], detect_out).then(
            lambda: gr.Tabs(selected="overview"), None, views)
        truth_file.upload(load_truth, truth_file, [truth, align])
        field_out = [generator, voice, text, donor, delay, kind, start, end, voice_label, cell_text]
        cell.change(fields_for, [cell, kind], field_out)
        kind.change(fields_for, [cell, kind], field_out)
        app.load(fields_for, [cell, kind], field_out)  # trạng thái ẩn / hiện đúng với kiểu mẫu đầu tiên
        if faking and not detecting:
            app.load(lambda: gr.Tabs(selected="fake"), None, tabs)
        run_fake.click(make_fake, [real, cell, kind, generator, voice, start, end, text, donor, delay, voice_label],
                       [pair, fake_video, label_file, answer, diff, fake_label, last])
        # Mẫu trễ tiếng: tắt sửa độ lệch, nếu không bước chuẩn hoá sẽ dịch tiếng về 0 và phép thử mất nghĩa.
        send.click(
            lambda s: (s.get("video"), s.get("truth"), (s.get("truth") or {}).get("cell") != "delay",
                       gr.Tabs(selected="detect")),
            [last], [target, truth, align, tabs],
        ).then(analyze, [target, align, truth], detect_out).then(lambda: gr.Tabs(selected="truth"), None, views)
    return app
