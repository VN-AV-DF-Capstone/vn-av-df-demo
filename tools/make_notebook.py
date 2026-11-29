"""Generate the three Kaggle demo notebooks: notebooks/demo_{detect,lipsync,voice}.ipynb.

    python tools/make_notebook.py

One Kaggle session cannot hold the detector and all 12 generation tools (each tool has its own
environment of 5-11 GB; writes failed at about 92 GB on 28/11/2026), so the demo runs as three
notebooks: detector (~20 GB), lip-sync tools (~45-50 GB), voice tools (~55 GB). Each notebook can build
its own cache once (CPU session): every part is installed, compressed and the folder removed, then all
parts are uploaded as one private dataset `vn-av-df-cache-<mode>`; with that dataset attached the
notebook unpacks instead of installing.
"""

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "detect": "Kiểm tra video (detector)",
    "lipsync": "Tạo video giả · công cụ lip-sync",
    "voice": "Tạo video giả · hệ giọng AI",
}


def cell(kind, text):
    source = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


INTRO = """
# VN-AV-DF · Demo: {title}

Một trong ba notebook demo (đĩa một phiên Kaggle không chứa đủ detector + 12 công cụ tạo giả):

| Notebook | Làm gì |
|---|---|
| `vn-av-df-demo-detect` | Kiểm tra video: kết luận của M3-R kèm lý do, video có chú thích đoạn nghi ngờ, bảng so mọi model, timeline, ảnh vùng miệng, phổ tiếng, báo cáo JSON; nạp file nhãn JSON từ hai notebook kia để so với đáp án |
| `vn-av-df-demo-lipsync` | ④ source, ⑤ donor, ⑥ both bước 2 · wav2lip_gan, latentsync_1_5, musetalk_1_5, videoretalking, diff2lip, iplap (cần weight tải tay) |
| `vn-av-df-demo-voice` | ③ voice, ② sham, trễ tiếng · f5_vi, voxcpm2, vixtts, omnivoice, vieneu, seedvc |

⑥ both: tạo ③ voice partial ở notebook hệ giọng → tải video + nhãn JSON → notebook lip-sync, chọn "⑥ both (bước 2)".

**Chạy demo:** phiên tương tác, Accelerator GPU T4 (detect chạy được cả CPU, chậm hơn), bật Internet, chạy lần lượt các cell, mở link in ra ở cell cuối (gradio.live, lỗi thì trycloudflare.com). Link công khai trong lúc chạy: tắt phiên khi xong.

**Tạo cache (một lần, phiên CPU, không tốn quota GPU):** Add-ons → Secrets: `KAGGLE_USERNAME`, `KAGGLE_KEY`; cell 2 đặt `ONLY_BUILD_CACHE = True`; Accelerator None; Save Version → Save & Run All. Notebook cài từng phần, nén, rồi upload dataset private `vn-av-df-cache-{mode}`. Từ lần sau: Add Input dataset đó (để `ONLY_BUILD_CACHE = False`), cell 3 giải nén thay vì cài.

**Code:** repo chính `vn-av-df-forensics` (clone từ GitHub) + code demo: dataset `linhxm/vn-av-df-demo-code` nếu gắn, không thì clone `vn-av-df-demo` từ GitHub. **Weight của nhóm:** dataset `linhxm/vn-av-df-weights-2seeds` (chỉ notebook detect cần).

Video người thật: chỉ dùng video của mình hoặc đã được phép.
"""

SETUP = """
MODE = "{mode}"
from pathlib import Path
import subprocess, sys, os, time, json, shutil
MAIN_URL = "https://github.com/VN-AV-DF-Capstone/vn-av-df-forensics.git"
DEMO_URL = "https://github.com/VN-AV-DF-Capstone/vn-av-df-demo.git"
ROOT = Path("/kaggle/working/vn-av-df-forensics")
DEMO = Path("/kaggle/working/vn-av-df-demo")
TEMP = Path("/kaggle/temp")
WORKERS = TEMP / "vn-av-df-workers"
HEAVY = TEMP / "vn-av-df-heavy"  # weights/, external/, hf/, torch/: mọi thứ tải về, để đóng gói cache
LOGS = TEMP / "vn-av-df-logs"; LOGS.mkdir(parents=True, exist_ok=True)
# Cache HF / torch.hub / weight giọng nằm trong HEAVY (đặt trước mọi import huggingface_hub)
os.environ["HF_HOME"] = str(HEAVY / "hf")
os.environ["TORCH_HOME"] = str(HEAVY / "torch")
os.environ["VNAV_MODELS"] = str(ROOT / "weights/voice")
def logged(name, command, **kw):
    path = LOGS / f"{{name}}.log"
    with open(path, "a", encoding="utf-8") as log:
        code = subprocess.run(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, **kw).returncode
    if code:
        print("\\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]))
        raise RuntimeError(f"{{name}} failed ({{code}}); log: {{path}}")
# Code demo gắn qua Add Input (dataset zip): dùng bản đó thay vì clone
attached = sorted(p.parents[2] for p in Path("/kaggle/input").glob("**/src/vnav_demo/app.py"))
if attached and not DEMO.exists():
    shutil.copytree(attached[0], DEMO)
    print("demo code from input:", attached[0])
for url, path in ((MAIN_URL, ROOT), (DEMO_URL, DEMO)):
    if not path.exists():
        logged(f"git-{{path.name}}", ["git", "clone", url, str(path)])
    elif (path / ".git").exists():  # /kaggle/working còn bản clone của phiên trước: kéo bản mới
        logged(f"git-{{path.name}}", ["git", "-C", str(path), "pull", "--ff-only"])
    print(path.name, subprocess.run(["git", "-C", str(path), "log", "--oneline", "-1"],
                                    capture_output=True, text=True).stdout.strip())
for name in ("weights", "external"):  # weight lớn ở /kaggle/temp, không vào Output
    (HEAVY / name).mkdir(parents=True, exist_ok=True)
    if not (ROOT / name).exists():
        (ROOT / name).symlink_to(HEAVY / name, target_is_directory=True)
sys.path[:0] = [str(ROOT), str(DEMO / "src")]
logged("pip", [sys.executable, "-m", "pip", "install", "-e", str(ROOT) + "[data,generation,training]", "-e", str(DEMO)])
import settings
settings.bootstrap()
os.environ["VNAVDF_ROOT"] = str(ROOT)
"""

CONFIG = {
    "detect": """
WEIGHTS = Path("/kaggle/input/datasets/linhxm/vn-av-df-weights-2seeds")  # None: chỉ SpeechForensics
SEED = 42       # 42 (v005) hoặc 43 (v006): checkpoint dùng cho demo
MODELS = None   # None = mọi checkpoint trong WEIGHTS (M3-R, M3-R −pair, M2, BL-Ens-AV, BL-M/sup, BL-A2, BL-M, SpeechForensics, BL-V)
GENERATORS, VOICES = [], []
""",
    "lipsync": """
GENERATORS = ["wav2lip_gan", "latentsync_1_5", "musetalk_1_5", "videoretalking", "diff2lip", "iplap"]
VOICES = []
IPLAP_CHECKPOINTS = None  # thư mục có 2 file .pth của IP-LAP (chỉ có trên OneDrive: tải tay, up thành dataset); None = tự tìm trong input
""",
    "voice": """
GENERATORS = []
VOICES = ["f5_vi", "voxcpm2", "vixtts", "omnivoice", "vieneu", "seedvc"]
""",
}

CONFIG_TAIL = """
# Tạo cache: True = chỉ cài + nén + upload dataset private CACHE_PREFIX-<MODE>, không mở demo
# (phiên CPU được, không tốn quota GPU; cần secret KAGGLE_API_TOKEN, token kiểu cũ thì KAGGLE_USERNAME + KAGGLE_KEY)
ONLY_BUILD_CACHE = False
CACHE_PREFIX = "vn-av-df-cache"
CACHE_OWNER = "linhxm"  # tài khoản Kaggle giữ dataset cache
import torch
settings.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if settings.DEVICE == "cpu" and MODE != "detect" and not ONLY_BUILD_CACHE:
    print("CẢNH BÁO: không có GPU; công cụ lip-sync / TTS trên CPU rất chậm hoặc không chạy được")
cfg = settings.config()
if MODE == "lipsync":
    if IPLAP_CHECKPOINTS is None:
        found = sorted(Path("/kaggle/input").glob("**/landmarkgenerator_checkpoint.pth"))
        IPLAP_CHECKPOINTS = found[0].parent if found else None
    if IPLAP_CHECKPOINTS is None:
        GENERATORS.remove("iplap")
        print("IP-LAP: chưa gắn weight (2 file .pth từ OneDrive), bỏ")
    cfg["generation"]["iplap_checkpoints"] = str(IPLAP_CHECKPOINTS) if IPLAP_CHECKPOINTS else None
if MODE == "detect" and WEIGHTS is not None and not WEIGHTS.exists():  # Kaggle đôi khi gắn dataset vào thư mục khác
    found = sorted(Path("/kaggle/input").glob("**/trihead_v5_seed*/best.pt"))
    WEIGHTS = found[0].parents[1] if found else None
    print("WEIGHTS:", WEIGHTS)
print("MODE:", MODE, "| GENERATORS:", GENERATORS, "| VOICES:", VOICES)
"""

ASSETS = '''
from vn_av_df.cli import setup
from vn_av_df.generation.lipsync import ENVS as GEN_ENVS
from vn_av_df.generation.voice.engines import ENGINES, envs_for
CPU_FLAG = [] if settings.DEVICE == "cuda" else ["--allow-cpu"]
if not shutil.which("zstd"):
    subprocess.run("apt-get install -y -qq zstd", shell=True)
# Phần cài của notebook này, theo thứ tự (common = model mặt / SyncNet của data pipeline)
PARTS = {"detect": ["common", "detector"], "lipsync": ["common", *GENERATORS],
         "voice": ["common", "asr", *VOICES]}[MODE]
OPTIONAL = set(GENERATORS) | set(VOICES)  # công cụ cài lỗi thì bỏ, demo vẫn chạy với phần còn lại

def ensure_env(name):
    started = time.time()
    done = subprocess.run([sys.executable, str(ROOT / "environments/worker_envs.py"), name,
                           "--root", str(ROOT), "--env-root", str(WORKERS)], capture_output=True, text=True)
    if done.returncode:
        log = WORKERS / ".kaggle-tools" / name / "setup.log"
        if log.exists():
            print("\\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]))
        print(done.stderr[-3000:])
        raise RuntimeError(f"Cài môi trường {name} lỗi; xem log ở trên")
    print(f"[{name}] sẵn sàng sau {time.time() - started:.0f} s")

def deps(tool):
    """Hệ giọng dùng lại môi trường của hệ giọng khác (seedvc cần tts_vieneu của vieneu)."""
    if tool not in ENGINES:
        return []
    mine = set(envs_for({tool}))
    return [v for v in VOICES if v != tool and set(envs_for({v})) < mine]

VOICE_REPOS = {  # weight mà worker chỉ tải lúc dùng lần đầu: (repo, cache_dir như trong worker; None = HF_HOME)
    "f5_vi": [("hynt/F5-TTS-Vietnamese-ViVoice", Path(os.environ["VNAV_MODELS"]) / "f5_vi"),
              ("charactr/vocos-mel-24khz", None)],
    "vixtts": [("capleaf/viXTTS", Path(os.environ["VNAV_MODELS"]) / "vixtts")],
    "omnivoice": [("k2-fsa/OmniVoice", None)],
    "voxcpm2": [("openbmb/VoxCPM2", None)],
}

def install(part):
    from huggingface_hub import snapshot_download
    if part == "common":
        logged("data-setup", [sys.executable, str(ROOT / "data_pipeline/steps/00_setup.py")])
    elif part == "detector":  # AV-HuBERT Large, XLS-R, worker AV-HuBERT
        print(setup(cfg, [], encoders=True))
        logged("worker-avhubert", [sys.executable, str(ROOT / "environments/bootstrap_worker.py"), "avhubert",
                                   "--root", str(ROOT), "--env-root", str(WORKERS)] + CPU_FLAG)
    elif part == "asr":  # PhoWhisper chép lời cho ③ voice
        snapshot_download(cfg["generation"]["asr_model"])
    elif part in ENGINES:
        for env in sorted(set(envs_for({part})) - {e for d in deps(part) for e in envs_for({d})}):
            ensure_env(env)
        for repo, folder in VOICE_REPOS.get(part, []):
            snapshot_download(repo, cache_dir=str(folder) if folder else None)
    else:
        print(setup(cfg, [part]))
        if part == "musetalk_1_5":
            logged("worker-musetalk", [sys.executable, str(ROOT / "environments/bootstrap_worker.py"), "musetalk",
                                       "--root", str(ROOT), "--env-root", str(WORKERS)] + CPU_FLAG)
        if part in GEN_ENVS:
            ensure_env(GEN_ENVS[part])

def units():
    """Thư mục con (tính từ /kaggle/temp) mà một phần cài thêm vào: đơn vị để nén."""
    found = set()
    for pattern in ("weights/*", "weights/voice/*", "external/*", "hf/hub/*", "torch/hub/*", "torch/hub/checkpoints/*"):
        found |= {str(p.relative_to(TEMP)) for p in HEAVY.glob(pattern) if p.name not in ("voice", "hub", "checkpoints")}
    for pattern in (".venv-*", ".kaggle-tools/*"):
        found |= {str(p.relative_to(TEMP)) for p in WORKERS.glob(pattern) if p.name != "mamba"}
    return found

def size_gb(paths):
    out = subprocess.run(["du", "-sbc", *map(str, paths)], capture_output=True, text=True).stdout
    return int(out.splitlines()[-1].split()[0]) / 1e9 if out else 0.0

def wire():
    """Trỏ cfg tới python của các môi trường đang có trên đĩa."""
    for venv in WORKERS.glob(".venv-*"):
        name, python = venv.name[len(".venv-"):], str(venv / "bin/python")
        if name == "avhubert":
            cfg["encoders"]["avhubert"]["python"] = python
        elif name == "musetalk":
            cfg["musetalk"]["python"] = python
        else:
            cfg["envs"][name] = python

def drop(part, why):
    for tools in (GENERATORS, VOICES):
        if part in tools:
            tools.remove(part)
    print(f"BỎ {part}: {why}")

def build_cache():
    """Cài từng phần, nén rồi xoá (đĩa chỉ phải chứa một phần + các bản nén), upload một dataset."""
    from kaggle_secrets import UserSecretsClient
    secret = UserSecretsClient()

    def read_secret(name):
        try:
            return secret.get_secret(name)
        except Exception:
            return None
    # Token kiểu mới (Settings → API Tokens → Access token): secret KAGGLE_API_TOKEN; kiểu cũ: USERNAME + KEY
    token = read_secret("KAGGLE_API_TOKEN")
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
    else:
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = read_secret("KAGGLE_USERNAME"), read_secret("KAGGLE_KEY")
    logged("pip-kaggle", [sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle>=2.0"])  # bản trong image chưa đọc access token
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    out = TEMP / "cache-out"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"mode": MODE, "made": time.strftime("%Y-%m-%d %H:%M"), "parts": {}}
    for part in PARTS:
        started, before = time.time(), units()
        try:
            install(part)
        except Exception as exc:
            if part not in OPTIONAL:
                raise
            manifest["parts"][part] = {"error": str(exc)[:500]}
            drop(part, f"cài lỗi ({exc})")
        new = sorted(units() - before)
        if part in manifest["parts"]:  # lỗi: dọn phần cài dở
            for unit in new:
                shutil.rmtree(TEMP / unit, ignore_errors=True)
            continue
        raw = size_gb([TEMP / u for u in new]) if new else 0.0
        file = f"{part}.tzst" if new else None
        if new:
            listed = " ".join(f"'{u}'" for u in new)
            subprocess.run(f"tar -C '{TEMP}' -cf - {listed} | zstd -T0 -3 -q > '{out / file}'", shell=True, check=True)
            for unit in new:  # nén xong thì xoá, phần sau đủ chỗ
                path = TEMP / unit
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() and not path.is_symlink() else path.unlink(missing_ok=True)
        manifest["parts"][part] = {"file": file, "units": new, "gb": round(raw, 2)}
        packed = (out / file).stat().st_size / 1e9 if file else 0
        print(f"{part}: {raw:.1f} GB -> {packed:.1f} GB, {time.time() - started:.0f} s", flush=True)
    (out / "demo-cache.json").write_text(json.dumps(manifest, indent=1))
    slug = f"{CACHE_PREFIX}-{MODE}"
    ref = f"{CACHE_OWNER}/{slug}"
    (out / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": ref, "licenses": [{"name": "other"}]}))
    print(f"upload {ref}: {size_gb([out]):.1f} GB ...", flush=True)
    try:
        api.dataset_status(ref)
        exists = True
    except Exception:
        exists = False
    if exists:
        api.dataset_create_version(str(out), "demo cache", dir_mode="skip")
    else:
        api.dataset_create_new(str(out), public=False, dir_mode="skip")
    print(f"xong: {ref}. Lần sau Add Input dataset này, đặt ONLY_BUILD_CACHE = False.")

def restore_or_install():
    found = [m for m in Path("/kaggle/input").glob("**/demo-cache.json") if json.loads(m.read_text()).get("mode") == MODE]
    cache = json.loads(found[0].read_text())["parts"] if found else {}
    print("cache:", found[0].parent if found else "không có (cài từ đầu)")
    for part in PARTS:
        started, entry = time.time(), cache.get(part)
        if part == "common":  # YuNet, SyncNet... tải vào ROOT/data_pipeline/checkpoints, không nằm trong cache: luôn tải (vài chục MB)
            entry = None
        if entry and entry.get("error"):
            drop(part, "lúc tạo cache đã cài lỗi")
            continue
        if entry:
            if entry["file"]:
                subprocess.run(f"zstd -dc '{found[0].parent / entry['file']}' | tar -C '{TEMP}' -xf -", shell=True, check=True)
            print(f"{part}: giải nén {entry['gb']:.1f} GB trong {time.time() - started:.0f} s")
            continue
        try:
            install(part)
            print(f"{part}: cài trong {time.time() - started:.0f} s")
        except Exception as exc:
            if part not in OPTIONAL:
                raise
            drop(part, f"cài lỗi ({exc})")
    wire()
    print("Sẵn sàng:", GENERATORS + VOICES or "detector", f"| đĩa {size_gb([HEAVY, WORKERS]):.0f} GB")

build_cache() if ONLY_BUILD_CACHE else restore_or_install()
'''

LAUNCH = """
from vnav_demo.app import build_app
detector = None
if MODE == "detect":
    from vnav_demo.detect import Detector, training_free_run
    run_dir = WEIGHTS or training_free_run(Path("/kaggle/temp/demo-run"))
    detector = Detector(cfg, run_dir, MODELS, seed=SEED)
    print("Models:", detector.names())
    print("Checkpoints:", detector.checkpoints)
WORK = Path("/tmp/vnav-demo")  # kết quả mỗi lần bấm: gradio chỉ trả file trong /tmp, /kaggle/working hoặc allowed_paths
app = build_app(cfg, detector, GENERATORS, VOICES, work=WORK, mode=MODE)
# Chỉ launch một lần mỗi phiên: launch lại trong cùng process làm Gradio lỗi theo dõi upload
# ("bound to a different event loop"). Muốn mở lại thì Restart session rồi chạy lại.
_, local_url, share_url = app.queue().launch(share=True, prevent_thread_lock=True, allowed_paths=[str(WORK)])
if not share_url:  # máy chủ gradio.live từ chối (hay gặp trên Kaggle): mở tunnel Cloudflare, không cần tài khoản
    import re, threading, urllib.request
    cf = Path("/kaggle/temp/cloudflared")
    if not cf.exists():
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        cf.chmod(0o755)
    for attempt in range(3):
        tunnel = subprocess.Popen([str(cf), "tunnel", "--no-autoupdate", "--url", local_url],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        seen = []
        for line in tunnel.stdout:
            seen.append(line.rstrip())
            found = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
            if found:
                share_url = found.group(0)
                break
        if share_url:  # đọc tiếp log: pipe đầy thì cloudflared đứng, link chết giữa chừng
            threading.Thread(target=tunnel.stdout.read, daemon=True).start()
            break
        print("cloudflared lần", attempt + 1, "không ra link:", *seen[-15:], sep="\\n")
        time.sleep(10)
print("Link demo:", share_url)
app.block_thread()
"""


# Save & Run All (kể cả lần đẩy bằng API) không mở demo, vì app.block_thread() giữ phiên tới hết giờ; tạo cache vẫn chạy
SKIP_BATCH = 'BATCH = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch" and not ONLY_BUILD_CACHE\n'


def notebook(mode):
    cells = [
        cell("markdown", INTRO.format(title=MODES[mode], mode=mode)),
        cell("markdown", "## 1. Cài đặt (repo chính + demo)"),
        cell("code", SETUP.format(mode=mode)),
        cell("markdown", "## 2. Cấu hình"),
        cell("code", CONFIG[mode].strip("\n") + "\n" + CONFIG_TAIL),
        cell("markdown", "## 3. Giải nén cache hoặc cài (tạo cache khi ONLY_BUILD_CACHE)"),
        cell("code", SKIP_BATCH + "if BATCH:\n    print('Save & Run All: bỏ qua, mở demo trong phiên tương tác')\nelse:\n"
             + textwrap.indent(ASSETS.strip("\n"), "    ")),
        cell("markdown", "## 4. Mở demo (link gradio.live, lỗi thì Cloudflare)"),
        cell("code", "if ONLY_BUILD_CACHE or BATCH:\n    print('ONLY_BUILD_CACHE / Save & Run All: không mở demo')\nelse:\n"
             + textwrap.indent(LAUNCH.strip("\n"), "    ")),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    for mode in MODES:
        out = ROOT / f"notebooks/demo_{mode}.ipynb"
        out.write_text(json.dumps(notebook(mode), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("written", out)


if __name__ == "__main__":
    main()
