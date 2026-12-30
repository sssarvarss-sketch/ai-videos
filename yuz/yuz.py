"""yuz.py - prepares the living faces once (GitHub cache keeps the folder): LivePortrait (MIT), MediaPipe face points (Apache 2.0), OpenVINO.
python3 yuz.py <folder>   ->  <folder>/tayyor when everything is there and really works"""
import base64, hashlib, io, os, shutil, subprocess, sys, tarfile, time, urllib.request, zlib

D = os.path.abspath(sys.argv[1])
ME = os.path.dirname(os.path.abspath(__file__))
LP = "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"
HF = "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait/"
W = {
    "appearance_feature_extractor": ("base_models/", "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5"),
    "motion_extractor": ("base_models/", "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5"),
    "spade_generator": ("base_models/", "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee"),
    "warping_module": ("base_models/", "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282"),
    "stitching_retargeting_module": ("retargeting_models/", "3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611"),
}
FL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")


def get(u, f, sha=None):
    if os.path.exists(f) and (not sha or hashlib.sha256(open(f, "rb").read()).hexdigest() == sha):
        return
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "bloger-video"}), timeout=120) as r, open(f + ".q", "wb") as o:
                shutil.copyfileobj(r, o, 1 << 20)
            if sha and hashlib.sha256(open(f + ".q", "rb").read()).hexdigest() != sha:
                raise IOError("another file came")
            return os.replace(f + ".q", f)
        except Exception as e:
            print("again:", os.path.basename(f), repr(e)[:120], flush=True)
            time.sleep(5 * (k + 1))
    raise SystemExit("cannot get " + os.path.basename(f))


def pip():
    if os.path.exists(D + "/pk/ok"):
        return
    P = [sys.executable, "-m", "pip", "install", "-q", "--no-warn-conflicts", "--target", D + "/pk"]
    subprocess.check_call(P + ["torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cpu"])
    subprocess.check_call(P + ["numpy==1.26.4", "openvino==2024.6.0", "opencv-python-headless==4.10.0.84", "scipy==1.13.1", "pyyaml==6.0.2", "rich==13.9.4", "absl-py==2.1.0", "attrs==24.3.0", "flatbuffers==24.12.23", "protobuf==4.25.5", "matplotlib==3.9.4", "pillow==11.0.0"])
    subprocess.check_call(P + ["--no-deps", "mediapipe==0.10.21"])  # its own opencv wants a screen: the headless one is enough
    open(D + "/pk/ok", "w").close()


def drive():
    """the brows, blinks and head of a real speaker (Mixkit free video), packed as small numbers"""
    import numpy as np
    b = zlib.decompress(base64.b64decode(open(ME + "/harakat.txt").read()))
    lo = np.frombuffer(b, np.float32, 66)
    a = np.cumsum(np.frombuffer(b, np.int16, offset=264).reshape(66, -1), 1, dtype=np.int16).T * lo
    np.savez(D + "/m28287.npz", exp=a[:, :63].reshape(-1, 21, 3).astype(np.float32), p=a[:, 63:64].astype(np.float32), y=a[:, 64:65].astype(np.float32), r=a[:, 65:66].astype(np.float32))


def models():
    """the three heavy parts in the quick form"""
    import openvino as ov, torch
    import lpx as L
    WM = L.M("warping_module").eval()
    N = WM.dense_motion_network

    class Hg(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.h, s.m, s.o = N.hourglass, N.mask, N.occlusion

        def forward(s, x):
            p = s.h(x)
            return torch.softmax(s.m(p), 1), torch.sigmoid(s.o(p.reshape(1, -1, 64, 64)))

    class Tail(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.a, s.b = WM.third, WM.fourth

        def forward(s, x):
            return s.b(s.a(x))

    for n, m, x in (("h", Hg().eval(), torch.rand(1, 110, 16, 64, 64)), ("w", Tail().eval(), torch.rand(1, 512, 64, 64)), ("g", L.M("spade_generator").eval(), torch.rand(1, 256, 64, 64))):
        q = ov.convert_model(m, example_input=x)
        q.reshape(list(x.shape))
        ov.save_model(q, f"{D}/{n}.xml", compress_to_fp16=True)
        print("model", n, flush=True)


def main():
    if os.path.exists(D + "/tayyor"):
        return print("faces: ready")
    os.makedirs(D + "/lpw", exist_ok=True)
    pip()
    for n, (p, h) in W.items():
        get(HF + p + n + ".pth", f"{D}/lpw/{n}.pth", h)
    get(FL[0], D + "/fl.task", FL[1])
    if not os.path.exists(D + "/lp/src"):
        get("https://codeload.github.com/KwaiVGI/LivePortrait/tar.gz/" + LP, D + "/lp.tgz")
        with tarfile.open(D + "/lp.tgz") as t:
            for m in t.getmembers():
                q = m.name.split("/", 1)[-1]
                if m.isfile() and q.startswith("src/") and ".." not in q and q.endswith((".py", ".yaml")):
                    f = f"{D}/lp/{q}"
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    open(f, "wb").write(t.extractfile(m).read())
        os.remove(D + "/lp.tgz")
    os.environ["LPDIR"] = D
    sys.path[:0] = [D + "/pk", ME]
    drive()
    models()
    os.remove(D + "/lpw/spade_generator.pth")  # the quick form is used
    open(D + "/tayyor", "w").close()
    print("faces: prepared")


if __name__ == "__main__":
    main()
