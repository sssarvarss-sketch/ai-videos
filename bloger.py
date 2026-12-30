#!/usr/bin/env python3
# bloger.py - YESBEK: Kumush and Otabek (AI presenters). Runs free on GitHub Actions: numpy + Pillow + ffmpeg.
# python3 bloger.py job.json out
#   video: {id,lang,brand,label,ask,kw,audio|scenes[].audio,shots:[url],scenes:[{t,say,h:"k"|"o"}]}
#   cards: {id,brand,kw,cards:[{f,l,h,u,t,s:[],lab,ask}]}  -> c_<f>.jpg (9:16) and p_<f>.jpg (4:5)
# The presenters do not exist: they were drawn and animated once by open models (bl/). They stand, sit, talk and show
# the real pages of the site, which move on the screens behind them. Lips follow the voice in the close shots.
import base64, glob, io, json, math, os, re, shutil, subprocess, sys, tempfile, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageFilter
W, H, FPS, SR = 1080, 1920, 25, 48000
HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, data=None):
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError("ffmpeg: " + p.stderr.decode("utf8", "ignore")[-500:])
    return p.stdout


# ---------- fonts ----------
_F = {}


def font(px, bold=True):
    if bold not in _F:
        c = []
        for w in (["ExtraBold", "Bold"] if bold else ["SemiBold", "Medium", "Regular"]):
            c += glob.glob("/usr/share/fonts/**/Inter-" + w + ".*", recursive=True)
        c += ["/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf"]
        _F[bold] = [f for f in c if os.path.exists(f)][0]
    return ImageFont.truetype(_F[bold], px)


def wrap(d, text, f, maxw):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= maxw or not cur:
            cur = t
        else:
            out.append(cur)
            cur = w
    return out + ([cur] if cur else [])


# ---------- voice ----------
def pcm(b):
    """any audio -> mono float 48 kHz"""
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(b)
        f.flush()
        a = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]), np.float32)
    return a.copy()


def env_of(a):
    n = SR // 100
    m = len(a) // n
    e = np.sqrt((a[: m * n].reshape(m, n) ** 2).mean(1) + 1e-12)
    return e


def trim(a):
    e = env_of(a)
    if not len(e):
        return a, 0
    on = np.where(e > max(0.0016, e.max() * 0.010))[0]
    if not len(on):
        return a, 0
    s = max(0, on[0] - 7)
    return a[s * SR // 100 : min(len(a), (on[-1] + 20) * SR // 100)], s / 100


def split_audio(a, says):
    """one recording of all lines -> pieces, cut at the pauses closest to the expected places"""
    e = env_of(a)
    on = e > max(0.004, float(np.percentile(e, 95)) * 0.06)
    gaps, i = [], 0
    while i < len(on):
        if on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and not on[j]:
            j += 1
        if j - i >= 12 and i > 0 and j < len(on):
            gaps.append((i, j))
        i = j
    L = [len(re.sub(r"\W", "", x)) + 2 for x in says]
    n = len(says) - 1
    if len(gaps) < n:  # no clear pauses: cut by length
        c = np.cumsum(L)[:-1] / sum(L) * len(a)
        cuts = [int(x) for x in c]
    else:
        ideal = np.cumsum(L)[:-1] / sum(L) * len(e)
        # best increasing choice: long pause, close to its place
        cost = [[abs((g[0] + g[1]) / 2 - t) / 100 - 3.0 * min(1.0, (g[1] - g[0]) / 100) for g in gaps] for t in ideal]
        INF = 1e9
        D = [[INF] * len(gaps) for _ in range(n)]
        B = [[-1] * len(gaps) for _ in range(n)]
        for k in range(n):
            best, bi = (0 if k == 0 else INF), -1
            for g in range(len(gaps)):
                if k and g and D[k - 1][g - 1] < best:
                    best, bi = D[k - 1][g - 1], g - 1
                if best < INF:
                    D[k][g], B[k][g] = best + cost[k][g], bi
        g = int(np.argmin(D[n - 1])) if n else 0
        cuts = []
        for k in range(n - 1, -1, -1):
            cuts.append((gaps[g][0] + gaps[g][1]) // 2 * SR // 100)
            g = B[k][g]
        cuts = cuts[::-1]
    p = [0] + cuts + [len(a)]
    return [a[p[k] : p[k + 1]] for k in range(len(says))]


# letter -> lip shape: a wide, e smile, o round, u small round, f lip-teeth, s narrow, m closed
CY = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяўқғҳ", "abvgdeojzijklmnoprstufhssss-i-euaoqgh"))
SH = {}
for _k, _v in {"a": "aâ", "e": "e", "i": "iıî", "o": "oöqʻ", "u": "uüwû", "f": "fv", "m": "mbp", "s": "szcçşdtlnrgğkhxyj"}.items():
    for _c in _v:
        SH[_c] = _k


def visemes(say, env, words=None):
    """[(start, end, shape)] in seconds. Without word times the letters are spread over the voiced part."""
    def spread(txt, spans):
        L = []
        t = re.sub(r"([oOgG])['ʻʼ‘’`]", lambda m: "ö" if m[1] in "oO" else "g", txt).lower()
        for ch in t:
            c = CY.get(ch, ch)
            if c in SH:
                L.append((SH[c], 1.5 if SH[c] in "aeiou" else 0.75))
            elif ch in ",.;:!?—–":
                L.append(("m", 0.6))
        if not L:
            return []
        tot = sum(x[1] for x in L)
        dur = sum(b - a for a, b in spans)
        out, si, pos = [], 0, spans[0][0]
        for s, w in L:
            d = w / tot * dur
            while d > 1e-6 and si < len(spans):
                a, b = spans[si]
                k = min(d, b - pos)
                if k > 0:
                    out.append((pos, pos + k, s))
                pos += k
                d -= k
                if pos >= b - 1e-6:
                    si += 1
                    if si < len(spans):
                        pos = spans[si][0]
        return out
    if words:
        r = []
        for s, d, w in words:
            r += spread(w, [(s, s + d)])
        return r
    th = max(0.006, float(np.percentile(env, 95)) * 0.10)
    on = env > th
    sp, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            gap = 0
            k = i
            while k < len(on) and gap < 14:
                gap = 0 if on[k] else gap + 1
                if on[k]:
                    j = k
                k += 1
            sp.append((i / 100, (j + 1) / 100))
            i = k
        else:
            i += 1
    return spread(say, sp or [(0, len(env) / 100)])


def lips(vis, env, dur, n, fps, lead=0.045):
    """syllables, not letters: every vowel is one calm opening of the mouth, consonants only bring the lips together.
    Returns for n frames: speaking 0..1, opening 0..1, rounding -1..1"""
    OP = {"a": (0.78, -0.30), "e": (0.50, 0.0), "i": (0.34, 0.12), "o": (0.58, -0.85), "u": (0.34, -1.0)}
    ref = float(np.percentile(env, 92)) + 1e-6
    V = []  # [middle, opening, rounding, start, end]
    for a, b, k in vis:
        if k in OP:
            m = (a + b) / 2
            g = float(env[max(0, int(a * 100)) : int(b * 100) + 2].mean()) / ref if len(env) else 1
            o = OP[k][0] * (0.68 + 0.46 * min(1.0, g))
            if V and a - V[-1][4] < 0.02:  # one long vowel or two that flow together
                V[-1][1:3] = [max(o, V[-1][1]), (V[-1][2] + OP[k][1]) / 2]
                V[-1][4] = b
                V[-1][0] = (V[-1][3] + b) / 2
            elif V and m - V[-1][0] < 0.125:  # too quick for a real mouth: the bigger one stays
                if o > V[-1][1]:
                    V[-1][:3] = [m, o, OP[k][1]]
                V[-1][4] = b
            else:
                V.append([m, o, OP[k][1], a, b])
    K = []
    if not V:
        return np.zeros(n), np.zeros(n), np.zeros(n)
    C = [(a, b, k) for a, b, k in vis if k not in OP]
    P = []  # times when he or she speaks
    for a, b, k in vis:
        if P and a - P[-1][1] < 0.22:
            P[-1][1] = b
        else:
            P.append([a, b])
    for i, v in enumerate(V):
        if i:
            u = V[i - 1]
            q = [c for c in C if c[0] >= u[0] and c[1] <= v[0] + 1e-6]
            f = 0.42 if q else 0.80
            t = (u[0] + v[0]) / 2
            if v[3] - u[4] > 0.24:  # a pause: the lips meet and rest
                K += [(u[4] + 0.05, 0.0, u[2] * 0.4), (v[3] - 0.06, 0.02, v[2] * 0.4)]
            else:
                y = min(u[1], v[1]) * f
                for c in q:
                    if c[2] in "mf":
                        t, y = (c[0] + c[1]) / 2, 0.0 if c[2] == "m" else 0.10
                K.append((t, y, (u[2] + v[2]) / 2 * 0.8))
        K.append((v[0], v[1], v[2]))
    K = [(V[0][0] - 0.16, 0.0, V[0][2] * 0.4)] + K + [(V[-1][4] + 0.09, 0.0, 0.0)]
    h = 200  # a fine time line, then softened like real muscles
    N = int(dur * h) + h
    x = np.arange(N) / h
    kt = np.array([k[0] for k in K])
    kt = np.maximum.accumulate(kt + np.arange(len(kt)) * 1e-6)
    j = np.clip(np.searchsorted(kt, x, "right") - 1, 0, len(K) - 2)
    u = np.clip((x - kt[j]) / np.maximum(kt[j + 1] - kt[j], 1e-3), 0, 1)
    u = u * u * (3 - 2 * u)
    A = np.array([k[1:] for k in K])
    Y = A[j] * (1 - u[:, None]) + A[j + 1] * u[:, None]
    sp = np.zeros(N)
    for a, b in P:
        sp[max(0, int((a - 0.10) * h)) : int((b + 0.10) * h)] = 1
    def soft(y, s):
        r = int(s * h * 3)
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / (s * h)) ** 2)
        return np.convolve(np.pad(y, r, mode="edge"), g / g.sum(), "valid")
    F = np.clip(((np.arange(n) / fps + lead) * h).astype(int), 0, N - 1)
    return soft(sp, 0.055)[F], soft(Y[:, 0], 0.024)[F], soft(Y[:, 1], 0.060)[F]


# ---------- a tune of its own for every topic: real recorded instruments (FluidR3 sound bank, MIT licence) ----------
# bars are 16 steps (12 in 6/8). dr: note -> pattern, digits are strength; co: chord hits; ba: (step, tone of the chord)
TUNES = {
    # Uzbek dance in 6/8: dutar, nay, accordion, doira
    "milliy": dict(st=12, bpm=(126, 138), le=[106, 73, 21, 105], co=(105, [2, 3, 5, 8, 9, 11]), ba=(32, [(0, 0), (4, 4), (6, 0), (10, 4)]), pad=0, mi=1,
                   dr={64: "9.....7.....", 62: "..5.6...5.65", 54: "6.46.46.46.4", 39: "......6.....", 61: "....5.....5."}),
    # weddings and holidays: karnay and surnay feeling, big drums
    "toy": dict(st=16, bpm=(124, 132), le=[111, 21, 56, 73], co=(21, [2, 6, 10, 14]), ba=(58, [(0, 0), (6, 4), (8, 0), (12, 4)]), pad=61, mi=0,
                dr={36: "9.....7.8.......", 64: "8..6..7.8..6..6.", 62: "..5.6..5..5.6.56", 54: "6.4.7.4.6.4.7.4.", 39: "....7.......7..."}),
    # sunny guitar pop with claps and bells
    "pop": dict(st=16, bpm=(112, 124), le=[9, 78, 12, 0], co=(25, [0, 4, 6, 10, 12, 14]), ba=(33, [(0, 0), (6, 0), (8, 4), (14, 4)]), pad=48, mi=0,
                dr={36: "9.....6.9.......", 39: "....8.......8...", 42: "5.6.5.6.5.6.5.6.", 54: "..4...4...4...4.", 70: "3333333333333333"}),
    "fank": dict(st=16, bpm=(106, 116), le=[61, 7, 65, 26], co=(28, [2, 3, 6, 10, 11, 14]), ba=(36, [(0, 0), (3, 7), (6, 0), (8, 4), (11, 6), (14, 7)]), pad=0, mi=1,
                 dr={36: "9..6..8...8.....", 38: "....9..3.3..9..3", 42: "6464646464646454", 46: "..............5.", 56: "4...4...4...4..."}),
    "latin": dict(st=16, bpm=(116, 128), le=[56, 73, 11, 24], co=(0, [0, 3, 4, 6, 10, 12, 14]), ba=(32, [(0, 0), (6, 4), (12, 7)]), pad=0, mi=1,
                  dr={36: "7.......7.......", 75: "7..7..7...7.7...", 63: "......6.......66", 62: "..5.....5.5.....", 70: "5353535353535353", 64: "...............5"}),
    "sving": dict(st=16, bpm=(118, 130), le=[71, 11, 59, 66], co=(26, [4, 12]), ba=(32, [(0, 0), (4, 2), (8, 4), (12, 5)]), pad=0, mi=0, sw=.16,
                  dr={51: "7...6.5.7...6.5.", 44: "....6.......6...", 36: "5.......5.......", 37: "............5..."}),
    "raqs": dict(st=16, bpm=(120, 126), le=[80, 11, 4, 13], co=(4, [2, 6, 10, 14]), ba=(38, [(2, 0), (6, 0), (10, 7), (14, 0)]), pad=89, mi=0,
                 dr={36: "9...9...9...9...", 39: "....7.......7...", 46: "..6...6...6...6.", 42: "4.4.4.4.4.4.4.4.", 70: "3434343434343434"}),
    "disko": dict(st=16, bpm=(116, 122), le=[48, 73, 56, 11], co=(28, [2, 4, 6, 10, 12, 14]), ba=(33, [(0, 0), (2, 7), (4, 0), (6, 7), (8, 0), (10, 7), (12, 0), (14, 7)]), pad=49, mi=1,
                  dr={36: "9...8...9...8...", 38: "....8.......8...", 39: "....6.......6...", 46: "..6...6...6...6.", 54: "4.5.4.5.4.5.4.5."}),
    "polka": dict(st=16, bpm=(122, 134), le=[21, 71, 72, 40], co=(21, [4, 12]), ba=(58, [(0, 0), (8, 4)]), pad=0, mi=0,
                  dr={36: "8.......8.......", 38: "....6..34...6.34", 54: "....5.......5...", 42: "4.4.4.4.4.4.4.4."}),
    "bolalar": dict(st=16, bpm=(110, 122), le=[13, 75, 9, 12], co=(45, [0, 4, 8, 12]), ba=(32, [(0, 0), (8, 4)]), pad=0, mi=0,
                    dr={76: "6...4...6...4...", 77: "....5.......5...", 36: "6.......6.......", 39: "....5.......5...", 70: "4.4.4.4.4.4.4.4.", 81: "........4......."}),
    "safar": dict(st=16, bpm=(108, 120), le=[75, 12, 24, 73], co=(24, [0, 3, 6, 8, 11, 14]), ba=(32, [(0, 0), (6, 4), (8, 0), (14, 4)]), pad=48, mi=0,
                  dr={36: "8.....5.8.......", 63: "..5..5..6..5..5.", 62: "5...5.5...5.5...", 69: "4.4.4.4.4.4.4.4.", 54: "....6.......6..."}),
    "bossa": dict(st=16, bpm=(112, 122), le=[11, 73, 24, 71], co=(24, [0, 3, 6, 10, 13]), ba=(32, [(0, 0), (6, 4), (8, 4), (14, 0)]), pad=0, mi=0,
                  dr={36: "6..56..56..56..5", 37: "6..6..6...6..6..", 42: "4.4.4.4.4.4.4.4.", 70: "3.3.3.3.3.3.3.3."}),
    "retro": dict(st=16, bpm=(124, 136), le=[59, 71, 57, 0], co=(105, [2, 4, 6, 10, 12, 14]), ba=(58, [(0, 0), (4, 4), (8, 0), (12, 4)]), pad=0, mi=0, sw=.14,
                  dr={36: "7...5...7...5...", 38: "....6.......6...", 49: "............4...", 76: "4..4..4...4.4...", 42: "4.4.4.4.4.4.4.4."}),
    "yol": dict(st=16, bpm=(118, 130), le=[105, 40, 22, 25], co=(25, [2, 4, 6, 10, 12, 14]), ba=(33, [(0, 0), (8, 4)]), pad=0, mi=0,
                dr={36: "8.......8.......", 38: "4454745444547454", 54: "....5.......5..."}),
    "marsh": dict(st=16, bpm=(116, 126), le=[61, 56, 72, 9], co=(60, [2, 6, 10, 14]), ba=(58, [(0, 0), (4, 4), (8, 0), (12, 4)]), pad=48, mi=0,
                  dr={36: "9...6...9...6...", 38: "7.547.547.547777", 49: "6...............", 39: "....6.......6..."}),
    "ska": dict(st=16, bpm=(122, 134), le=[66, 57, 16, 0], co=(16, [2, 6, 10, 14]), ba=(33, [(0, 0), (4, 2), (8, 4), (12, 5)]), pad=0, mi=0,
                dr={36: "....8.......8...", 38: "....7.......7...", 42: "6.5.6.5.6.5.6.5.", 56: "..4...4...4...4."}),
}
TUNE_OF = {}
for _s, _k in {
    "pop": "yesbek kun sydokon ny1", "raqs": "sayt dars sijara ny3", "fank": "ovoz ham marja syavto", "disko": "smm bor sysalon ijpr ny9", "polka": "nas soylik ny6",
    "latin": "zak kurs jonli syoshxona ny11", "retro": "ret sfoiz", "ska": "uzs izla skredit ny5", "sving": "law kit syadib syrassom ny8", "yol": "yuk syusta ish", "marsh": "liga ny7",
    "bossa": "rez med ij syatelye", "bolalar": "rep vik maktab km kl sviktorina salifbo sykurs syoila ny4 ny10 ny12", "milliy": "ism vatan ny2", "toy": "bsm", "safar": "kelish sayyoh gid symehmon meh", }.items():
    for _q in _k.split():
        TUNE_OF[_q] = _s
BANK = [f for f in ("/usr/share/sounds/sf2/FluidR3_GM.sf2", "/usr/share/sounds/sf2/default-GM.sf2", "/usr/share/sounds/sf2/TimGM6mb.sf2") if os.path.exists(f)]


def tune(T, key, fest=0, lang="uz"):
    """the tune of a topic, exactly T seconds long, with a real ending. None when the sound bank is not there"""
    if not BANK or not shutil.which("fluidsynth"):
        return None
    sd = 7
    for c in (key or "yesbek") + ("" if lang == "uz" else lang):
        sd = (sd * 131 + ord(c)) % 2147483647
    r = np.random.default_rng(sd)
    pick = lambda L: L[int(r.integers(len(L)))]
    name = TUNE_OF.get(key)
    if not name:  # a new topic: the style depends on the topic only, not on the language
        name = sorted(TUNES)[sum(ord(c) * (i + 3) for i, c in enumerate(key or "x")) % len(TUNES)]
    Z = TUNES[name]
    st, bl = Z["st"], Z["st"] // 4 if Z["st"] == 16 else 3
    bpm = float(r.uniform(*Z["bpm"]))
    bar = 60 / bpm * (4 if st == 16 else 2)
    nb = max(4, int(round((T - 1.15) / bar)))
    bar = (T - 1.15) / nb  # the last note falls right before the end of the video
    sx = bar / st
    minor = Z["mi"] and r.random() < 0.6
    sc = [0, 2, 3, 5, 7, 9, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    root = 57 + int(r.integers(0, 7))
    hz = lambda d, o=0: root + 12 * (o + d // 7) + sc[d % 7]
    pr = pick([[0, 3, 6, 0], [0, 6, 3, 0], [0, 3, 0, 6], [0, 2, 3, 6]] if minor else [[0, 4, 5, 3], [0, 3, 4, 0], [0, 5, 3, 4], [0, 3, 0, 4], [0, 2, 3, 4], [0, 5, 1, 4]])
    pb = pick([[3, 6, 2, 0], [2, 6, 3, 0]] if minor else [[3, 4, 0, 5], [5, 3, 0, 4], [3, 0, 1, 4]])
    RH = [[0, 4, 6, 8, 12, 14], [0, 3, 6, 8, 10, 12], [0, 2, 4, 8, 10, 12], [0, 3, 6, 10, 12, 14], [0, 4, 8, 10, 12, 14], [0, 2, 3, 6, 8, 12], [0, 6, 8, 10, 14], [0, 3, 4, 8, 11, 12], [0, 2, 6, 8, 11, 14]] if st == 16 else \
         [[0, 4, 6, 10], [0, 2, 4, 6, 10], [0, 4, 6, 8, 10], [0, 3, 6, 8, 10], [0, 2, 4, 6, 8, 10], [0, 3, 4, 6, 9, 10]]
    r.shuffle(RH)
    def cell(R):  # steps over the chord: chord tones on the strong places, neighbours between them
        o, L = int(pick([0, 2, 4])), []
        for s in R:
            if s % (st // 2) == 0 or s % (st // 4) == 0 and r.random() < 0.6:
                o = pick([x for x in (0, 2, 4, 7) if abs(x - o) <= 4 and x != o] or [2])
            else:
                o += pick([-1, 1, 1, -2, 2])
            o = max(-1, min(8, o))
            L.append([s, o])
        for i in range(1, len(L) - 1):  # smooth: no hanging jumps
            if abs(L[i][1] - L[i - 1][1]) > 3 and L[i][0] % (st // 4):
                L[i][1] = (L[i - 1][1] + L[i + 1][1]) // 2
        return L
    m1, m2, m3, b1, b2 = cell(RH[0]), cell(RH[1]), cell(RH[2]), cell(RH[3]), cell(RH[4])
    def phrase(M, P, end):
        out, last = [], None
        for i, (c, ch) in enumerate(zip(M, P)):
            c = [list(x) for x in c]
            if i == 3:  # the phrase comes to rest
                c = [x for x in c if x[0] < st // 2] + [[st // 2, 0 if end else 2]]
            v = [[s, ch + o] for s, o in c]
            if last is not None:
                while v[0][1] - last > 4 and min(x[1] for x in v) > 0:
                    v = [[s, d - 7] for s, d in v]
                while last - v[0][1] > 4 and max(x[1] for x in v) < 9:
                    v = [[s, d + 7] for s, d in v]
            last = v[-1][1]
            out.append(v)
        return out
    A1, A2, B1 = phrase([m1, m2, m1, m3], pr, 0), phrase([m1, m2, m1, m3], pr[:2] + [4 if not minor else 6, 0], 1), phrase([b1, b2, b1, m3], pb, 0)
    EV = []  # time, channel, note, strength, length
    def note(t, ch, n, v, d):
        while n > 96:
            n -= 12
        EV.append((max(0, t + float(r.normal(0, 0.003))), ch, int(n), int(max(12, min(120, v + r.normal(0, 4)))), d))
    sw = Z.get("sw", 0.0)
    at = lambda b, s: b * bar + s * sx + (sw * 2 * sx if sw and s % 4 == 2 else 0)
    lead, le2 = pick(Z["le"][:2]), pick(Z["le"][2:])
    chan = {0: (lead, 104, 58), 1: (le2, 92, 78), 2: (Z["co"][0], 74, 38), 3: (Z["ba"][0], 98, 64), 4: (Z["pad"], 46, 64), 5: (9 if name != "pop" else 14, 74, 90)}
    form = []
    while len(form) < nb:
        form += [("A", x) for x in range(4)] + [("a", x) for x in range(4)] + [("B", x) for x in range(4)] + [("a", x) for x in range(4)]
    form = form[:nb]
    for q in range(min(2, nb)):  # whatever the length is, the last two bars lead home
        form[nb - 1 - q] = ("a", 3 - q)
    low = {40: 0, 48: 0, 56: 0, 57: -1, 60: -1, 61: 0, 66: 0, 71: 0, 21: 0, 22: 0, 26: 0, 28: 0, 0: 0, 4: 0, 7: 0, 24: 0, 25: 0, 105: 0, 106: 0, 59: 0, 65: 0, 80: 0, 16: 0, 111: 0}
    for b, (f, x) in enumerate(form):
        ch = {"A": pr, "a": pr[:2] + [4 if not minor else 6, 0], "B": pb}[f][x]
        sec = b // 4
        ph = {"A": A1, "a": A2, "B": B1}[f][x]
        who = 1 if f == "B" else 0
        pg = chan[who][0]
        for i, (s, d) in enumerate(ph):
            e = (ph[i + 1][0] if i + 1 < len(ph) else st) - s
            v = 96 + 12 * (s % (st // 2) == 0) - 8 * (s % 4 == 3)
            note(at(b, s), who, hz(d, low.get(pg, 1)), v, e * sx * (0.92 if e > 2 else 0.8))
            if f == "a" and sec % 4 == 1 or f == "a" and sec % 4 == 3:  # the second voice sings a third below
                note(at(b, s), 1, hz(d - 2, low.get(chan[1][0], 1)), v - 26, e * sx * 0.8)
            if fest and s % (st // 4) == 0:
                note(at(b, s), 5, hz(d, 2), 78, 0.5)
        tri = [ch, ch + 2, ch + 4]
        tri = [d - 7 if d > 5 else d for d in tri]
        for s in Z["co"][1]:
            for j, d in enumerate(sorted(tri)):
                note(at(b, s) + 0.008 * j, 2, hz(d, 0 if Z["co"][0] in (21, 16, 4) else 0), 70 + 10 * (s % 4 == 0), sx * 1.7)
        for s, o in Z["ba"][1]:
            n = hz(ch + o - 7 * (ch + o > 6), -2)
            note(at(b, s), 3, n if n > 30 else n + 12, 98 - 10 * (s % (st // 2) != 0), sx * 2.6)
        if Z["pad"] and (sec or T < 12):
            for d in sorted(tri):
                note(at(b, 0), 4, hz(d, 0), 62, bar * 0.97)
        fill = (b % 4 == 3 or b == nb - 1) and nb > 4
        for n, p in Z["dr"].items():
            for s, c in enumerate(p):
                if c == "." or (fill and s >= st - st // 4 and n in (38, 39, 42)):
                    continue
                if b == 0 and n in (38, 39) and s < st // 2:
                    continue
                note(at(b, s), 9, n, int(c) * 12 + 6, 0.1)
        if fill:
            for i, s in enumerate(range(st - st // 4, st)):
                note(at(b, s), 9, ([62, 62, 63, 64] if 64 in Z["dr"] else [50, 47, 45, 43])[i % 4], 74 + i * 9, 0.1)
        if fest:
            for s in range(0, st, 2 if st == 16 else 3):
                note(at(b, s), 9, 83 if s % 4 else 54, 58 + 18 * (s % 4 == 0), 0.1)
        if b % 8 == 0 and b:
            note(at(b, 0), 9, 49, 78, 1.0)
    e = nb * bar  # ta-dam!
    for d in (0, 2, 4, 7):
        note(e, 2, hz(d, 0), 92, 0.9)
    note(e, 0, hz(7, low.get(lead, 1)), 112, 0.8)
    note(e, 1, hz(4, low.get(le2, 1)), 90, 0.8)
    note(e, 3, hz(0, -2) if hz(0, -2) > 30 else hz(0, -1), 108, 0.9)
    for n, v in ((36, 110), (49, 92), (54, 90)):
        note(e, 9, n, v, 0.4)
    # a plain MIDI file, then the sound bank plays it
    TPS = 960
    raw = []
    for c, (pg, vol, pan) in chan.items():
        for m in ((0xC0 | c, pg), (0xB0 | c, 7, vol), (0xB0 | c, 10, pan), (0xB0 | c, 91, 46)):
            raw.append((0, 0, bytes(m)))
    raw += [(0, 0, bytes((0xB9, 7, 104))), (0, 0, bytes((0xB9, 91, 30)))]
    for t, c, n, v, d in EV:
        raw += [(int(t * TPS), 2, bytes((0x90 | c, n, v))), (int((t + max(0.05, d)) * TPS), 1, bytes((0x80 | c, n, 0)))]
    raw.sort(key=lambda x: x[:2])
    def var(x):
        o = [x & 127]
        while x > 127:
            x >>= 7
            o.insert(0, x & 127 | 128)
        return bytes(o)
    tr, last = b"\x00\xff\x51\x03\x07\xa1\x20", 0
    for t, _, m in raw:
        tr += var(t - last) + m
        last = t
    tr += b"\x00\xff\x2f\x00"
    mid = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + (TPS // 2).to_bytes(2, "big") + b"MTrk" + len(tr).to_bytes(4, "big") + tr
    with tempfile.TemporaryDirectory() as td:
        m, w = os.path.join(td, "a.mid"), os.path.join(td, "a.wav")
        open(m, "wb").write(mid)
        run(["fluidsynth", "-ni", "-q", "-g", "0.45", "-r", str(SR), "-R", "1", "-C", "0", "-T", "wav", "-O", "s16", "-F", w, BANK[0], m])
        a = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", w, "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]), np.float32).reshape(-1, 2).copy()
    n = int(T * SR)
    a = a[:n] if len(a) >= n else np.vstack([a, np.zeros((n - len(a), 2), np.float32)])
    z = int(0.35 * SR)
    a[-z:] *= np.linspace(1, 0, z)[:, None]
    a = np.tanh(a / (np.sqrt((a ** 2).mean()) * 4.6 + 1e-9))
    return a / (np.abs(a).max() + 1e-6)


# ---------- cheerful music, made here: frame drum + plucked strings ----------
def music(T, seed=1):
    """a merry Uzbek dance tune made from nothing: doira, claps, bass, dutar, nay and a soft accordion"""
    rng = np.random.default_rng(seed)
    n = int(T * SR) + SR
    out = np.zeros((n, 2), np.float32)
    bpm = [126, 132, 128, 136][seed % 4]
    b = 60 / bpm
    b16 = b / 4
    def add(t, s, g, pan=0.0):
        i = int(t * SR)
        if 0 <= i < n:
            e = min(n, i + len(s))
            out[i:e, 0] += s[: e - i] * g * (1 - max(0, pan))
            out[i:e, 1] += s[: e - i] * g * (1 + min(0, pan))
    ax = lambda d: np.arange(int(d * SR)) / SR
    tt = ax(0.32)
    kick = (np.sin(2 * np.pi * (52 * tt + 90 * (1 - np.exp(-tt * 38)) / 38)) * np.exp(-tt * 11)).astype(np.float32)
    tt = ax(0.34)
    dum = (np.sin(2 * np.pi * (92 * tt + 40 * (1 - np.exp(-tt * 30)) / 30)) * np.exp(-tt * 12) + 0.25 * np.sin(2 * np.pi * 187 * tt) * np.exp(-tt * 22)).astype(np.float32)
    t2 = ax(0.12)
    nz = rng.standard_normal(len(t2))
    hp = nz - np.roll(nz, 1)
    tak = (hp * np.exp(-t2 * 70) * 0.32 + np.sin(2 * np.pi * 430 * t2) * np.exp(-t2 * 46) * 0.5).astype(np.float32)
    jing = ((hp - np.roll(hp, 1)) * np.exp(-t2 * 42) * 0.11 + 0.05 * np.sin(2 * np.pi * 6100 * t2) * np.exp(-t2 * 30)).astype(np.float32)
    t3 = ax(0.2)
    cn = rng.standard_normal(len(t3))
    cn = np.convolve(cn - np.roll(cn, 2), np.ones(5) / 5, "same")
    clap = (cn * (np.exp(-t3 * 26) + 0.8 * (np.abs(t3 - 0.012) < 0.004) + 0.8 * (np.abs(t3 - 0.024) < 0.004)) * 0.75).astype(np.float32)
    cache = {}
    def pluck(f, d=0.7):  # dutar: two strings a hair apart
        k = ("p", round(f, 1), d)
        if k not in cache:
            y = np.zeros(int(d * SR))
            for q, w in ((f, 1.0), (f * 1.004, 0.7)):
                N = int(SR / q)
                buf = rng.uniform(-1, 1, N)
                z = np.empty(len(y))
                for i in range(0, len(y), N):
                    c = buf[: min(N, len(y) - i)]
                    z[i : i + len(c)] = c
                    buf = 0.4985 * (buf + np.roll(buf, 1))
                y += z * w
            cache[k] = (y * np.minimum(1, np.arange(len(y)) / 40) * np.exp(-np.arange(len(y)) / SR * 3.0) * 0.8).astype(np.float32)
        return cache[k]
    def tone(f, d, kind):
        k = (kind, round(f, 1), round(d, 3))
        if k not in cache:
            x = ax(d)
            if kind == "nay":  # flute: breath and a warm tremble
                vb = 1 + 0.006 * np.sin(2 * np.pi * 5.6 * x) * np.minimum(1, x / 0.15)
                ph = 2 * np.pi * np.cumsum(f * vb) / SR
                y = np.sin(ph) + 0.32 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph) + 0.03 * rng.standard_normal(len(x))
                e = np.minimum(1, x / 0.03) * np.minimum(1, (d - x) / 0.05)
            elif kind == "acc":  # accordion
                y = sum(np.sin(2 * np.pi * f * m * x * (1 + z)) / m for m in (1, 2, 3, 4, 5) for z in (0, 0.004)) * 0.5
                e = np.minimum(1, x / 0.012) * np.minimum(1, (d - x) / 0.03)
            else:  # bass
                y = np.tanh(1.6 * (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x)))
                e = np.minimum(1, x / 0.008) * np.exp(-x * 3.2) * np.minimum(1, (d - x) / 0.02)
            cache[k] = (y * e).astype(np.float32)
        return cache[k]
    minor = seed % 4 == 3
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    root = [220.0, 246.94, 196.0, 220.0][seed % 4]
    hz = lambda s: root * 2 ** ((scale[s % 7] + 12 * (s // 7)) / 12)
    PR = [[0, 3, 4, 0], [0, 5, 3, 4], [0, 4, 5, 3], [0, 6, 5, 4]][seed % 4]
    # tunes: scale steps by eighths, None = rest
    N_ = None
    TU = [
        [[4, 4, 5, 4, 2, 4, 5, 6], [7, 7, 6, 5, 3, 5, 6, 5], [4, 6, 8, 6, 4, 5, 6, 8], [7, 6, 5, 4, 2, 1, 0, N_]],
        [[7, 7, 7, 8, 9, 8, 7, N_], [5, 7, 9, 7, 5, 4, 5, N_], [7, 7, 8, 7, 5, 5, 7, 5], [4, 5, 4, 2, 1, 2, 0, N_]],
        [[4, 2, 4, 7, 6, 5, 4, N_], [4, 6, 8, 6, 4, 6, 8, N_], [9, 9, 8, 7, 9, 8, 7, 5], [7, 5, 4, 5, 4, 2, 0, N_]],
    ]
    A, B = TU[seed % 3], TU[(seed // 3 + seed + 1) % 3]
    USUL = ["D..t..D.t.D.t.t.", "D.tt.tD.D.t.D.tt", "D.t.D.ttD.t.D.t."][seed % 3]
    bar, t = 0, 0.0
    while t < T:
        ch = PR[bar % 4]
        mel = (A if (bar // 4) % 2 == 0 else B)[bar % 4]
        lead = (bar // 4) % 2
        for s in range(16):
            q = t + s * b16 + (0.010 if s % 2 else 0)
            c = USUL[s]
            if s % 4 == 0:
                add(q, kick, 0.34)
            if c == "D":
                add(q, dum, 0.30, 0.15)
            elif c == "t":
                add(q, tak, 0.42 + 0.1 * (s % 4 == 2), 0.25)
            if s in (4, 12):
                add(q, clap, 0.34, -0.1)
            if bar % 4 == 3 and s >= 12:  # a roll before the next turn
                add(q, tak, 0.34, 0.3)
                add(q + b16 / 2, tak, 0.24, 0.3)
            add(q, jing, [0.75, 0.35, 0.95, 0.4][s % 4], -0.35)
            if s in (0, 3, 6, 10, 12):
                add(q, tone(hz(ch) / (4 if hz(ch) > 230 else 2), 0.3, "bass"), 0.11)
            if s % 4 == 2:  # accordion off the beat: this is what makes feet move
                for m in (0, 2, 4):
                    add(q, tone(hz(ch + m), b16 * 1.5, "acc"), 0.08, -0.3)
            if s % 2 == 0 and mel[s // 2] is not None:
                f = hz(mel[s // 2])
                add(q, pluck(f), 0.62, 0.2)
                add(q + b16, pluck(f), 0.30, 0.2)
                if lead:
                    h = s // 2
                    ln = 2 if h + 1 < 8 and mel[h + 1] is None else 1
                    add(q, tone(f * 2, b16 * 2 * ln * 0.96, "nay"), 0.16, -0.15)
        bar += 1
        t += 4 * b
    out = out[: int(T * SR)]
    d = int(0.011 * SR)
    out[d:] += out[:-d, ::-1] * 0.22  # a small room
    f = np.ones(len(out))
    a, z = int(0.04 * SR), int(1.0 * SR)
    f[:a] = np.linspace(0, 1, a)
    f[-z:] = np.linspace(1, 0, z)
    out = np.tanh(out / (np.sqrt((out ** 2).mean()) * 5.0)) * f[:, None]
    return out / (np.abs(out).max() + 1e-6)


TONE = {  # melody, height, loudness, how the thought ends (up +, down -): a friend in high spirits, not a newsreader
    "ask": (1.50, 1.045, 1.02, 0.03), "wow": (1.80, 1.125, 1.10, 0.05), "joy": (1.70, 1.105, 1.07, 0.04),
    "warm": (1.45, 1.035, 0.97, 0.01), "think": (1.30, 0.985, 0.95, -0.05), "tell": (1.55, 1.055, 1.00, -0.03),
}


QW = r"^(nima|nimani|nimadan|nimaga|nega|necha|nechta|qanday|qanaqa|qaysi|qayer|qayerda|qachon|kim|kimga|kimni|qancha|что|чего|как|какой|какие|какую|сколько|кто|кому|где|когда|почему|зачем|what|how|which|where|when|who|why|ne|nasıl|hangi|kaç|kim|nerede|neden)$"
NUM = r"^(ikki|uch|to'rt|besh|olti|yetti|sakkiz|to'qqiz|o'n|yigirma|o'ttiz|ellik|yuz|ming)(ta|inchi)?$|^(bitta|birinchi|hamma|hammasi|hammamizga|два|три|пять|десять|двадцать|одна|один|все|всё|two|three|five|ten|twenty|one|all|first|iki|üç|beş|on|yirmi|tek|hepsi)$|\\d"
WEAK = r"^(yor|va|ham|uchun|bilan|deb|esa|bu|shu|u|uni|bir|eng|men|siz|и|а|в|на|с|у|к|по|о|не|это|вы|мы|я|the|a|an|and|of|to|in|on|is|it|for|you|we|ve|bir|bu|için|ile|da|de)$"


def stress(wt):
    """as an announcer reads: one word of every phrase carries the weight (in Uzbek the one before the verb), the phrase ends are marked"""
    out, cur = [], []
    low = lambda w: re.sub(r"^\W+|\W+$", "", w.lower()).replace("ş", "sh").replace("ç", "ch").replace("ö", "o'").replace("ğ", "g'")
    for i, w in enumerate(wt):
        cur.append(w)
        if re.search(r"[,.!?:;…]\W*$", w[2]) or i == len(wt) - 1:
            L = [low(x[2]) for x in cur]
            c = [j for j, x in enumerate(L) if re.match(QW, x)] or [j for j, x in enumerate(L) if re.search(NUM, x)]
            c = c or [j for j in range(len(L) - 2, -1, -1) if len(L[j]) > 2 and not re.match(WEAK, L[j]) and not re.search(r"ib$", L[j])] or [len(L) - 1]
            f = cur[c[0]]
            out.append((cur[0][0], cur[-1][1], f[0], f[1], w[2].strip("\"»”')]*")[-1:], 1.0 if len(L) > 1 else 0.45))
            cur = []
    return out


def breathe(a, wt, gap=0.21):
    """a clear breath after every comma: returns the voice and how the time has moved"""
    out, pos, sh, T0, D = [], 0, 0.0, [0.0], [0.0]
    for (u, z, w), nx in zip(wt, wt[1:]):
        if not re.search(r"[,:;–—]\W*$", w):
            continue
        lo, hi = int(max(u, z - 0.05) * SR), int(min(nx[0] + 0.06, nx[1]) * SR)
        if hi - lo < SR // 50:
            continue
        n = SR // 100
        e = np.sqrt(np.convolve(np.asarray(a[lo:hi], np.float64) ** 2, np.ones(n) / n, "same"))
        if e.min() > 0.25 * np.sqrt((a ** 2).mean()):  # the words are joined: no hole inside a sound
            continue
        c = lo + int(e.argmin())
        add = max(0.0, gap - max(0.0, nx[0] - z))
        if add < 0.03:
            continue
        r = min(SR // 200, c - pos, len(a) - c)
        x, y = a[pos:c].copy(), np.zeros(int(add * SR), np.float32)
        x[-r:] *= np.linspace(1, 0, r)
        out += [x, y]
        a = a.copy()
        a[c:c + r] *= np.linspace(0, 1, r)
        pos = c
        T0 += [c / SR - 1e-4, c / SR]
        D += [sh, sh + add]
        sh += add
    out.append(a[pos:])
    f = lambda t: float(t + np.interp(t, T0, D))
    return np.concatenate(out), f


def lively(a, sen, ex=1.0, foc=(), an=1.0):
    """every sentence gets the tone of its feeling: how far the melody goes, how high it is and how the thought ends.
    Only the melody is moved (overlap-add), the sound of the voice itself stays as it was recorded"""
    try:
        import parselmouth
        from parselmouth.praat import call
    except Exception:
        return a
    try:
        snd = parselmouth.Sound(np.asarray(a, np.float64), SR)
        q = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=560).selected_array["frequency"]
        if (q > 0).sum() < 15:
            return a
        md = float(np.median(q[q > 0]))
        lo, hi = max(60, md * 0.52), min(640, md * 2.1)
        pt = snd.to_pitch_ac(time_step=0.01, pitch_floor=lo, pitch_ceiling=hi)
        f0, t = pt.selected_array["frequency"], pt.xs()
        v = f0 > 0
        if v.sum() < 15:
            return a
        m = np.exp(np.mean(np.log(f0[v])))
        P = np.tile(np.array(TONE["tell"][:3]), (len(t), 1))
        for i, (u, z, f, w) in enumerate(sen or []):
            j = (t >= (u - 0.08 if i else -1)) & (t < (sen[i + 1][0] - 0.08 if i + 1 < len(sen) else 1e9))
            P[j] = TONE[f][:3]
            en = np.clip(1 - np.abs(t - (z - 0.05)) / 0.34, 0, 1)
            if f == "ask" and re.search(r"m[iı]\W*$", w.lower()):  # «…mi?» goes up at the very end
                P[:, 1] += 0.13 * en
            else:
                P[:, 1] += TONE[f][3] * an * en
            if f in ("joy", "wow", "warm"):  # the voice opens at the beginning, as when one meets a friend
                P[:, 1] += 0.05 * an * np.clip(1 - np.abs(t - u - 0.16) / 0.30, 0, 1)
        for u, z, p0, p1, e, k_ in foc:  # the weight of the phrase: by melody more than by force
            b = np.clip(1 - np.abs(t - (p0 + p1) / 2) / ((p1 - p0) / 2 + 0.10), 0, 1)
            b = b * b * (3 - 2 * b) * k_
            j = (t >= u - 0.03) & (t <= z + 0.03)
            P[:, 1] += an * (0.105 * b - 0.015 * j * (1 - b))
            P[:, 2] *= 1 + an * (0.12 * b - 0.02 * j * (1 - b))
            if e in ",;:":  # more is coming: the voice stays up before the comma
                P[:, 1] += 0.06 * an * np.clip(1 - np.abs(t - z) / 0.22, 0, 1)
        k = np.exp(-0.5 * (np.arange(-24, 25) / 8.0) ** 2)
        for i in range(3):
            P[:, i] = np.convolve(np.pad(P[:, i], 24, mode="edge"), k / k.sum(), "valid")
        g = np.clip(m * P[:, 1] * (np.where(v, f0, m) / m) ** (P[:, 0] * ex), md * 0.62, md * 2.2)
        mn = call(snd, "To Manipulation", 0.01, lo, hi)
        tr = call("Create PitchTier", "x", 0, snd.duration)
        for x, y in zip(t[v], g[v]):
            call(tr, "Add point", float(x), float(y))
        call([tr, mn], "Replace pitch tier")
        y = np.asarray(call(mn, "Get resynthesis (overlap-add)").values[0], np.float64)
        y = np.pad(y, (0, max(0, len(a) - len(y))))[: len(a)]
        y = y * np.interp(np.arange(len(a)) / SR, t, P[:, 2])
        return (y * np.sqrt((np.asarray(a) ** 2).mean() / ((y ** 2).mean() + 1e-12))).astype(np.float32)
    except Exception as e:
        print("lively:", str(e)[:80])
        return a


def studio(a, kid=False):
    """the sound of a good microphone: warm chest, clear consonants, even loudness"""
    try:
        f = "highpass=f=70," + ("" if kid else "equalizer=f=210:t=q:w=0.8:g=1.8,") + "equalizer=f=420:t=q:w=1.2:g=-1.2,equalizer=f=3000:t=q:w=0.9:g=1.6,treble=g=1.5:f=8000,acompressor=threshold=-18dB:ratio=1.8:attack=15:release=180"
        b = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", f, "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"], input=np.asarray(a / (np.abs(a).max() + 1e-6) * 0.7, np.float32).tobytes(), capture_output=True, check=True).stdout
        y = np.frombuffer(b, np.float32)
        return np.pad(y, (0, max(0, len(a) - len(y))))[: len(a)].copy()
    except Exception as e:
        print("studio:", str(e)[:80])
        return a


def mix(tracks, T, seed, key="", fest=0, lang="uz"):
    v = np.zeros(int(T * SR), np.float32)
    for t0, a in tracks:
        i = int(t0 * SR)
        a = a / (np.sqrt((a ** 2).mean()) + 1e-6) * 0.125
        e = min(len(v), i + len(a))
        v[i:e] += a[: e - i]
    m = None
    try:
        m = tune(T, key, fest, lang)
    except Exception as e:
        print("tune:", str(e)[:120])
    if m is None:  # no sound bank on this machine: the plain drum and dutar
        m = music(T, seed)
    # music goes down while speaking
    n = SR // 50
    k = len(v) // n
    e = np.sqrt((v[: k * n].reshape(k, n) ** 2).mean(1))
    d = np.where(e > 0.010, 0.13, 0.60)
    s = np.empty(k)
    c = 0.5
    for i in range(k):
        c += (d[i] - c) * (0.35 if d[i] < c else 0.06)
        s[i] = c
    g = np.interp(np.arange(len(v)), np.arange(k) * n + n / 2, s)
    o = np.repeat(v[:, None], 2, 1) + m[: len(v)] * g[:, None] * 0.62
    return np.tanh(o * 1.15).astype(np.float32)


# ---------- face ----------
def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def back(x):
    x = min(1, max(0, x)) - 1
    return 1 + 2.4 * x ** 3 + 1.4 * x ** 2


def rrect(size, r, fill, sh=18):
    w, h = size
    im = Image.new("RGBA", (w + sh * 4, h + sh * 4), (0, 0, 0, 0))
    s = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle([sh * 2, sh * 2 + 8, sh * 2 + w, sh * 2 + h + 8], r, fill=(0, 0, 0, 90))
    im = Image.alpha_composite(im, s.filter(ImageFilter.GaussianBlur(sh * 0.8)))
    ImageDraw.Draw(im).rounded_rectangle([sh * 2, sh * 2, sh * 2 + w, sh * 2 + h], r, fill=fill)
    return im, sh * 2


def paste(im, lay, x, y, a=1.0):
    if a < 0.995:
        lay = lay.copy()
        lay.putalpha(lay.getchannel("A").point(lambda v: int(v * max(0, a))))
    im.paste(lay, (int(x), int(y)), lay)


def title_card(text, hook):
    px = 84 if hook else 68
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    while True:
        f = font(px)
        L = wrap(d, text, f, 800)
        if len(L) <= 2 or px < 46:
            break
        px -= 4
    w = int(max(d.textlength(x, font=f) for x in L)) + 96
    h = int(len(L) * px * 1.2) + 52
    im, o = rrect((w, h), 34, (255, 206, 58, 255) if hook else (11, 107, 76, 246))
    d = ImageDraw.Draw(im)
    for i, x in enumerate(L):
        d.text((o + w / 2, o + 26 + px * 0.6 + i * px * 1.2), x, font=f, anchor="mm", fill=(32, 24, 8, 255) if hook else (255, 255, 255, 255))
    return im, o


def groups(words_):
    """captions: short groups of words"""
    out, cur = [], []
    for w in words_:
        cur.append(w)
        if len(cur) >= 4 or len(" ".join(x[2] for x in cur)) > 20 or re.search(r"[,.!?:;]$", w[2]):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def cap_img(gr, hi, cache):
    k = (" ".join(x[2] for x in gr), hi)
    if k in cache:
        return cache[k]
    f = font(64)
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    sp = d.textlength(" ", font=f)
    rows, cur, cw = [], [], 0
    for i, x in enumerate(gr):
        w = d.textlength(x[2], font=f)
        if cur and cw + sp + w > 940:
            rows.append(cur)
            cur, cw = [], 0
        cur.append((i, x[2], w))
        cw += w + (sp if len(cur) > 1 else 0)
    rows.append(cur)
    im = Image.new("RGBA", (W, 90 * len(rows) + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for r, row in enumerate(rows):
        x = (W - sum(z[2] for z in row) - sp * (len(row) - 1)) / 2
        for i, t, w in row:
            d.text((x, 20 + r * 90), t, font=f, fill=(255, 214, 64, 255) if i == hi else (255, 255, 255, 255), stroke_width=7, stroke_fill=(12, 20, 18, 235))
            x += w + sp
    cache[k] = im
    return im


def word_times(shown, vis, dur, words):
    """times of the shown words"""
    ws = shown.split()
    if words and len(words) == len(ws):
        return [(a, a + b, w) for (a, b, _), w in zip(words, ws)]
    if not vis:
        return [(dur * i / len(ws), dur * (i + 1) / len(ws), w) for i, w in enumerate(ws)]
    ln = [len(re.sub(r"\W", "", w)) + 0.6 for w in ws]
    acc = np.concatenate([[0], np.cumsum(ln)]) / sum(ln)
    st = np.array([v[0] for v in vis] + [vis[-1][1]])
    pos = np.linspace(0, 1, len(st))
    t = np.interp(acc, pos, st)
    return [(t[i], t[i + 1], w) for i, w in enumerate(ws)]


FEEL = [
    ("wow", r"\b(voy|zo'?r|rostdan|ajoyib|mana|qarang|eshiting|ого|ух ты|здорово|правда|смотрите|слушайте|вот это|wow|oh|nice|look|listen|amazing|vay|harika|bakın|dinleyin|gerçekten)"),
    ("warm", r"\b(rahmat|sog'|salomat|tinch|orzu|mehr|baxt|oila|ota-?ona|qadrli|yaxshi niyat|omad|спасибо|здоров|мир[аеу]?\b|мечт|счаст|семь|дорог|удач|thank|dream|health|family|happ|teşekkür|sağlık|mutlu|aile|hayal)"),
    ("think", r"\b(xato|qiyin|topolma|topilma|charcha|muammo|unut|bo'lmagan|kutasiz|vaqt yo'q|sarhisob|ошиб|трудн|сложн|устал|пробл|не успе|забы|mistake|hard|problem|forget|tired|hata|zor|yorul|unut)"),
]


def feeling(t):
    q = re.sub(r"[ʻʼ‘’`]", "'", t.lower())
    q += " | " + q.replace("ş", "sh").replace("ç", "ch").replace("ö", "o'").replace("ğ", "g'")
    if "?" in t:
        return "ask"
    for k, r in FEEL:
        if re.search(r, q) and (k != "wow" or "!" in t):
            return k
    return "joy" if "!" in t else "tell"


def sentences(wt):
    """[(start, end, feeling, text)] of one scene from the times of its words"""
    out, cur = [], []
    for w in wt:
        cur.append(w)
        if re.search(r"[.!?…][\"»”')]*$", w[2]):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(c[0][0], c[-1][1], feeling(" ".join(x[2] for x in c)), " ".join(x[2] for x in c)) for c in out]


# ---------- moving presenters ----------
NOW = [0]
MOOD = {"on": None, "off": None}  # the one who speaks and the one who listens
# brows, smile, nod, turn, eyes wide, frown, one brow, lean to a shoulder
FACE = {  # a smile is an answer to something, not a mask: calm talk is calm
    "ask": (0.60, -0.35, -0.25, 0.35, 0.45, 0.0, 0.60, 0.85),
    "wow": (1.10, 0.45, -0.20, 0.00, 0.70, 0.0, 0.00, -0.35),
    "joy": (0.40, 0.95, 0.20, -0.20, -0.30, 0.0, 0.00, -0.55),
    "warm": (0.35, 0.45, 0.30, 0.10, -0.10, 0.0, 0.00, 0.80),
    "think": (0.05, -0.95, 0.15, 0.30, -0.10, 0.65, 0.00, 0.60),
    "tell": (0.15, -0.30, 0.00, 0.00, 0.05, 0.0, 0.10, 0.20),
}
HEAR = {  # how the other one takes it
    "ask": (0.35, -0.55, 0.25, 0.60, 0.10, 0.35, 0.0, -0.60),
    "wow": (0.90, 0.35, 0.00, 0.50, 0.50, 0.0, 0.0, 0.40),
    "joy": (0.30, 0.80, 0.25, 0.60, -0.25, 0.0, 0.0, 0.50),
    "warm": (0.25, 0.40, 0.30, 0.60, -0.10, 0.0, 0.0, -0.70),
    "think": (0.10, -0.85, 0.25, 0.50, 0.00, 0.40, 0.0, -0.50),
    "tell": (0.15, -0.35, 0.10, 0.60, 0.00, 0.0, 0.0, 0.25),
}


def moods(S, n, fps, many):
    """what the faces feel: every sentence has its own feeling that comes and goes softly; brows and nods follow the strong
    words; the one who listens answers with the face a little later"""
    E, F = np.zeros((n, 8)), np.zeros((n, 8))
    t = np.arange(n) / fps
    hump = lambda c, a, b: np.where(t < c, np.exp(-(((t - c) / a) ** 2)), np.exp(-(((t - c) / b) ** 2)))
    E[:, 1], F[:, 1] = 0.2, 0.1
    no = 0
    for k, s in enumerate(S):
        a, d = s["t0"], s["d"]
        X = s.get("sen") or [(0, d, feeling(s["say"]), s["say"])]
        for j, (u, v, m, _) in enumerate(X):
            no += 1
            sg = 1 if no % 2 else -1
            i0, i1 = int(max(0, a + u - 0.14) * fps), int((a + (X[j + 1][0] - 0.14 if j + 1 < len(X) else s["t1"] - a)) * fps)
            f, h = np.array(FACE[m]), np.array(HEAR[m])
            f[3] *= sg
            f[7] *= sg
            E[i0:i1] = f
            y0 = min(n, i0 + int(0.32 * fps))
            F[y0 : min(n, i1 + int(0.32 * fps))] = h
            if m == "ask":  # the question stays in the face for a moment
                E[:, 0] += 0.45 * hump(a + v - 0.1, 0.35, 0.45)
            if m in ("joy", "wow", "warm"):  # and a joyful word ends with a real smile
                E[:, 1] += 0.35 * hump(a + v + 0.1, 0.35, 0.6)
    if S:  # said everything: the lips close and only a kind look stays
        z = int((S[-1]["t0"] + S[-1]["d"]) * fps)
        E[z:, 1], F[z:, 1] = 0.45, 0.40
    w = np.exp(-0.5 * (np.arange(-14, 15) / 4.2) ** 2)
    w /= w.sum()
    for A in (E, F):
        for j in range(8):
            A[:, j] = np.convolve(np.pad(A[:, j], 14, mode="edge"), w, "valid")
    for k, s in enumerate(S):
        a, d = s["t0"], s["d"]
        e = np.asarray(s["env"], float)
        g = np.exp(-0.5 * (np.arange(-14, 15) / 6.0) ** 2)
        e = np.convolve(e, g / g.sum(), "same")
        e = e / (e.max() + 1e-6)
        B, last = [], -9
        for i in range(3, len(e) - 3):
            if e[i] > 0.52 and e[i] == e[max(0, i - 18) : i + 19].max() and i / 100 - last > 0.62:
                last = i / 100
                B.append((last, e[i]))
        for j, (c, g_) in enumerate(B):
            up = [0.55, 0.10, 0.35, 0.05][(j + k) % 4]
            E[:, 0] += up * hump(a + c - 0.05, 0.16, 0.34)
            E[:, 2] += (0.8 if j % 2 == 0 else 0.4) * g_ * hump(a + c + 0.02, 0.12, 0.26)
            E[:, 3] += (0.45 if (j + k) % 2 else -0.45) * hump(a + c + 0.1, 0.30, 0.55)
        F[:, 2] += 0.9 * hump(a + d * 0.62, 0.14, 0.3) + 0.6 * hump(a + d * 0.62 + 0.42, 0.14, 0.3)
    E[:, 3] += 0.35 * np.sin(t * 0.83 + 1) + 0.25 * np.sin(t * 1.91)
    g = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    g /= g.sum()
    lo, hi = [0, -1.05, -1, -1.2, -0.45, 0, 0, -1], [1.35, 1.25, 1.2, 1.2, 0.8, 0.7, 0.8, 1]
    for A in (E, F):
        for j in range(8):
            A[:, j] = np.convolve(np.pad(A[:, j], 6, mode="edge"), g, "valid").clip(lo[j], hi[j])
    return E, F


class Clip:
    """bl/<name>.mp4: picture on the left, its mask on the right"""
    def __init__(self, base, name, meta):
        f = os.path.join(base, name + ".mp4")
        w, h = meta["w"], meta["h"]
        raw = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", f, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]), np.uint8)
        v = raw.reshape(-1, h, w * 2, 3)
        self.v, self.w, self.h, self.n = v, w, h, len(v)
        self.fps = meta.get("fps", 24)
        self.box = meta["box"]  # x0, y0, x1, y1 of the person over the whole clip
        self.loop = meta.get("loop", 1)
        self.meta, self.fx = meta, None
        self.live, self.name = None, name
        self.mir = meta.get("mir", 0)
        self.kid = name[:1] in "az"
        self.eye = (meta.get("ey") or [[0, 0]])[0][1]
        self.ft = meta.get("ft")
        if "wd" in meta:  # lips: rows = rounding, columns = opening, all made from this very picture
            self.tr, self.wd, self.no, self.o0, self.z = meta["tr"], meta["wd"], meta["no"], meta["o0"], meta["z"]
            self.m = meta["m"]
            sh = np.asarray(Image.open(os.path.join(base, name + "_l.webp")).convert("RGB")).astype(np.float32)
            tw, th = (self.m[2] - self.m[0]) * self.z, (self.m[3] - self.m[1]) * self.z
            self.S = [[sh[r * th : r * th + th, c * tw : c * tw + tw] for c in range(self.no)] for r in range(len(self.wd))]
            k = Image.new("L", (tw, th), 0)
            e = max(3, tw * 0.05)
            ImageDraw.Draw(k).rectangle([e, e, tw - e, th - e], fill=255)
            self.mk = k.filter(ImageFilter.GaussianBlur(e / 2))
            for R in self.S if name in ("op", "ap") else []:
                R[0] = self.shut(R[0])
        else:
            self.S = None

    def shut(self, a):
        """the first picture of the mouth must be really closed: where a line of teeth is left, the lips are drawn together"""
        h, w = a.shape[:2]
        t = (a.max(2) - a.min(2) < 0.22 * a.max(2)) & (a.mean(2) > 150)
        t[: int(h * 0.27)] = t[int(h * 0.45) :] = False
        t[:, : int(w * 0.24)] = t[:, int(w * 0.76) :] = False
        t = np.asarray(Image.fromarray((t * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
        a = a.copy()
        g = np.zeros((h, w), np.float32)
        for x in np.where(t.any(0))[0]:
            y = np.where(t[:, x])[0]
            u, v = max(1, y[0] - 1), min(h - 2, y[-1] + 1)
            k = np.linspace(0, 1, v - u + 1)[:, None]
            a[u : v + 1, x] = a[u - 1, x] * (1 - k) + a[v + 1, x] * k
            g[int(round(u + (v - u) * 0.55)), x] = 1
        g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))).astype(np.float32)[..., None] / 255
        return a * (1 - np.clip(g * 1.7, 0, 0.62))

    def feel(self, a, i, m):
        """feelings: brows, smile with cheeks and lower lids, a small turn and nod of the face"""
        if self.fx is None:
            self.fx = self._basis()
        if not self.fx or m is None:
            return a
        x0, y0, x1, y1, B, c = self.fx
        m = list(m) + [0.0] * (8 - len(m))
        p, q, tx, ty = self.tr[i]
        x, y = c[0] - c[2], c[1] - c[3]
        sx, sy = int(round(p * x - q * y + tx - c[0])), int(round(q * x + p * y + ty - c[1]))
        X0, Y0 = x0 + sx, y0 + sy
        if X0 < 0 or Y0 < 0 or X0 + x1 - x0 > self.w or Y0 + y1 - y0 > a.shape[0]:
            return a
        if self.kid:  # big eyes and a small mouth need less
            m[1], m[4], m[5] = min(m[1], 0.95), m[4] * 0.55, m[5] * 0.7
        sm = m[1]
        dx = B[1] * sm + B[3] * m[3] + B[7] * m[5] + B[9] * m[7]
        dy = B[0] * m[0] + B[2] * sm + B[4] * m[2] + B[5] * m[4] + B[6] * m[5] + B[8] * m[6] + B[10] * m[7]
        R = a[Y0 : Y0 + y1 - y0, X0 : X0 + x1 - x0].astype(np.float32)
        h, w = R.shape[:2]
        gx = np.clip(np.arange(w, dtype=np.float32)[None] - dx, 0, w - 1.001)
        gy = np.clip(np.arange(h, dtype=np.float32)[:, None] - dy, 0, h - 1.001)
        ix, iy = gx.astype(np.int32), gy.astype(np.int32)
        fx, fy = (gx - ix)[..., None], (gy - iy)[..., None]
        k = iy * w + ix
        F = R.reshape(-1, 3)
        o = (F[k] * (1 - fx) + F[k + 1] * fx) * (1 - fy) + (F[k + w] * (1 - fx) + F[k + w + 1] * fx) * fy
        a = a.copy()
        a[Y0 : Y0 + h, X0 : X0 + w] = np.clip(o, 0, 255).astype(np.uint8)
        return a

    def _basis(self):
        M = self.meta
        if not (M.get("fc") and M.get("ey") and M.get("mo") and self.S):
            return False
        a, b, c, d = M["fc"]
        fw, fh = c - a, d - b
        x0, x1 = max(0, int(a - 0.12 * fw)), min(self.w, int(c + 0.12 * fw))
        y0, y1 = max(0, int(b - 0.12 * fh)), min(self.h, int(d + 0.22 * fh))
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        g = lambda cx, cy, sx, sy: np.exp(-0.5 * (((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
        brow, lid = 0, 0
        for ex, ey, hw, hh in M["ey"]:
            hh = max(hh, hw * 0.38)
            brow = brow - g(ex, ey - 2.7 * hh, 1.15 * hw, 1.05 * hh)
            lid = lid - g(ex, ey + 1.15 * hh, 0.95 * hw, 0.5 * hh)
        # 4 eyes wide (+) or smiling narrow (-), 5 a thoughtful frown, 6 one brow up, 7 the head leans to a shoulder
        wide, fin, fdy, one = 0, 0, 0, 0
        cxf = (a + c) / 2
        for j, (ex, ey, hw, hh) in enumerate(M["ey"]):
            hh = max(hh, hw * 0.38)
            wide = wide - g(ex, ey - 0.75 * hh, 0.95 * hw, 0.55 * hh) + 0.45 * g(ex, ey + 0.95 * hh, 0.95 * hw, 0.5 * hh)
            ix = ex + (0.75 * hw if ex < cxf else -0.75 * hw)  # the inner end of the brow
            fin = fin + (1 if ex < cxf else -1) * g(ix, ey - 2.5 * hh, 0.7 * hw, 0.9 * hh)
            fdy = fdy + g(ix, ey - 2.4 * hh, 0.75 * hw, 0.95 * hh) - 0.35 * g(ex - (1 if ex < cxf else -1) * 0.8 * hw, ey - 2.6 * hh, 0.6 * hw, 0.9 * hh)
            if j == 1:
                one = -g(ex, ey - 2.7 * hh, 1.15 * hw, 1.05 * hh)
        mx, my, mw = M["mo"]
        sdx = 0.10 * mw * (g(mx + mw, my, 0.42 * mw, 0.36 * mw) - g(mx - mw, my, 0.42 * mw, 0.36 * mw))
        sdy = -0.085 * mw * (g(mx + mw, my, 0.42 * mw, 0.36 * mw) + g(mx - mw, my, 0.42 * mw, 0.36 * mw)) - 0.075 * mw * (g(mx + 1.25 * mw, my - 0.85 * mw, 0.55 * mw, 0.5 * mw) + g(mx - 1.25 * mw, my - 0.85 * mw, 0.55 * mw, 0.5 * mw))
        eh = max(M["ey"][0][3], M["ey"][0][2] * 0.38)
        e2 = ((X - (a + c) / 2) / (0.50 * fw)) ** 2 + ((Y - (b + d) / 2) / (0.58 * fh)) ** 2
        bump = np.clip(1 - e2, 0, 1) ** 1.5
        # nothing moves at the edge of the piece, so no seam can be seen
        ed = np.minimum(np.minimum(X - x0, x1 - 1 - X) / (0.08 * fw), np.minimum(Y - y0, y1 - 1 - Y) / (0.08 * fh)).clip(0, 1)
        T = np.array(self.tr)[:, 2:].mean(0)
        soft = np.clip(1 - ((X - cxf) / (0.56 * fw)) ** 2 - ((Y - (b + d) / 2) / (0.62 * fh)) ** 2, 0, 1)
        rot = math.radians(2.6)
        return x0, y0, x1, y1, [f.astype(np.float32) * ed for f in (brow * 0.040 * fh, sdx, sdy + lid * 0.30 * eh, bump * 0.030 * fw, bump * 0.030 * fh, wide * 0.30 * eh, fdy * 0.026 * fh, fin * 0.018 * fw, one * 0.040 * fh, -(Y - (b + d) / 2) * soft * rot, (X - cxf) * soft * rot)], (float((a + c) / 2), float((b + d) / 2), float(T[0]), float(T[1]))

    def at(self, t, L):
        """frame number: a walk or a spin plays once, the rest swings to and fro"""
        if not self.loop:
            return min(self.n - 1, int(t * max(13.0, min(self.fps, (self.n - 1) / max(0.3, L)))))
        if self.loop == 2:  # made as a closed circle
            return int(t * self.fps) % self.n
        k = int(t * self.fps * 0.92) % max(1, 2 * self.n - 2)
        return k if k < self.n else 2 * self.n - 2 - k

    def say(self, i, w):
        """frame i with the mouth w = (speaking, opening, rounding)"""
        a = self.v[i]
        if not self.S:
            return a[:, : self.w]
        p_, o_, r_ = w or (0.0, 0.0, 0.0)
        md = MOOD["on"] if w else MOOD["off"]
        sm = float(md[1]) if md is not None else 0.0
        o = o_ * p_ * (self.no - 1)  # who does not speak keeps the lips together
        r = min(max(r_ * p_ + 0.42 * sm * (1 - 0.6 * p_), self.wd[0]), self.wd[-1])
        ri = max(0, min(len(self.wd) - 2, sum(1 for x in self.wd if x <= r) - 1))
        fr = (r - self.wd[ri]) / (self.wd[ri + 1] - self.wd[ri])
        oi = max(0, min(self.no - 2, int(o)))
        fo = min(1.0, max(0.0, o - oi))
        S = self.S
        sp = (S[ri][oi] * (1 - fo) + S[ri][oi + 1] * fo) * (1 - fr) + (S[ri + 1][oi] * (1 - fo) + S[ri + 1][oi + 1] * fo) * fr
        im = Image.fromarray(a[:, : self.w])
        p, q, tx, ty = self.tr[i]
        x0, y0, x1, y1 = self.m
        cx, cy = p * (x0 + x1) / 2 - q * (y0 + y1) / 2 + tx, q * (x0 + x1) / 2 + p * (y0 + y1) / 2 + ty
        bw, bh = int((x1 - x0) * 0.56) + 6, int((y1 - y0) * 0.60) + 6
        X, Y = int(cx) - bw, int(cy) - bh
        d, z = p * p + q * q, self.z
        # frame pixel -> rest picture -> tile
        A = (z * p / d, z * q / d, z * ((p * (X - tx) + q * (Y - ty)) / d - x0), -z * q / d, z * p / d, z * ((-q * (X - tx) + p * (Y - ty)) / d - y0))
        t = Image.fromarray(np.clip(sp, 0, 255).astype(np.uint8)).transform((2 * bw, 2 * bh), Image.AFFINE, A, Image.BICUBIC)
        im.paste(t, (X, Y), self.mk.transform((2 * bw, 2 * bh), Image.AFFINE, A, Image.BILINEAR))
        return self.feel(np.asarray(im), i, MOOD["on"] if w else MOOD["off"])

    def talk(self, i, w):
        if self.live:  # a face drawn anew for this very moment
            rgb, al = self.live.talk(i, NOW[0])
            return Image.fromarray(np.dstack([rgb * al[..., None], al * 255]).astype(np.uint8), "RGBa")
        al = np.clip((self.v[i][:, self.w :, 0].astype(np.float32) - 12) / 231, 0, 1)[..., None]
        return Image.fromarray(np.dstack([self.say(i, w).astype(np.float32) * al, al * 255]).astype(np.uint8), "RGBa")

    def img(self, i, height, w=None):
        """premultiplied person, scaled so that the standing height of the box = height"""
        x0, y0, x1, y1 = self.box
        z = height / (y1 - y0)
        a = self.v[i]
        if self.live:
            rgb, al = self.live.talk(i, NOW[0])
            rgb, al = rgb[y0:y1, x0:x1], al[y0:y1, x0:x1, None]
        else:
            rgb = self.say(i, w)[y0:y1, x0:x1].astype(np.float32)
            al = np.clip((a[y0:y1, self.w + x0 : self.w + x1, 0].astype(np.float32) - 12) / 231, 0, 1)[..., None]
        d = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])  # the bright green of the screen left between a braid and the neck
        g = (np.clip((d - 26) / 26, 0, 1) * (rgb[..., 1] > 105)).astype(np.float32)
        if g.any():
            g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)), np.float32) / 255
            g[int(len(g) * 0.32) :] = 0  # below the head only the colour is corrected
            al = al * (1 - g[..., None])
            rgb = np.dstack([rgb[..., 0], np.minimum(rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2]) + 14), rgb[..., 2]])
        if self.name == "zp":  # her knees were cut out together with the green: the stockings go on up to the dress
            h_ = len(al)
            r1, r0 = int(h_ * 0.775), int(h_ * 0.685)
            on = np.convolve(al[r1, :, 0] > 0.9, np.ones(5), "same") >= 5
            rgb, al = rgb.copy(), al.copy()
            for r in range(r1, r0, -1):
                m = np.where(on)[0]
                q = al[r, m]
                rgb[r, m] = rgb[r, m] * q + rgb[r1, m] * (1 - q)
                al[r, m] = 1
        im = Image.fromarray(np.dstack([rgb * al, al * 255]).astype(np.uint8), "RGBa")
        if self.mir:  # every open hand points to the right
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return im.resize((max(1, round((x1 - x0) * z)), max(1, round(height))), Image.LANCZOS if z < 1 else Image.BICUBIC)


CHIN = {"m": 0.468, "n": 0.457, "g": 0.418, "l": 0.464, "s": 0.543, "r": 0.427, "j": 0.429, "t": 0.376}  # where the chin is in the picture: the words stay under it
FIRM = "mnglsrjt"  # presenters made for firms: one still picture each, bl/f_<letter>.webp = picture | mask | jacket


class Still(Clip):
    """a firm's own presenter: the jacket takes the colour of the firm, the logo sits on the chest, the chest breathes, the face is always live"""
    def __init__(self, base, h, col="", logo=None):
        import cv2
        a = np.asarray(Image.open(os.path.join(base, "f_" + h + ".webp")).convert("RGB")).astype(np.float32)
        w = self.w = a.shape[1] // 3
        self.h = a.shape[0]
        p, al, k = a[:, :w].copy(), np.clip((a[:, w : 2 * w, 0] - 12) / 231, 0, 1), np.clip((a[:, 2 * w :, :1] - 20) / 210, 0, 1)
        if col:
            c = np.array([int(col[i : i + 2], 16) for i in (1, 3, 5)], np.float32)
            y = p @ np.array([0.30, 0.45, 0.25], np.float32)
            m = float(np.median(y[k[..., 0] > 0.9])) if (k > 0.9).any() else 90.0
            z = (y / max(20.0, m))[..., None]
            n = np.where(z < 1, c * z, c + (255 - c) * np.clip((z - 1) * 0.30, 0, 0.6))  # the folds and the light of the cloth stay
            p = p * (1 - k) + n * k
        if logo is not None:
            d = cv2.distanceTransform((k[..., 0] > 0.8).astype(np.uint8), cv2.DIST_L2, 5)
            d[:, : w // 2] = 0
            d[: int(self.h * 0.60)] = 0
            r = int(w * 0.062)
            d[int(self.h * 0.86) :] = 0
            Y, X = np.mgrid[0 : self.h, 0:w]
            q = np.minimum(d, r * 1.25) - 0.0006 * ((X - w * 0.69) ** 2 + (Y - self.h * 0.78) ** 2)
            y0, x0 = np.unravel_index(int(np.argmax(np.where(d > r * 0.8, q, -1e9))), d.shape)
            if d[y0, x0] > r * 0.8:
                S = 4
                g = logo.convert("RGBA")
                box = g.getchannel("A").getbbox()
                g = g.crop(box) if box else g
                R = r * S
                b = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
                ImageDraw.Draw(b).rounded_rectangle([0, 0, 2 * R - 1, 2 * R - 1], R // 3, fill=(250, 250, 248, 255), outline=(205, 205, 200, 255), width=S)
                f = min(1.62 * R / g.width, 1.62 * R / g.height)
                g = g.resize((max(1, int(g.width * f)), max(1, int(g.height * f))), Image.LANCZOS)
                b.alpha_composite(g, (R - g.width // 2, R - g.height // 2))
                sh = Image.new("RGBA", (w, self.h), (0, 0, 0, 0))
                ImageDraw.Draw(sh).rounded_rectangle([x0 - r + 2, y0 - r + 4, x0 + r + 2, y0 + r + 4], r // 3, fill=(0, 0, 0, 120))
                im = Image.alpha_composite(Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)).convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(4)))
                b = b.resize((2 * r, 2 * r), Image.LANCZOS)
                im.paste(b, (int(x0) - r, int(y0) - r), b)
                p = np.asarray(im.convert("RGB")).astype(np.float32)
        self.a = np.concatenate([np.clip(p, 0, 255), np.repeat(al[..., None] * 231 + 12, 3, 2)], 1).astype(np.uint8)
        self.n, self.fps, self.box, self.loop, self.meta, self.fx = 96, 24, [0, 0, w, self.h], 2, {}, None
        self.live, self.name, self.mir, self.kid, self.eye, self.ft, self.S, self.still = None, "f" + h, 0, False, 0, None, None, 1
        self.tr = [[1.0, 0.0, 0.0, 0.0]] * self.n
        self.v, self.cv, self.got = self, cv2, (-1, None)
        self.gx, self.gy = np.meshgrid(np.arange(2 * w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        self.low = np.clip((self.gy - 0.66 * self.h) / (0.20 * self.h), 0, 1) ** 2

    def __getitem__(self, i):
        i = int(i) % self.n
        if self.got[0] != i:
            y = 3.2 * (0.5 - 0.5 * math.cos(2 * math.pi * i / self.n))
            self.got = i, self.cv.remap(self.a, self.gx, self.gy + y * self.low, self.cv.INTER_LINEAR, borderMode=self.cv.BORDER_REPLICATE)
        return self.got[1]


class Goods:
    """a photo of the firm's product: a card beside the presenter, or the whole screen for a moment"""
    def __init__(self, im, rim):
        self.rim = rim
        k = max(720 / im.width, 1280 / im.height)
        g = im.resize((int(im.width * k) + 1, int(im.height * k) + 1), Image.BILINEAR)
        g = g.crop(((g.width - 720) // 2, (g.height - 1280) // 2, (g.width - 720) // 2 + 720, (g.height - 1280) // 2 + 1280)).filter(ImageFilter.GaussianBlur(34))
        g = Image.blend(g, Image.new("RGB", g.size, (20, 24, 30)), 0.28)
        z = min(560 / im.width, 760 / im.height)
        x = im.resize((max(1, int(im.width * z)), max(1, int(im.height * z))), Image.LANCZOS)
        m = Image.new("L", x.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, x.width - 1, x.height - 1], 28, fill=255)
        g.paste(x, ((720 - x.width) // 2, 640 - x.height // 2), m)
        self.full = g
        f = min(1.25, max(0.72, im.width / im.height))  # the card keeps the shape of the photo
        self.cw, self.ch = (500, int(500 / f)) if f > 1 else (int(560 * f), 560)
        k = max(self.cw / im.width, self.ch / im.height)
        c = im.resize((int(im.width * k) + 1, int(im.height * k) + 1), Image.LANCZOS)
        self.c = c.crop(((c.width - self.cw) // 2, (c.height - self.ch) // 2, (c.width - self.cw) // 2 + self.cw, (c.height - self.ch) // 2 + self.ch))

    def at(self, t):
        return self.full

    def img(self, u, r):
        return frame_of(self.c, self.cw, self.ch, self.rim, 12, 30).rotate(r, Image.BICUBIC, expand=True)


def warp(f, m):
    """turns and scales a layer to the whole picture; quicker with OpenCV when it is there"""
    try:
        import cv2
    except ImportError:
        return f.transform((W, H), Image.AFFINE, m, Image.BICUBIC)
    # half a pixel: Pillow counts from the corner of a pixel, OpenCV from its middle
    a, b, c, d, e, g = m
    M = np.array([[a, b, c + (a + b - 1) / 2], [d, e, g + (d + e - 1) / 2]], np.float64)
    r = cv2.warpAffine(np.asarray(f), M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
    r[..., :3] = np.minimum(r[..., :3], r[..., 3:])
    return Image.fromarray(r, f.mode)


def over(im, lay, x, y):
    """premultiplied layer over an RGB picture"""
    x, y = int(round(x)), int(round(y))
    bx = (max(0, x), max(0, y), min(im.width, x + lay.width), min(im.height, y + lay.height))
    if bx[2] <= bx[0] or bx[3] <= bx[1]:
        return
    c = np.asarray(lay.crop((bx[0] - x, bx[1] - y, bx[2] - x, bx[3] - y))).astype(np.uint16)
    b = np.asarray(im.crop(bx)).astype(np.uint16)
    im.paste(Image.fromarray(np.minimum(255, c[..., :3] + b * (255 - c[..., 3:]) // 255).astype(np.uint8)), bx[:2])


# ---------- our works on the screens ----------
def chrome():
    for c in [os.environ.get("CHROME"), "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "/opt/pw-browsers/chromium"]:
        if c and (shutil.which(c) or os.path.isfile(c)):
            return c
    return None


def shoot(urls):
    """phone-size pictures of the real pages: {url: Image}. A page that does not open is skipped"""
    C = chrome()
    R = {}
    if not C:
        return R
    def one(u):
        d = tempfile.mkdtemp()
        f = os.path.join(d, "s.png")
        try:
            subprocess.run([C, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--lang=uz", "--user-data-dir=" + d + "/p", "--force-device-scale-factor=1.5", "--window-size=500,2300", "--virtual-time-budget=7000", "--timeout=25000", "--screenshot=" + f, u], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            im = Image.open(f).convert("RGB")
            # empty bottom of a short page is cut off
            a = np.asarray(im.convert("L")).astype(np.int16)
            on = np.where((a.max(1) - a.min(1)) > 14)[0]
            if len(on) < 200 or on[-1] < 700:
                return
            R[u] = im.crop((0, 0, im.width, min(im.height, on[-1] + 40)))
        except Exception as e:
            print("shot:", u.split("?")[0], str(e)[:80])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    with ThreadPoolExecutor(3) as p:
        list(p.map(one, urls))
    return R


def works(base):
    return [Image.open(f).convert("RGB") for f in sorted(glob.glob(os.path.join(base, "w_*.webp")))]


class Wall:
    """a big wall of screens with our pages, always moving behind the presenter"""
    def __init__(self, shots, seed):
        self.cw, g = 206, 16
        n = max(3, len(shots))
        self.cols = []
        for j in range(4):
            order = [shots[(j * 2 + i) % len(shots)] for i in range(n if n < 5 else 5)]
            P = []
            for s in order:
                h = min(int(s.height * self.cw / s.width), 430)
                t = s.resize((self.cw, int(s.height * self.cw / s.width)), Image.LANCZOS)
                P.append(t.crop((0, 0, self.cw, h)))
            H_ = sum(p.height + g for p in P)
            c = Image.new("RGB", (self.cw, H_), (7, 40, 32))
            y = 0
            for p in P:
                m = Image.new("L", p.size, 0)
                ImageDraw.Draw(m).rounded_rectangle([0, 0, p.width - 1, p.height - 1], 18, fill=255)
                c.paste(p, (0, y), m)
                y += p.height + g
            c = c.filter(ImageFilter.GaussianBlur(1.1))
            two = Image.new("RGB", (self.cw, H_ + 1300))
            for y in range(0, H_ + 1300, H_):
                two.paste(c, (0, y))
            self.cols.append((two, H_))
        self.g = g
        self.seed = seed
        # light: brighter in the middle, darker at the edges and on the floor
        yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
        l = 0.80 - 0.34 * ((xx / W - 0.5) * 2) ** 2 - 0.22 * np.clip((yy - 1250) / 670, 0, 1) - 0.20 * np.clip((420 - yy) / 420, 0, 1)
        self.l = np.asarray(Image.fromarray(l).resize((W, H), Image.BILINEAR))[..., None]
        self.tint = np.array([6, 46, 36], np.float32) * (1 - self.l) * 1.15

    def frame(self, t, cam=0.0, zoom=1.0, calm=0):
        TW, TH = 860, 1240
        im = Image.new("RGB", (TW, TH), (7, 40, 32))
        x = 6
        for j, (c, h) in enumerate(self.cols):
            v = [30, -24, 36, -28][j]
            o = (t * v + self.seed * 37 * (j + 1)) % h
            im.paste(c.crop((0, int(o), self.cw, int(o) + TH)), (x, 0))
            x += self.cw + self.g
        r = math.radians(-7)
        z = 0.56 / zoom
        cs, sn = math.cos(r) * z, math.sin(r) * z
        cx, cy = TW / 2 + cam, TH / 2
        im = im.transform((W, H), Image.AFFINE, (cs, -sn, cx - cs * W / 2 + sn * H / 2, sn, cs, cy - sn * W / 2 - cs * H / 2), Image.BILINEAR)
        a = np.asarray(im).astype(np.float32) * self.l + self.tint
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ---------- places: every video gets its own ones, our works hang and fly there ----------
LAY = ["float", "arc", "big", "phones", "ribbon", "frames"]
RIM = [(255, 255, 255), (255, 214, 92), (255, 244, 224), (22, 28, 30), (120, 230, 200), (255, 190, 170)]


def plan(n, places):
    """which places, layout, mirror and light belong to video number n: the whole mix does not come back"""
    P = max(1, len(places))
    st = next(x for x in (7, 5, 11, 13, 1) if math.gcd(x, P) == 1)
    k, per = 2 * n, max(1, (P + 1) // 2)
    a, b = places[k * st % P], places[(k + 1) * st % P]
    r = n // per  # how many times all the places were already used
    return [(a, LAY[(n + r) % 6], (n + r) % 2, (r + n) % 5, RIM[(n + r) % 6]), (b, LAY[(n + r + 3) % 6], (n // 2 + r) % 2, (r + n + 2) % 5, RIM[(n + r + 2) % 6])]


def frame_of(shot, w, h, rim, b=9, rad=26, y0=0):
    """a page of ours in a light frame with a shadow"""
    t = shot.resize((w, max(h, int(shot.height * w / shot.width))), Image.LANCZOS).crop((0, y0, w, y0 + h))
    S, p = 2, 26
    f = Image.new("RGBA", ((w + 2 * b + 2 * p) * S, (h + 2 * b + 2 * p) * S), (0, 0, 0, 0))
    ImageDraw.Draw(f).rounded_rectangle([p * S, (p + 10) * S, (p + w + 2 * b) * S, (p + h + 2 * b + 10) * S], (rad + b) * S, fill=(0, 0, 0, 130))
    f = f.filter(ImageFilter.GaussianBlur(10 * S))
    ImageDraw.Draw(f).rounded_rectangle([p * S, p * S, (p + w + 2 * b) * S, (p + h + 2 * b) * S], (rad + b) * S, fill=rim + (255,))
    f = f.resize((w + 2 * b + 2 * p, h + 2 * b + 2 * p), Image.LANCZOS)
    m = Image.new("L", (w * S, h * S), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * S - 1, h * S - 1], rad * S, fill=255)
    f.paste(t, (p + b, p + b), m.resize((w, h), Image.LANCZOS))
    return f


# what is being talked about -> a ready place when there is no footage for it
PLACE = {"reg": "01 13 09", "tong": "09 01 16", "shahar": "05 23 13", "kutub": "07 06", "bozor": "08 17", "ofis": "11 10", "kafe": "10 03", "qishloq": "04 16 14", "yil": "18 15", "salyut": "05 15", "oila": "06 03 21", "usta": "17 12", "yol": "22 23", "dala": "04 14", "komp": "11 20", "sinf": "07 11", "dokon": "08 10", "lab": "20 02", "zavod": "24 20", "qurilish": "05 24", "savdo": "23 24", "uy": "06 21", "shifo": "19 11", "sport": "14 22", "yoshlik": "21 15"}
NEAR = ("yol", "lab", "ofis", "komp", "oila", "sinf", "dokon", "kafe", "bozor", "savdo", "usta", "zavod", "qurilish", "shifo", "yoshlik")  # people or machines stand close there: only close shots of the presenter
WIDE = {"sinf": "kutub", "lab": "kutub", "oila": "tong", "kafe": "tong", "yol": "qishloq", "bozor": "reg", "usta": "reg", "yoshlik": "qishloq"}  # the same subjects with free ground for a standing person
REL = {  # what else can be shown while the same thing is being said
    "kutub": "sinf lab", "sinf": "kutub lab", "lab": "sinf kutub", "ofis": "komp shahar", "komp": "ofis shahar", "oila": "kafe bozor shahar", "tong": "shahar reg qishloq", "shahar": "tong reg qurilish",
    "reg": "tong bozor usta", "bozor": "kafe dokon usta", "dokon": "bozor zavod", "kafe": "bozor oila", "qishloq": "dala yol", "dala": "qishloq yol", "yol": "dala qishloq", "usta": "bozor zavod",
    "zavod": "usta qurilish", "qurilish": "zavod shahar", "yil": "salyut tong", "salyut": "yil reg", "savdo": "bozor dokon", "uy": "oila shahar", "sport": "shahar tong", "yoshlik": "sinf ofis", "shifo": "lab",
}
SUMMER = ("qishloq", "dala", "kafe", "yol")  # not for the New Year
KIN = {"savdo": "dokon", "uy": "shahar", "shifo": "lab", "sport": "tong", "yoshlik": "oila", "salyut": "yil", "komp": "ofis", "bozor": "dokon", "tong": "reg", "zavod": "qurilish"}


LOOKS = [  # every scene has its own light: warm sun, turquoise, rose, clear green, golden evening
    "colorbalance=rs=.03:gs=.0:bs=-.04:rh=.05:gh=.02:bh=-.05", "colorbalance=rs=-.04:gs=.02:bs=.05:rh=.03:gh=.01:bh=-.02",
    "colorbalance=rs=.04:gs=-.02:bs=.03:rh=.04:gh=-.01:bh=.02", "colorbalance=rs=-.02:gs=.03:bs=-.01:rh=.02:gh=.03:bh=-.03", "colorbalance=rs=.02:gs=-.01:bs=.04:rh=.06:gh=.02:bh=-.06",
]


class Footage:
    """moving pictures behind the presenter; when the clip ends it goes back softly. Frames are kept packed: many clips fit in the memory"""
    def __init__(self, src, need, soft=1.0, look=0):
        w, h = 720, 1280
        b = subprocess.run(["ffmpeg", "-v", "error", "-t", f"{min(8, need + 0.5):.2f}", "-i", src, "-an", "-vf", f"fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}" + (f",gblur=sigma={soft}" if soft else ",unsharp=5:5:0.5") + ",vibrance=intensity=0.40,eq=saturation=1.14:contrast=1.06:brightness=0.012," + LOOKS[look % len(LOOKS)] + ",format=yuvj444p", "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "-"], check=True, timeout=240, stdout=subprocess.PIPE).stdout
        self.a = [b"\xff\xd8\xff" + x for x in b.split(b"\xff\xd8\xff")[1:]]
        self.n = len(self.a)
        if self.n < 20:
            raise RuntimeError("short footage")

    def at(self, t):
        i = int(max(0, t) * FPS) % (2 * self.n - 2)
        return Image.open(io.BytesIO(self.a[i if i < self.n else 2 * self.n - 2 - i])).convert("RGB")


def footage_of(base, s, need, fest=0, look=0):
    """the footage of one scene: a real video by its address, then our own clip of the same subject"""
    c = str(s.get("f") or "")
    if s.get("v"):
        p = os.path.join(tempfile.gettempdir(), "v%d.mp4" % (abs(hash(s["v"])) % 10**9))
        try:
            with urllib.request.urlopen(urllib.request.Request(s["v"], headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as q, open(p, "wb") as o:
                o.write(q.read(90_000_000))
            return Footage(p, need, 1.0, look)
        except Exception as e:
            print("footage:", str(e)[:90])
        finally:
            if os.path.exists(p):
                os.remove(p)
    for x in (c + "yy" if fest == 1 else "", c, KIN.get(c)):  # v_oilayy: the family at the New Year table
        p = os.path.join(base, f"v_{x}.mp4")
        if x and os.path.exists(p):
            try:
                return Footage(p, need, 0.8, look)
            except Exception as e:
                print("footage:", str(e)[:90])
    return None


class Air:
    """life in a still place: birds, petals, steam and light, by the kind of the place"""
    def __init__(self, code, seed):
        g = np.random.default_rng(seed)
        self.k = {"birds": code in "01 04 05 09 13 16 18 22 23", "leaf": code in "04 14 21 03", "steam": code in "03 10 06"}
        self.b = [(g.random() * 1500, 260 + 260 * g.random(), 60 + 40 * g.random(), g.random() * 6, 8 + 7 * g.random()) for _ in range(9)]
        self.l = []
        for i in range(22):
            q = Image.new("RGBA", (30, 22), (255, 190, 205, 0) if code == "14" else (250, 214, 120, 0))
            ImageDraw.Draw(q).ellipse([4, 5, 26, 17], fill=((255, 190, 205) if code == "14" else (238, 176, 72)) + (225,))
            self.l.append((q.rotate(g.random() * 180, Image.BICUBIC, expand=True), g.random() * W, g.random() * H, 90 + 90 * g.random(), g.random() * 6))
        ray = Image.new("L", (W // 4, H // 4), 0)
        d = ImageDraw.Draw(ray)
        for x, w_ in ((30, 26), (90, 46), (180, 30)):
            d.polygon([(x, 0), (x + w_, 0), (x + w_ - 130, H // 4), (x - 190, H // 4)], fill=46)
        self.ray = ray.filter(ImageFilter.GaussianBlur(9)).resize((W + 200, H), Image.BILINEAR)
        self.warm = Image.new("RGB", (W + 200, H), (255, 236, 190))

    def draw(self, im, t):
        x = int(-100 + 90 * math.sin(t * 0.35))
        im.paste(self.warm, (x, 0), self.ray)
        d = ImageDraw.Draw(im)
        if self.k["birds"]:
            for x, y, v, f, z in self.b:
                X, Y = (x + t * v) % (W + 200) - 100, y + 22 * math.sin(t * 0.7 + f)
                u = z * math.sin(t * 9 + f)
                d.line([(X - z * 1.5, Y - u), (X, Y), (X + z * 1.5, Y - u)], fill=(44, 50, 62), width=3, joint="curve")
        if self.k["leaf"]:
            for o, x, y, v, f in self.l:
                im.paste(o, (int((x + 60 * math.sin(t * 1.1 + f) + 30 * t) % (W + 60) - 40), int((y + t * v) % (H + 40) - 30)), o)


class Card:
    """instead of a phone: a framed moving picture of the next subject"""
    def __init__(self, mov, rim):
        self.m, self.rim, self.t = mov, rim, 0

    def img(self, u, r):
        return frame_of(self.m.at(u * 3.2).resize((470, 836), Image.BILINEAR).crop((0, 60, 470, 760)), 430, 640, self.rim, 12, 30).rotate(r, Image.BICUBIC, expand=True)


GLOW = [((255, 140, 40), (255, 70, 130)), ((40, 210, 200), (255, 190, 60)), ((150, 90, 255), (255, 120, 90)), ((60, 200, 110), (255, 220, 80)), ((60, 140, 255), (255, 110, 180)), ((255, 90, 70), (70, 200, 220))]


class Stage:
    """a real place with our pages in it: screens float, ride on an arc, hang in frames or run as a ribbon"""
    def __init__(self, base, shots, spec, seed, mov=None):
        self.mov, self.card, self.t0, self.view, self.u = mov, None, 0, None, 0
        self.glow = GLOW[seed % len(GLOW)]
        self.spot = Image.new("L", (90, 90), 0)
        ImageDraw.Draw(self.spot).ellipse([20, 20, 70, 70], fill=70)
        self.spot = self.spot.filter(ImageFilter.GaussianBlur(11))
        f, self.lay, mir, light, rim = spec
        self.seed = seed
        rnd = np.random.default_rng(seed + 5)
        self.air = None if mov else Air((re.findall(r"g_(\d\d)", f) or ["00"])[0], seed)
        im = mov.at(1).resize((W // 8, H // 8)) if mov else Image.open(f).convert("RGB")
        if mir:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        z = max(W * 1.16 / im.width, H * 1.10 / im.height)
        im = im.resize((int(im.width * z), int(im.height * z)), Image.LANCZOS).filter(ImageFilter.GaussianBlur(2.2))
        a = np.asarray(im).astype(np.float32)
        g = [(1.0, 1.0, 1.0), (1.09, 1.0, 0.88), (0.90, 1.0, 1.12), (1.07, 0.95, 1.04), (0.94, 1.05, 0.98)][light]
        a = 255 * np.clip(a / 255 * np.array(g, np.float32), 0, 1) ** [1.0, 0.94, 1.06, 0.97, 1.02][light]
        self.bg = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        self.mir = -1 if mir else 1
        self.party = None
        S = [shots[(i + seed) % len(shots)] for i in range(max(6, len(shots)))]
        self.sp = []
        L = self.lay
        if L == "float":
            for i, (x, y, w, h, r) in enumerate([(170, 560, 270, 440, -7), (905, 520, 280, 460, 6), (560, 470, 230, 330, 2), (120, 1130, 230, 360, 5), (965, 1120, 240, 380, -6)]):
                self.sp.append((frame_of(S[i], w, h, rim).rotate(r, Image.BICUBIC, expand=True), x, y, rnd.random() * 6, 0.8 + 0.5 * rnd.random()))
        elif L == "arc":
            self.sp = [frame_of(s, 280, 430, rim) for s in S[:7]]
        elif L == "big":
            self.b1, self.b2 = [self.long(S[i], 440) for i in (0, 1)]
            self.fr = frame_of(Image.new("RGB", (914, 1010), (18, 24, 26)), 914, 1010, rim, 12, 34)
            m = Image.new("L", (440, 990), 0)
            ImageDraw.Draw(m).rounded_rectangle([0, 0, 439, 989], 22, fill=255)
            self.bm = m
        elif L == "phones":
            self.sp = [Phone(S[i], w).img(u, r) for i, (w, u, r) in enumerate([(300, 0.0, -8), (330, 0.3, 7), (250, 0.1, 3), (270, 0.5, -4)])]
        elif L == "clean":
            pass
        elif L == "ribbon":
            self.sp = [frame_of(s, 236, 300, rim, 7, 20, y0) for y0 in (0, 160) for s in S[:7]]
        else:
            q = [(150, 520, 250, 330), (440, 430, 230, 300), (720, 520, 250, 330), (980, 440, 230, 310), (110, 960, 220, 290), (975, 950, 230, 300)]
            for i, (x, y, w, h) in enumerate(q):
                self.sp.append(([frame_of(S[i], w, h, rim).rotate(k * 0.5, Image.BICUBIC) for k in range(-4, 5)], x, y, rnd.random() * 6, 1))
        # sparks of light: a few soft dots, different colours
        self.dots = []
        c = [(255, 236, 170), (255, 255, 255), (255, 180, 200), (170, 240, 220), (255, 206, 120)][light]
        for i in range(14):
            d = int(rnd.integers(10, 34))
            o = Image.new("RGBA", (d * 3, d * 3), c + (0,))
            ImageDraw.Draw(o).ellipse([d, d, 2 * d, 2 * d], fill=c + (150,))
            self.dots.append((o.filter(ImageFilter.GaussianBlur(d / 5)), rnd.random() * W, rnd.random() * H, 14 + 40 * rnd.random(), rnd.random() * 6))

    def light(self, im, t):
        """coloured light that slowly wanders over the place"""
        g = Image.new("RGB", (W // 12, H // 12))
        for k, c in enumerate(self.glow):
            f = t * (0.35 + 0.13 * k) + self.seed + k * 2.4
            x, y = W // 24 + int(W / 22 * math.cos(f)), H // 24 + int(H / 30 * math.sin(f * 0.8)) - 20 + 50 * k
            g.paste(c, (x - 45, y - 45), self.spot)
        return ImageChops.screen(im, g.resize((W, H), Image.BILINEAR))

    def long(self, s, w):
        t = s.resize((w, max(1000, int(s.height * w / s.width))), Image.LANCZOS)
        return t

    def frame(self, t, cam=0.0, zoom=1.0, calm=0):
        B = self.bg
        V = self.view if self.mov else None
        if self.mov:
            B = (V and V["mov"] or self.mov).at(t - self.t0 + (V["off"] if V else 0))
        z = 1 / zoom
        cx = B.width / 2 + self.mir * (18 * math.sin(t * 0.33 + self.seed) + cam * 0.7)
        cy = B.height / 2 + 12 * math.sin(t * 0.27)
        if self.mov:  # 720 x 1280 -> full size, a little closer so that the camera can move
            z *= 720 / W / 1.06
            if V:  # the camera of this shot: it comes nearer, goes away, slides or rises
                u = ease(self.u)
                z /= V["z"][0] + (V["z"][1] - V["z"][0]) * u
                cx += V["x"] * (2 * u - 1) + V.get("cx", 0)
                cy += V["y"] * (2 * u - 1) + V["up"]
        w, h = W * z, H * z
        cx = min(max(cx, w / 2), B.width - w / 2)
        cy = min(max(cy, h / 2), B.height - h / 2)
        im = B.transform((W, H), Image.AFFINE, (z, 0, cx - w / 2, 0, z, cy - h / 2), Image.BILINEAR)
        k = -cam * self.mir
        if self.air:
            self.air.draw(im, t)
        put = lambda o, x, y: im.paste(o, (int(x - o.width / 2), int(y - o.height / 2)), o)
        L = self.lay
        if L == "float":
            for o, x, y, f, v in self.sp:
                put(o, x + k * v + 10 * math.sin(t * 0.7 * v + f), y + 22 * math.sin(t * 0.9 * v + f * 2))
        elif L == "arc":
            n, st = len(self.sp), 305
            for i, o in enumerate(self.sp):
                x = (i * st + self.mir * t * 62 + self.seed * 40) % (n * st) - st
                u = (x - W / 2) / (W / 2)
                put(o, x + k, 520 + 150 * u * u + 8 * math.sin(t + i))
        elif L == "big":
            y = 850 + 6 * math.sin(t * 0.6)
            put(self.fr, W / 2 + k * 0.5, y)
            for j, b in enumerate((self.b1, self.b2)):
                room = b.height - 990
                o = int(room * (0.5 - 0.5 * math.cos(t * 0.22 + j * 1.7 + self.seed)))
                im.paste(b.crop((0, o, 440, o + 990)), (int(W / 2 + k * 0.5 - 447 + j * 454), int(y - 495)), self.bm)
        elif L == "phones":
            for i, (o, x, y, v) in enumerate(list(zip(self.sp, (165, 920, 560, 985), (640, 610, 470, 1240), (1.2, 1.4, 0.6, 1.0)))[2 if self.mov else 0:]):
                if self.mov:  # over footage the presenter holds the page in the hand: nothing hangs between or behind the heads
                    continue
                put(o, x + k * v, y + 20 * math.sin(t * 0.8 + i * 1.9))
        elif L == "ribbon":
            n, st = len(self.sp) // 2, 262
            for row, (y0, v) in enumerate(((470, 58), (830, -44), (1190, 50))):
                for i in range(0 if calm and row == 1 else n):
                    x = (i * st + self.mir * t * v + row * 90) % (n * st) - st
                    if x < W + st / 2:
                        put(self.sp[(i + (row % 2) * n) % (2 * n)], x + k, y0 + 26 * math.sin(x / 190 + t * 0.5))
        elif L == "clean":
            pass
        else:
            d = ImageDraw.Draw(im)
            for O, x, y, f, _ in self.sp:
                a = math.sin(t * 1.1 + f)
                o = O[int(round(4 + 3.4 * a))]
                X = x + k - 6 * a
                d.line([(x + k, 0), (X, y - o.height / 2 + 28)], fill=(245, 240, 225), width=3)
                put(o, X, y)
        if self.mov and self.glow:
            im = self.light(im, t)
        if self.party and getattr(self, "sky", 1):
            self.party.back(im, t)
        for o, x, y, v, f in self.dots:
            put(o, x + 20 * math.sin(t * 0.8 + f), (y - t * v) % (H + 60) - 30)
        return im


def spot(G, code, i, d):
    """the ready place for a subject, or the place that comes by the number of the video"""
    for x in PLACE.get(code or "", "").split()[i % 2:] + PLACE.get(code or "", "").split():
        f = [g for g in G if f"g_{x}." in g]
        if f:
            return f[0]
    return d


def ground(S):
    """an advert shows our work at least twice: at least two scenes stand on free ground, where the presenter can hold it"""
    free = lambda s: s.get("f") and s["f"] not in NEAR
    if len(S) < 4:
        return
    for i in [2, 3, 1, 4, 5]:
        if sum(1 for s in S if free(s)) >= 2:
            return
        if i < len(S) - 1 and S[i].get("f") and not free(S[i]):
            used = {s.get("f") for s in S}
            S[i]["f"] = next((x for x in (WIDE.get(S[i]["f"]), "shahar", "tong", "reg") if x and x not in used), S[i]["f"])
            S[i].pop("v", None)


def scene_of(base, shots, job, seed, n=None, S=None):
    """one place for every scene: footage of what is being said, or a ready place; the tilted wall only when it is asked for"""
    G = sorted(glob.glob(os.path.join(base, "g_*.webp")))
    n = int(job.get("n", seed)) if n is None else n
    S = S or [{}, {}]
    fest = job.get("fest")
    if not fest and not job.get("firm"):
        ground(S)
    M = [None if job.get("bg") == "wall" and i % 2 == 0 else footage_of(base, s, s.get("t1", 4) - s.get("t0", 0), fest, seed + i) for i, s in enumerate(S)]
    for s, m in zip(S, M):
        s["mov"] = 1 if m else 0
    if not G and not any(M) or job.get("bg") == "wall" and not S[0].get("f"):
        w = Wall(shots, seed)
        return [w for _ in S]
    R = []
    P = [x for j in range((len(S) + 1) // 2) for x in plan(n + j * 7, G or ["-"])]
    party = Party(seed, int(fest)) if fest and int(fest) < 4 else None
    for i, (s, m, p) in enumerate(zip(S, M, P)):
        if job.get("bg") == "wall" and i % 2 == 0:
            R.append(Wall(shots, seed))
            continue
        if not m and not G:
            m = next(x for x in M if x)
        # clean footage first, then our pages in front of it: both the subject and the work are seen
        lay = "clean" if fest or job.get("firm") or i % 2 == 0 else ("phones" if m else p[1])
        x = Stage(base, shots, (spot(G, s.get("f"), n + i, p[0]), lay) + p[2:], seed + i * 3, m)
        x.t0 = s.get("t0", 0) - s.get("pre", 0)
        x.party, x.sky = party, s.get("f") not in ("oila", "kutub", "sinf", "komp", "ofis", "lab")  # no fireworks in a room
        R.append(x)
    if job.get("firm"):  # beside the presenter there is only the product of the firm
        g = job.get("goods") or []
        for i, x in enumerate(R):
            x.card, x.nophone = g[i % len(g)] if g else None, 1
    elif fest:  # the hand shows a picture of the next subject, not a phone
        for i, x in enumerate(R):
            y = next((R[(i + j) % len(R)].mov for j in range(1, len(R)) if R[(i + j) % len(R)].mov), None)
            x.card = Card(y, (255, 250, 238)) if y else None
            x.nophone = 1
    return R


class Party:
    """a feast: 1 lights, snow and fireworks (New Year), 2 lights, fireworks and coloured paper, 3 falling petals; back() goes behind the people, front() over them"""
    def __init__(self, seed, kind=1):
        g = np.random.default_rng(seed + 11)
        self.kind = kind
        self.fl = []
        C = [(255, 92, 92), (255, 206, 58), (90, 220, 150), (96, 170, 255), (255, 140, 220)] if kind == 2 else [(255, 178, 200), (255, 214, 226), (255, 240, 244)]
        for i in range(46 if kind == 2 else 34 if kind == 3 else 0):
            c, d = C[i % len(C)], int(g.integers(13, 27))
            o = Image.new("RGBA", (d * 3, d * 3), c + (0,))
            q = ImageDraw.Draw(o)
            q.rounded_rectangle([d, d * 1.25, 2 * d, 1.75 * d], 3, fill=c + (235,)) if kind == 2 else q.ellipse([d, d * 1.2, 2 * d, 1.8 * d], fill=c + (225,))
            R = [o.rotate(a, Image.BICUBIC).resize((d * 3, max(4, int(d * 3 * f)))) for a, f in ((20, 1), (55, 0.8), (90, 0.45), (120, 0.7), (150, 1), (185, 0.6))]
            self.fl.append((R, g.random() * W, g.random() * H, 70 + d * 5 + 40 * g.random(), g.random() * 6, d))
        for d, n in ((7, 46), (12, 30), (20, 12)) if kind == 1 else ():
            o = Image.new("RGBA", (d * 3, d * 3), (255, 255, 255, 0))
            ImageDraw.Draw(o).ellipse([d, d, 2 * d, 2 * d], fill=(255, 255, 255, 235))
            o = o.filter(ImageFilter.GaussianBlur(d / 6))
            self.fl += [(o, g.random() * W, g.random() * H, 60 + d * 7 + 40 * g.random(), g.random() * 6, d) for _ in range(n)]
        self.bulb = {}
        for i, c in enumerate([(255, 92, 92), (255, 206, 58), (90, 220, 150), (96, 170, 255), (255, 140, 220)]):
            for k, a in ((0, 90), (1, 255)):
                o = Image.new("RGBA", (76, 76), c + (0,))
                d = ImageDraw.Draw(o)
                d.ellipse([16, 16, 60, 60], fill=c + (a // 2,))
                o = o.filter(ImageFilter.GaussianBlur(8))
                d = ImageDraw.Draw(o)
                d.ellipse([27, 24, 49, 52], fill=tuple(min(255, int(v * (0.6 + 0.4 * k)) + 40 * k) for v in c) + (255,))
                self.bulb[(i, k)] = o
        self.b = [(g.random() * 1.2 + i * 1.15, 130 + 820 * g.random(), 330 + 330 * g.random(), [(255, 214, 92), (255, 120, 150), (120, 220, 255), (170, 255, 170)][i % 4], g.random(46) * 6.283, 0.45 + 0.55 * g.random(46)) for i in range(30)]

    def back(self, im, t):
        d = ImageDraw.Draw(im)
        for t0, x, y, c, an, sp in self.b if self.kind != 3 else ():
            u = (t - t0) / 1.7
            if not 0 < u < 1:
                continue
            q = 1 - (1 - u) ** 3
            for a, v in zip(an, sp):
                X, Y = x + math.cos(a) * v * 250 * q, y + math.sin(a) * v * 250 * q + 90 * u * u
                r = 6.5 * (1 - u) + 1
                k = 1 - 0.55 * u
                d.line([(X, Y), (X - math.cos(a) * 26 * (1 - u) * v, Y - math.sin(a) * 26 * (1 - u) * v)], fill=tuple(int(z * k) for z in c), width=3)
                d.ellipse([X - r, Y - r, X + r, Y + r], fill=tuple(min(255, int(z * k + 60 * (1 - u))) for z in c))

    def front(self, im, t, face=0):
        for o, x, y, v, f, d in () if face else self.fl:  # nothing flies across a face
            if isinstance(o, list):  # paper and petals turn as they fall
                o = o[int(t * 7 + f * 3) % len(o)]
            im.paste(o, (int((x + 34 * math.sin(t * 0.9 + f)) % (W + 60) - 40), int((y + t * v) % (H + 60) - 50)), o)
        if self.kind == 3:
            return
        d = ImageDraw.Draw(im)
        P = [(x, 6 + 40 * math.sin(math.pi * ((x % 360) / 360)) + 3 * math.sin(t + x / 90)) for x in range(0, W + 31, 30)]
        d.line(P, fill=(30, 60, 44), width=5)
        for i, (x, y) in enumerate(P[::2]):
            o = self.bulb[(i % 5, int(t * 2.2 + i) % 2)]
            im.paste(o, (int(x - 38), int(y - 22)), o)


class Phone:
    """a phone with a live page: it scrolls while the presenter shows it"""
    def __init__(self, shot, w=486):
        self.w, self.h = w, int(w * 2.04)
        b = 15
        self.b = b
        self.sw, self.sh = w - 2 * b, self.h - 2 * b
        self.s = shot.resize((self.sw, max(self.sh, int(shot.height * self.sw / shot.width))), Image.LANCZOS)
        # the page scrolls only as far as it has something to read: never down to an empty screen
        a = np.asarray(self.s.convert("L").resize((60, self.s.height)), np.float32)
        ink = np.concatenate([[0], np.cumsum(a.std(1) > 5)])
        n = [y for y in range(0, self.s.height - self.sh + 1, 8) if ink[y + self.sh] - ink[y] >= 0.55 * max(1, ink[self.sh] - ink[0]) and ink[min(self.s.height, y + self.sh)] - ink[y + self.sh * 2 // 3] > 0.12 * self.sh]
        self.room = max(n, default=0)
        S = 2
        m = Image.new("L", (self.sw * S, self.sh * S), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, self.sw * S - 1, self.sh * S - 1], 46 * S, fill=255)
        self.m = m.resize((self.sw, self.sh), Image.LANCZOS)
        p = 60
        self.p = p
        f = Image.new("RGBA", ((w + 2 * p) * S, (self.h + 2 * p) * S), (0, 0, 0, 0))
        q = Image.new("RGBA", f.size, (0, 0, 0, 0))
        ImageDraw.Draw(q).rounded_rectangle([p * S, (p + 18) * S, (p + w) * S, (p + self.h + 18) * S], 60 * S, fill=(0, 0, 0, 150))
        f = Image.alpha_composite(f, q.filter(ImageFilter.GaussianBlur(20 * S)))
        d = ImageDraw.Draw(f)
        d.rounded_rectangle([p * S, p * S, (p + w) * S, (p + self.h) * S], 60 * S, fill=(16, 20, 22, 255), outline=(150, 165, 160, 255), width=3 * S)
        self.f = f.resize((w + 2 * p, self.h + 2 * p), Image.LANCZOS)

    def img(self, u, rot):
        im = self.f.copy()
        y = int(self.room * u)
        im.paste(self.s.crop((0, y, self.sw, y + self.sh)), (self.p + self.b, self.p + self.b), self.m)
        if abs(rot) > 0.05:
            im = im.rotate(rot, Image.BICUBIC)
        return im


def shadow(im, cx, y, w, a=120):
    s = Image.new("RGBA", (int(w * 1.5), 90), (0, 0, 0, 0))
    ImageDraw.Draw(s).ellipse([w * 0.2, 26, w * 1.3, 64], fill=(0, 0, 0, a))
    s = s.filter(ImageFilter.GaussianBlur(11))
    im.paste(s, (int(cx - s.width / 2), int(y - 50)), s)


class Cast:
    def __init__(self, base):
        self.b = base
        self.M = json.load(open(os.path.join(base, "meta.json")))
        self.C, self.F, self.B, self.act = {}, {}, {}, None
        self.goods, self.col, self.logo = [], "", None

    def wake(self, c, h):
        """a living face, when the machine has what it takes"""
        if getattr(c, "still", 0):  # a firm's presenter without a living face would stand like a photo: no video is better
            if not self.act:
                raise RuntimeError("the living face is not ready")
            c.live = self.act[0].Face(c, h)
            c.live.plan(*self.act[1](h), FPS)
            c.eye = float(np.median(c.live.src.pts[[33, 263], 1]))
        elif self.act and c.S:
            try:
                c.live = self.act[0].Face(c, h)
                c.live.plan(*self.act[1](h), FPS)
            except Exception as e:
                print("live:", c.name, repr(e)[:160])
                c.live = None
        return c

    def has(self, h, a):
        if h in FIRM:
            return a == "c" and os.path.exists(os.path.join(self.b, "f_" + h + ".webp")) or a == "p" and bool(self.goods)
        return h + a in self.M.get("clips", {})

    def clip(self, h, a):
        k = h + a
        if k not in self.C:
            if len(self.C) > 2:  # memory of the free machine
                self.C.pop(next(iter(self.C)))
            self.C[k] = self.wake(Clip(self.b, k, self.M["clips"][k]), h)
        return self.C[k]

    def bodies(self, h):
        """whole moving bodies with real gestures, made beforehand"""
        d = os.path.join(os.environ.get("LPDIR", self.b), "gc")
        return sorted(x[:-4] for x in (os.listdir(d) if self.act and os.path.isdir(d) else []) if re.match(h + r"\d\.npz$", x))

    def body(self, k):
        if k not in self.B:
            b = self.act[0].Body(os.path.join(os.environ.get("LPDIR", self.b), "gc", k + ".npz"), k[0], self.face(k[0]).live)
            b.plan(*self.act[1](k[0]), FPS)
            self.B[k] = b
        return self.B[k]

    def face(self, h):
        if h not in self.F:
            self.F[h] = self.wake(Still(self.b, h, self.col, self.logo) if h in FIRM else Clip(self.b, h + "c", self.M["clips"][h + "c"]), h)
        return self.F[h]


# c close talk, p shows the work, s sits, b both stand together, d both talk close; w = a silent step into the picture
PLANS = [
    [["c"], ["p"], ["c", "s"], ["p"], ["c"]],
    [["p"], ["c"], ["s"], ["c", "p"], ["c"]],
    [["c", "p"], ["s"], ["c"], ["p", "c"], ["p"]],
    [["s"], ["c"], ["p"], ["c"], ["p", "c"]],
]
DUO = [
    [["d"], ["p"], ["d"], ["c"], ["b", "d"]],
    [["b"], ["c"], ["s"], ["d"], ["d"]],
    [["c"], ["d"], ["p"], ["b"], ["d"]],
]


def mate(h):
    """who stands beside: Otabek with Kumush, little Alisher with Zumrad; the boy is always on the left"""
    return "az" if h in "az" else "ok"


SIZE = {"o": 1.0, "k": 0.95, "a": 0.70, "z": 0.67}  # standing height


def recast(S, cast):
    """no clips of the children yet: the grown-ups speak instead"""
    for s in S:
        s["h"] = s.get("h") or "o"
        if s["h"] in FIRM:
            if not cast.has(s["h"], "c"):
                raise RuntimeError("no picture of the presenter " + s["h"])
            continue
        if not (cast.has(s["h"], "c") and cast.has(s["h"], "p")):
            s["h"] = {"a": "o", "z": "k", "k": "o", "o": "k"}[s["h"]]


def shots_of(S, cast, seed):
    R = []
    many = len({s["h"] for s in S}) > 1
    pl = (DUO if many else PLANS)[seed % len(DUO if many else PLANS)]
    for i, s in enumerate(S):
        L = s["t1"] - s["t0"]
        last = i == len(S) - 1
        A = pl[4] if last else pl[i % 4]
        duo = many and s["h"] not in FIRM and all(cast.has(h, "c") and cast.has(h, "p") for h in mate(s["h"]))
        if not duo:
            A = [a for a in A if a not in "bd"] or ["p", "c"]
        A = [a for a in A if a in "cbd" or cast.has(s["h"], a)] or ["c"]
        if len(A) == 1 and L > 4.6 and A[0] not in "cd":
            A = A + ["d" if duo and i % 2 else "c"]
        if s["h"] in FIRM:
            A = ["c"] if i == len(S) - 1 else A if L >= 2.5 else A[:1]  # the number is on the last picture: nothing else beside it
        elif s.get("f") in NEAR and (s.get("v") or s.get("mov")):
            A = ["d" if duo and i % 2 else "c"]
        elif s.get("mov") and not many and not s.get("fest") and not set(A) & set("ps") and sum(1 for x in R if x["a"] in "ps") < 2:
            A = [("p", "s")[sum(1 for x in R if x["a"] in "ps") % 2]] + (["c"] if L > 4.6 else [])  # the work in the hand
            A = [a for a in A if a == "c" or cast.has(s["h"], a)] or ["c"]
        if L < 2.5:
            A = A[:1]
        t = s["t0"]
        if s.get("pre"):
            R.append({"a": "v", "t0": t - s["pre"], "t1": t, "s": i, "h": s["h"], "side": seed % 2})
        for j, a in enumerate(A):
            d = L * (1.0 if len(A) == 1 else 0.46 if j == 0 else 0.54)
            R.append({"a": a, "t0": t, "t1": t + d, "s": i, "h": s["h"], "side": 0 if a in "bd" else (i + j + seed) % 2})
            t += d
        R[-1]["t1"] = s["t1"]
    return R


def cutaways(S, Q, R, base, seed, fest):
    """living pictures: every shot has its own camera, and in the long scenes the subject itself fills the screen for a moment"""
    used, cache, out = {s.get("f") for s in S}, {}, []

    def more(f, look):
        for x in sorted(REL.get(f or "", "").split(), key=lambda x: x in used):
            p = os.path.join(base, f"v_{x}.mp4")
            if (fest and x in SUMMER) or not os.path.exists(p) or x in cache:
                continue
            try:
                cache[x] = Footage(p, 5, 0, look)
                return cache[x]
            except Exception as e:
                print("cutaway:", str(e)[:80])
        return None

    for k, q in enumerate(Q):
        i, s, r = q["s"], S[q["s"]], R[q["s"]]
        L = q["t1"] - q["t0"]
        m = getattr(r, "mov", None)
        if m and L > 2.6 and q["a"] != "w" and 0 < i < len(S) - 1 and len(out) and out[-1]["a"] != "v" and not any(x["a"] == "v" and x["s"] == i for x in out):
            d = min(1.5, L * 0.36)
            C = [s["t0"] + g[0][0] - 0.06 for g in s["cap"]] + [s["t0"] + x[0] - 0.06 for x in s["sen"]]
            C = [c for c in C if q["t0"] + 1.0 < c < q["t1"] - d - 0.75]
            if C:
                c = min(C, key=lambda c: abs(c - q["t0"] - L * 0.40))
                e = min([x for x in [s["t0"] + g[0][0] - 0.06 for g in s["cap"]] if 1.0 < x - c < 2.0 and x < q["t1"] - 0.7] or [c + d])
                y = getattr(r, "card", None) if s["h"] in FIRM else None if s.get("f") in NEAR else more(s.get("f"), seed + i)  # what the heads were covering is shown whole
                out += [dict(q, t1=c), dict(q, a="v", t0=c, t1=e, clip=y), dict(q, t0=e, two=1)]
                continue
        out.append(q)
    for k, q in enumerate(out):
        g = (seed * 3 + k * 5) % 6
        a, sg = q["a"], 1 if (seed + k) % 2 else -1
        z = [(1.0, 1.12), (1.12, 1.0), (1.09, 1.09), (1.03, 1.14), (1.10, 1.10), (1.14, 1.02)][g]
        x, y = [(8, 0), (-8, 0), (30, 0), (0, 14), (-30, 8), (10, -14)][g]
        up = -90 if S[q["s"]].get("f") in NEAR else 0  # the faces in the footage stay under the title
        if a == "v":
            z, x, y = [((1.0, 1.22), 0, 0), ((1.20, 1.02), 10, 0), ((1.12, 1.12), 42, 0), ((1.10, 1.16), 0, 40), ((1.12, 1.12), -42, 0), ((1.04, 1.26), 12, 20)][g]
        elif a in "cd":
            z = (z[0] + 0.10 * q.get("two", 0), z[1] + 0.10 * q.get("two", 0))
        else:  # he stands on the ground: it must not slide under the feet
            z, x, y = (1.0, 1.04) if g % 2 else (1.04, 1.0), 0, 0
        cx = 0
        if a == "d" and S[q["s"]].get("f") == "sinf":  # the teacher stands between the two heads, not behind one of them
            z, x, y, cx, up = (1.38, 1.45), 0, 0, 115, -230
        q["view"] = None if a == "w" else {"mov": q.get("clip"), "off": 0.0 if q.get("clip") else 1.1 * q.get("two", 0), "z": z, "x": x * sg, "y": y, "up": up, "cx": cx}
    return out


def turn(old, new, u, kind):
    """from one scene to the next: a quick slide, a push through, a flash of light or a soft slanting wipe"""
    e = ease(u)
    if kind == 0 or kind == 3:
        g = 1 if kind == 0 else -1
        im = Image.new("RGB", (W, H))
        x = int(W * e)
        im.paste(old, (-g * x, 0))
        im.paste(new, (g * (W - x), 0))
        b = int(60 * math.sin(math.pi * u))
        return im if b < 4 else im.resize((max(8, W // b), H // 2), Image.BOX).resize((W, H), Image.BILINEAR)
    if kind == 1:
        z = 1 + 0.55 * e
        a = old.transform((W, H), Image.AFFINE, (1 / z, 0, W / 2 - W / 2 / z, 0, 1 / z, H / 2 - H / 2 / z), Image.BILINEAR)
        z = 1.0 + 0.22 * (1 - e)
        b = new.transform((W, H), Image.AFFINE, (1 / z, 0, W / 2 - W / 2 / z, 0, 1 / z, H / 2 - H / 2 / z), Image.BILINEAR)
        return Image.blend(a, b, e)
    if kind == 2:
        y, x = np.mgrid[0:H // 8, 0:W // 8]
        f = (x / (W / 8) * 0.45 + y / (H / 8) * 0.55)
        m = Image.fromarray((255 * np.clip((e * 1.36 - f) / 0.36 + 0.0, 0, 1)).astype(np.uint8))
        im = old.copy()
        im.paste(new, (0, 0), m.resize((W, H), Image.BILINEAR))
        return im
    return Image.blend(Image.blend(old, new, e), Image.new("RGB", (W, H), (255, 244, 214)), 0.55 * math.sin(math.pi * u))


def actor(cast, k, off, calm=0):
    """(picture, width, height, eyes) of the moving body k at this moment"""
    b = cast.body(k)
    v = 0.34 if calm else 1.0  # who listens keeps the hands quiet
    rgb, al = b.talk(NOW[0], lambda f: b.at((f / FPS + off) * v))
    return Image.fromarray(np.dstack([rgb * al[..., None], al * 255]).clip(0, 255).astype(np.uint8), "RGBa"), b.w, b.h, b.eye


def pair(im, cast, sh, t, w):
    """the boy on the left, the girl on the right; only the one who speaks moves the lips"""
    z = 0.80
    P = mate(sh["h"])
    for h in sorted(P, key=lambda x: x == sh["h"]):  # the speaker stands in front
        on = h == sh["h"]
        G = cast.bodies(h)
        if G and cast.bodies(mate(h).replace(h, "")):
            f, fw, fh, _ = actor(cast, G[sh.get("g", 0) % len(G)], sh["s"] * 1.7, not on)
            k = W / fw * (0.92 if on else 0.87)
            f = f.resize((int(fw * k), int(fh * k)), Image.BICUBIC)
            x = (W * 0.255 if h == P[0] else W * 0.755) + 5 * math.sin(t * 0.9 + ord(h))
            over(im, f, x - f.width / 2, H + 20 - f.height)
            continue
        fc = cast.face(h)
        f = fc.talk(fc.at(t + (0 if h == P[0] else 2.3), 9), w if on else None)
        k = z * W / fc.w * (1.03 if on else 0.97) * (1.0 if h == P[0] else 0.96)
        f = f.resize((int(f.width * k), int(f.height * k)), Image.BICUBIC)
        x = (W * 0.27 if h == P[0] else W * 0.74) + 7 * math.sin(t * 0.9 + ord(h))
        over(im, f, x - f.width / 2, H + 26 - f.height + (8 * sh.get("e", 0) if on else 4 * (MOOD["off"][2] if MOOD["off"] is not None else 0)))


GY = 1795  # the ground line: below the passers-by of the footage


def together(im, cast, sh, q, L, t, w, hh=1190):
    A = ["p", "s"] if sh["s"] % 2 else ["p", "p"]
    P = mate(sh["h"])
    for h, x in ((P[0], 292), (P[1], 792)):
        a = next((y for y in ([A[0], "w"] if h == sh["h"] else [A[0], "w"]) if cast.has(h, y)), None)
        c = cast.clip(h, a)
        y = c.at(q + (0 if h == P[0] else 0.35), L) if a != "p" else min(c.n - 1, c.at(q + (0 if h == P[0] else 0.5), L))
        g = c.img(y, hh * SIZE[h] * (1.14 if h in "az" else 1), w if h == sh["h"] else None)
        if h == P[1]:  # they turn to each other and to the works between them
            g = g.transpose(Image.FLIP_LEFT_RIGHT)
        shadow(im, x, GY - 12, g.width * 0.75)
        over(im, g, x - g.width / 2, GY - g.height)  # the feet stay where they stand


def far(im):
    """the place behind the firm's presenter is out of focus: no foreign face beside the head"""
    b = im.resize((W // 8, H // 8), Image.BOX).filter(ImageFilter.GaussianBlur(2.6)).resize((W, H), Image.BICUBIC)
    im.paste(Image.blend(b, Image.new("RGB", (W, H), (18, 22, 30)), 0.10))


def person(im, cast, sh, q, L, t, w, wall, ph, orbit):
    """draws the wall, the presenter and the work he or she shows"""
    a, side = sh["a"], sh["side"]
    wall.view, wall.u = sh.get("view"), q / L
    if a == "v":
        im.paste(wall.frame(t, 0, 1.0))
        return
    ph = getattr(wall, "card", None) or (None if getattr(wall, "nophone", 0) else ph)
    if a == "d":
        im.paste(wall.frame(t, 26 * math.sin(t * 0.5), 1.0 + 0.05 * q / L, 2))
        return pair(im, cast, sh, t, w)
    if a == "b" and all(cast.bodies(h) for h in mate(sh["h"])):
        im.paste(wall.frame(t, 40 * math.sin(t * 0.6), 1.0 + 0.05 * ease(q / L)))
        return pair(im, cast, sh, t, w)
    if a == "b":
        im.paste(wall.frame(t, 40 * math.sin(t * 0.6), 1.0 + 0.05 * ease(q / L)))
        return together(im, cast, sh, q, L, t, w)
    sx = lambda x: W - x if side else x
    if a == "c" and sh.get("walk"):  # comes towards us with real steps: the camera goes back before him
        u = q / max(L, 3.0)
        im.paste(wall.frame(t, 30 * math.sin(t * 0.7), 1.34 - 0.26 * u, 1))
        f, fw, fh, ey = actor(cast, sh["walk"], -sh["t0"])
        k = W / fw * (0.98 + 0.05 * u)
        f = f.resize((int(fw * k), int(fh * k)), Image.BICUBIC)
        over(im, f, (W - f.width) / 2, H + 20 - f.height)
        return
    if a == "c":
        im.paste(wall.frame(t, 26 * math.sin(t * 0.5), 1.0 + 0.05 * q / L))
        if sh["h"] in FIRM:
            far(im)
        e, G = sh.get("e", 0), cast.bodies(sh["h"])
        if G and sh.get("g", 0) % 3 != 2:
            f, fw, fh, ey = actor(cast, G[sh["g"] % len(G)], sh["s"] * 1.7)
        else:
            fc = cast.face(sh["h"])
            f, fw, fh, ey = fc.talk(fc.at(t + sh["s"] * 0.7, 9), w), fc.w, fc.h, fc.eye
        z0, z1 = [(1.0, 1.07), (1.16, 1.09), (1.04, 1.12)][(sh["s"] + side) % 3]
        z = (z0 + (z1 - z0) * ease(q / L)) * W / fw
        if sh["h"] in FIRM:
            z = max(z, (1 + 0.04 * ease(q / L)) * (H * 1.02 - 1285) / ((1 - CHIN[sh["h"]]) * fh))
        # the whole person sways and leans, as people do when they talk
        m_ = MOOD["on"] if MOOD["on"] is not None else (0, 0, 0, 0)
        r = math.radians(1.1 * math.sin(t * 1.05 + sh["s"]) + 0.7 * m_[3])
        px, py = W / 2, H * (1.05 if fh > 1.4 * fw else 1.02)  # a moving body stands a little higher: the hands are seen
        py += max(0, 640 - (py + (ey - fh + 6) * z)) if ey else 0  # the title never covers the eyes
        cx, cy = fw / 2, fh - 6
        cs, sn = math.cos(r) / z, math.sin(r) / z
        ox = cx + 14 * math.sin(t * 0.8 + side * 2)
        oy = cy - 9 * e
        f = warp(f, (cs, sn, ox - cs * px - sn * py, -sn, cs, oy + sn * px - cs * py))
        over(im, f, 0, 0)
        return
    if sh["h"] in FIRM:  # the presenter beside the product
        im.paste(wall.frame(t, 34 * math.sin(t * 0.6), 1.03, 1))
        far(im)
        up = back(q / 0.5)
        fc = cast.face(sh["h"])
        f = fc.talk(fc.at(t + sh["s"] * 0.7, 9), w)
        k = max(W / fc.w * 0.78, (H + 22 - 1395) / ((1 - CHIN[sh["h"]]) * fc.h))
        f = f.resize((int(f.width * k), int(f.height * k)), Image.BICUBIC)
        over(im, f, sx(320) - f.width / 2 + 5 * math.sin(t * 0.9), H + 22 - f.height + 6 * sh.get("e", 0))
        if ph:
            p = ph.img(0, (3 if side else -3) + 1.1 * math.sin(t * 1.1))
            im.paste(p, (int(sx(790) - p.width / 2 + (1 - up) * (-560 if side else 560)), int(700 - p.height / 2 + 9 * math.sin(t * 1.4))), p)
        return
    G = cast.bodies(sh["h"]) if a in "ps" else []
    if G:  # shows the work and explains it with the hands
        im.paste(wall.frame(t, 34 * math.sin(t * 0.6), 1.03, 1))
        up = back(q / 0.5)
        if ph and getattr(wall, "lay", "") != "big":
            p = ph.img(0.04 + 0.80 * ease((q - 0.3) / max(0.8, L - 0.5)), (4 if side else -4) + 1.2 * math.sin(t * 1.1))
            im.paste(p, (int(sx(775) - p.width / 2 + (1 - up) * (-500 if side else 500)), int(400 + 12 * math.sin(t * 1.4))), p)
        f, fw, fh, _ = actor(cast, G[sh.get("g", 0) % len(G)], sh["s"] * 1.7)
        k = W / fw * 0.80
        f = f.resize((int(fw * k), int(fh * k)), Image.BICUBIC)
        over(im, f, sx(370) - f.width / 2, H + 26 - f.height)
        return
    c = cast.clip(sh["h"], a)
    i = c.at(q, L)
    asp = (c.box[2] - c.box[0]) / (c.box[3] - c.box[1])
    kk = 0.80 if sh["h"] in "az" else 1.0  # a child is smaller, the camera comes a little nearer
    if a == "w":  # real steps: the camera stands still and the foot on the ground stays where it was put
        im.paste(wall.frame(t, 0, 1.0 + 0.03 * q / L))
        i = min(c.n - 1, int(q * c.fps))
        x0, y0 = (W - c.w) / 2 + (40 if side else -40), GY + 6 - (c.h - 50)
        if c.ft:
            ax_, ay, g1, bx_, by, g2, k = c.ft[min(i, len(c.ft) - 1)]
            m = (ax_ + bx_) / 2
            shadow(im, x0 + m, y0 + (ay + by) / 2 - 8, 300 * k, 70)
            for fx, fy, g in ((ax_, ay, g1), (bx_, by, g2)):
                if g > 0.05:
                    shadow(im, x0 + fx, y0 + fy - 4, 120 * k, int(150 * g))
        over(im, c.img(i, c.h), x0, y0)
    elif a == "t":
        u = q / L
        im.paste(wall.frame(t * 1.6, 90 * math.sin(t), 1.0 + 0.10 * ease(u)))
        hh, x, y = 1220 * kk, W / 2, GY - 10
        O = []
        for k, o in enumerate([] if getattr(wall, "nophone", 0) else orbit):
            f = 2 * math.pi * (k / len(orbit)) + t * 1.9
            d = math.sin(f)
            O.append((d, x + 440 * math.cos(f), 1190 + 105 * d, 0.80 + 0.24 * d, o))
        O.sort(key=lambda z: z[0])
        def put(z):
            o = z[4].resize((int(z[4].width * z[3]), int(z[4].height * z[3])), Image.BILINEAR)
            im.paste(o, (int(z[1] - o.width / 2), int(z[2] - o.height / 2)), o)
        [put(z) for z in O if z[0] < 0]
        shadow(im, x, y - 12, hh * asp * 0.7)
        over(im, c.img(i, hh), x - hh * asp / 2, y - hh)
        [put(z) for z in O if z[0] >= 0]
    else:
        im.paste(wall.frame(t, 34 * math.sin(t * 0.6), 1.03, 1))
        up = back(q / 0.5)
        p = ph and ph.img(0.04 + 0.80 * ease((q - 0.3) / max(0.8, L - 0.5)), (4 if side else -4) + 1.2 * math.sin(t * 1.1))
        if ph and getattr(wall, "lay", "") != "big":
            im.paste(p, (int(sx(775) - p.width / 2 + (1 - up) * (-500 if side else 500)), int((420 if a == "p" else 330) + 12 * math.sin(t * 1.4))), p)
        hh = (1230 if a == "p" else 1010) * kk
        x, y = sx(330 if a == "p" else 360), GY
        g = c.img(i, hh, w)
        if side and a == "p":  # the open hand always points at the phone
            g = g.transpose(Image.FLIP_LEFT_RIGHT)
        shadow(im, x, y - 12, hh * asp * 0.75)
        over(im, g, x - g.width / 2, y - hh)


def tone(job):
    """the colour of the brand: ours is green, a firm has its own, always dark enough for white letters"""
    if not job.get("firm"):
        return (11, 107, 76)
    c = [int((job.get("col") or "#1e40a0")[i : i + 2], 16) for i in (1, 3, 5)]
    y = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    return tuple(int(v * min(1, 120 / max(1, y))) for v in c)


def kit(job, lab):
    """brand and AI label, drawn on every picture"""
    m = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    lf, bf = font(27, False), font(44)
    lw = int(m.textlength(lab, font=lf)) + 44
    a, lo = rrect((lw, 50), 25, (0, 0, 0, 150), 2)
    ImageDraw.Draw(a).text((lo + lw / 2, lo + 25), lab, font=lf, anchor="mm", fill=(255, 255, 255, 240))
    bw = int(m.textlength(job["brand"], font=bf)) + 60
    b, bo = rrect((bw, 74), 37, tone(job) + (240,), 6)
    ImageDraw.Draw(b).text((bo + bw / 2, bo + 37), job["brand"], font=bf, anchor="mm", fill=(255, 255, 255, 255))
    return a, lw + lo, lo, b, bo


def cta(ask, kw, pad=120, ink=(11, 107, 76)):
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    f1, f2 = font(46, False), next((font(z) for z in range(92, 40, -4) if d.textlength(kw, font=font(z)) <= 800), font(44))
    cw = int(max(d.textlength(ask, font=f1), d.textlength(kw, font=f2))) + pad
    im, o = rrect((cw, 250), 48, (255, 255, 255, 250))
    d = ImageDraw.Draw(im)
    d.text((o + cw / 2, o + 70), ask, font=f1, anchor="mm", fill=(70, 80, 76, 255))
    d.text((o + cw / 2, o + 165), kw, font=f2, anchor="mm", fill=ink + (255,))
    return im


def orbit_of(shots):
    R = []
    for s in shots[:6]:
        w = 250
        t = s.resize((w, int(s.height * w / s.width)), Image.LANCZOS).crop((0, 0, w, 420))
        im, o = rrect((w + 12, 432), 30, (255, 255, 255, 255), 8)
        m = Image.new("L", t.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, 419], 24, fill=255)
        im.paste(t, (o + 6, o + 6), m)
        R.append(im)
    return R


KID = {"a": 1.17, "z": 1.27}


def child(a, k, slow=0):
    """a grown-up voice becomes a child's: higher and a little lighter, the same length (slow = it was read slowly, so nothing has to be stretched)"""
    f = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", f"asetrate={int(SR * k)},aresample={SR}" + ("" if slow else f",atempo={1 / k:.5f}"), "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"]
    b = np.frombuffer(run(f, np.asarray(a, np.float32).tobytes()), np.float32)
    if slow:
        return b.copy()
    n = len(a)
    return np.pad(b, (0, max(0, n - len(b))))[:n].copy()


def render(job, out):
    base = os.path.join(HERE, "bl")
    cast = Cast(base)
    S = job["scenes"]
    if job.get("firm"):
        job["goods"], cast.col = [], job.get("col") or ""
        for i, p in enumerate((job.pop("pics", None) or [])[:3]):
            try:
                job["goods"].append(Goods(Image.open(io.BytesIO(base64.b64decode(p))).convert("RGB"), RIM[i % 3]))
            except Exception as e:
                print("pic:", str(e)[:80])
        cast.goods = job["goods"]
        try:
            cast.logo = Image.open(io.BytesIO(base64.b64decode(job["logo"]))) if job.get("logo") else None
        except Exception as e:
            print("logo:", str(e)[:80])
    recast(S, cast)
    U = (job.get("shots") or [])[:7]
    pics = []
    for p in (job.get("pics") or [])[:3]:  # a picture the owner gave
        try:
            x = Image.open(io.BytesIO(base64.b64decode(p))).convert("RGB")
            k = max(1, x.width / x.height)  # wide pictures are put in the middle of a soft copy of themselves
            y = x.resize((750, 1500), Image.BILINEAR).filter(ImageFilter.GaussianBlur(40))
            z = min(750 / x.width, 1500 / x.height)
            x = x.resize((int(x.width * z), int(x.height * z)), Image.LANCZOS)
            y.paste(x, ((750 - x.width) // 2, min(260, (1500 - x.height) // 2)))
            pics.append(y)
        except Exception as e:
            print("pic:", str(e)[:80])
    G = shoot(U)
    shots = [G[u] for u in U if u in G]
    main = shots[0] if U and U[0] in G else None
    spare = works(base)
    shots = shots + spare[: max(0, 6 - len(shots))]
    if not shots:
        raise RuntimeError("no pictures of the works")
    shots = pics + shots
    main = pics[0] if pics else main or shots[0]
    t = 0.12
    tracks = []
    whole = None
    if job.get("audio"):
        b = base64.b64decode(job["audio"])
        if job.get("raw"):
            b = run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(job["raw"]), "-ac", "1", "-i", "-", "-f", "wav", "-"], b)
        whole = split_audio(pcm(b), [s["say"] for s in S])
    for si, s in enumerate(S):
        a, cut_ = (whole[si], 0) if whole else (pcm(base64.b64decode(s["audio"])), 0) if s.get("audio") else (None, 0)
        if a is not None:
            a, cut_ = trim(a)
            w0 = [[max(0, x[0] - cut_), x[1], x[2]] for x in s["words"]] if s.get("words") else None
            e0 = env_of(a)
            wt0 = word_times(s.get("show") or s["say"], visemes(s["say"], e0, w0), len(a) / SR, w0)
            live_ = job.get("voice") == "gemini"  # a voice that already plays the words by itself: nothing is bent
            if w0 and len(w0) == len(wt0) and not live_:  # the times are exact: the breaths and the weight of the words can be set
                a, mv_ = breathe(a, wt0, 0.17 if s["h"] in KID else 0.23)
                w0 = [[mv_(x[0]), x[1], x[2]] for x in w0]
                s["words"], cut_ = w0, 0
                wt0 = word_times(s.get("show") or s["say"], None, len(a) / SR, w0)
                fc_ = stress(wt0)
            else:
                fc_ = ()
                if w0 and len(w0) == len(wt0):
                    s["words"], cut_ = w0, 0
            a = a if live_ else lively(a, sentences(wt0), 0.66 if s["h"] in KID else 0.92, fc_, 0.55 if s["h"] in KID else 1.0)
            a = studio(a, s["h"] in KID)
            if s["h"] in KID and not live_:
                kd = KID[s["h"]]
                a = child(a, kd, job.get("kr"))
                if job.get("kr") and s.get("words"):
                    s["words"], cut_ = [[x[0] / kd, x[1] / kd, x[2]] for x in s["words"]], cut_ / kd
            s["d"] = len(a) / SR
            s["env"] = env_of(a)
        else:
            s["d"] = max(1.8, len(s["say"]) / 14)
            s["env"] = np.full(int(s["d"] * 100), 0.1)
        wd = [[max(0, x[0] - cut_), x[1], x[2]] for x in s["words"]] if s.get("words") else None
        s["vis"] = visemes(s["say"], s["env"], wd)
        wt = word_times(s.get("show") or s["say"], s["vis"], s["d"], wd)
        s["cap"], s["sen"] = groups(wt), sentences(wt)
        s["pre"] = 1.0 if si == 0 else 0
        t += s["pre"]
        s["t0"] = t
        s["t1"] = t + s["d"] + (0.34 if s is not S[-1] else 1.6)
        if a is not None:
            tracks.append((t + 0.02, a))
        t = s["t1"]
    T = t
    seed = sum(map(ord, job["id"])) % 97
    au = mix(tracks, T, seed, str(job.get("m") or re.sub(r"^.*?(ny\d+).*$", r"\1", job["id"])), job.get("fest"), job.get("lang", "uz"))
    os.makedirs(out, exist_ok=True)
    wav = os.path.join(out, "_" + job["id"] + ".f32")
    au.tofile(wav)
    for s in S:
        s["card"], s["co"] = title_card(s["t"], s is S[0])
    n = int(T * FPS)
    R = np.zeros((n, 3))
    for s in S:
        i0, i1 = int(s["t0"] * FPS), min(n, int(s["t1"] * FPS) + 1)
        R[i0:i1] = np.stack(lips(s["vis"], s["env"], s["t1"] - s["t0"] + 1, i1 - i0, FPS, 0.045 - 0.02), 1)
    ME, MF = moods(S, n, FPS, len({s["h"] for s in S}) > 1)
    if os.environ.get("LIVE", "1") != "0" and not job.get("old"):
        try:
            import live
            on = np.zeros(n, int)
            for k, s in enumerate(S):
                on[int((s["t0"] - s["pre"]) * FPS) : int(s["t1"] * FPS) + 1] = ord(s["h"])
            def act(h):
                me = on == ord(h)
                return R, np.where(me[:, None], ME, MF), me
            cast.act, cast.C, cast.F, cast.B = (live, act), {}, {}, {}
        except Exception as e:  # without the faces the video is made the old way
            print("live: no", repr(e)[:200])
            if job.get("firm"):
                raise
    limg, lr, lo, bimg, bo = kit(job, job["label"])
    cimg = cta(job.get("ask", ""), job.get("kw", ""), ink=tone(job))
    shade = Image.new("L", (1, H), 0)
    for y in range(H):
        shade.putpixel((0, y), int(135 * ease((y - 1240) / 620)) if y > 1240 else int(80 * ease((330 - y) / 330)))
    shade = shade.resize((W, H))
    dark = Image.new("RGB", (W, H), (6, 18, 14))
    num = int(job.get("n", seed))
    walls, ph, orb = scene_of(base, shots, job, seed, None, S), Phone(main), orbit_of(shots)
    Q = cutaways(S, shots_of(S, cast, num), walls, base, num, job.get("fest"))
    kn = {}
    for x in Q:  # another take of the body for every shot
        if x["a"] in "cdbps":
            x["g"] = kn[x["h"]] = kn.get(x["h"], num % 2 - 1) + 1
    for h in {x["h"] for x in Q}:  # one walk for each of them, no longer than the steps last
        c = [x for x in Q if x["h"] == h and x["a"] == "c" and 1.4 < x["t1"] - x["t0"] < 5.4]
        if c and cast.act and os.path.exists(os.path.join(os.environ.get("LPDIR", cast.b), "gc", h + "w1.npz")):
            c[0]["walk"] = h + "w1"
    mp4 = os.path.join(out, job["id"] + ".mp4")
    snap = set(job.get("snap") or [])
    ff = None if snap else subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", wav, "-af", "loudnorm=I=-14:TP=-1.5:LRA=8,aresample=48000", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-maxrate", "6M", "-bufsize", "9M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-t", f"{T:.3f}", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
    cache = {}
    qi, prev, old = 0, None, None
    for i in range(n):
        t = i / FPS
        while qi < len(Q) - 1 and t >= Q[qi]["t1"]:
            qi += 1
            old = prev
        if snap and i not in snap:
            continue
        sh = Q[qi]
        idx = sh["s"]
        s = S[idx]
        q = t - s["t0"]
        L = s["t1"] - s["t0"]
        w = (float(R[i, 0]), float(R[i, 1]), float(R[i, 2]))
        MOOD["on"], MOOD["off"] = ME[i], MF[i]
        NOW[0] = i
        sh["e"] = float(ME[i, 2])
        im = Image.new("RGB", (W, H))
        person(im, cast, sh, t - sh["t0"], sh["t1"] - sh["t0"], t, w, walls[idx], ph, orb)
        if getattr(walls[-1], "party", None):
            walls[-1].party.front(im, t, sh["a"] in "cd")
        im.paste(dark, (0, 0), shade)
        prev = im.copy()
        new_ = qi > 0 and Q[qi - 1]["s"] != idx
        z = (t - sh["t0"]) / (0.30 if new_ else 0.16)
        if old is not None and new_ and z < 1:
            im = turn(old, im, z, (idx + num) % 5)
        elif old is not None and z < 1:  # soft cut
            im = Image.blend(old, im, 0.25 + 0.75 * ease(z))
        a = back((q + s["pre"]) / 0.45)
        cd, o_ = s["card"], s["co"]
        ty = 200 - (1 - a) * 90
        paste(im, cd, (W - cd.width) / 2, ty - o_, ease((q + s["pre"]) / 0.2) * (1 if q < L - 0.12 or idx == len(S) - 1 else 0.6))
        end = idx == len(S) - 1 and q > s["d"] * 0.35
        if q < s["d"] + 0.15:
            g = None
            for G_ in s["cap"]:
                if q >= G_[0][0] - 0.05:
                    g = G_
            if g:
                hi = max([j for j, x in enumerate(g) if q >= x[0] - 0.03] or [0])
                c = cap_img(g, hi, cache)
                paste(im, c, 0, 1345 - 45 * (c.height > 140) + 110 * (sh["h"] in FIRM and sh["a"] == "p"))
        if end:
            u = back((q - s["d"] * 0.35) / 0.45)
            pl = 1 + 0.02 * math.sin(t * 7)
            c = cimg if abs(pl - 1) < 0.004 else cimg.resize((int(cimg.width * pl), int(cimg.height * pl)), Image.BILINEAR)
            paste(im, c, (W - c.width) / 2, 1620 - c.height / 2 + (1 - u) * 300, 1)
        paste(im, bimg, 40 - bo, 90 - bo)
        paste(im, limg, W - 40 - lr, 102 - lo)
        if snap:
            im.save(os.path.join(out, f"{job['id']}_{i:04d}.jpg"), quality=82)
        else:
            ff.stdin.write(im.tobytes())
    os.remove(wav) if snap else None
    if snap:
        return T
    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    if ff.returncode or not os.path.getsize(mp4) > 100000:
        raise RuntimeError("video was not written")
    return T


# ---------- picture ads: one for every feature and language ----------
def cards(job, out):
    base = os.path.join(HERE, "bl")
    cast = Cast(base)
    L = job["cards"]
    U = list(dict.fromkeys(c.get("u") or "" for c in L))
    G = shoot([u for u in U if u][:140])
    spare = works(base)
    allw = list(G.values())[:12] + spare
    if not allw:
        raise RuntimeError("no pictures of the works")
    acts = {h: [a for a in "ps" if cast.has(h, a)] for h in "okaz"}
    os.makedirs(out, exist_ok=True)
    n = 0
    for i, c in enumerate(L):
        x = sum(map(ord, c["f"]))
        if c["h"] in "abz" and not (acts["a"] and acts["z"]):
            c["h"] = {"a": "o", "z": "k", "b": "d"}[c["h"]]
        P2 = "az" if c["h"] == "b" else "ok"
        two = c["h"] in "db" and acts[P2[0]] and acts[P2[1]]
        h = c["h"] if acts.get(c["h"]) else P2[0] if acts[P2[0]] else "k"
        a = "p" if two and "p" in acts[P2[0]] and "p" in acts[P2[1]] else acts[h][(i + x) % len(acts[h])]
        side = x % 2
        shot = G.get(c.get("u")) or spare[x % len(spare)] if spare or c.get("u") in G else allw[0]
        im = scene_of(base, [allw[(x + j) % len(allw)] for j in range(min(6, len(allw)))], {k: v for k, v in job.items() if k != "bg"}, x % 97, int(job.get("n", 0)) + i, [{}, {"f": WIDE.get(c.get("b"), "shahar" if c.get("b") in NEAR else c.get("b"))}])[1].frame(1.5 + x % 3)
        cl = cast.clip(h, a)
        limg, lr, lo, bimg, bo = kit(job, c["lab"])
        ca = cta(c["ask"], job["kw"])
        tc, to = title_card(c["t"], True)
        f = font(40)
        md = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        rows = [wrap(md, s, f, 800)[:2] for s in c["s"][:3]]
        hh = sum(50 * len(r) + 16 for r in rows) + 38
        box, xo = rrect((940, hh), 36, (8, 60, 46, 236))
        d = ImageDraw.Draw(box)
        y = xo + 26
        for r in rows:
            d.ellipse([xo + 30, y + 5, xo + 68, y + 43], fill=(255, 206, 58, 255))
            d.line([(xo + 40, y + 25), (xo + 47, y + 32), (xo + 59, y + 16)], fill=(20, 40, 30, 255), width=5)
            for z in r:
                d.text((xo + 90, y), z, font=f, fill=(255, 255, 255, 255))
                y += 50
            y += 16
        def fin(g, HH, name, foot):
            paste(g, box, (W - box.width) / 2, foot - hh - xo - (10 if HH > 1500 else -20))
            k = ca if HH > 1500 else ca.resize((int(ca.width * 0.8), int(ca.height * 0.8)), Image.LANCZOS)
            paste(g, k, (W - k.width) / 2, HH - k.height + (10 if HH > 1500 else 34) - (60 if HH > 1500 else 10))
            paste(g, tc, (W - tc.width) / 2, (200 if HH > 1500 else 150) - to)
            paste(g, bimg, 40 - bo, (90 if HH > 1500 else 40) - bo)
            paste(g, limg, W - 40 - lr, (102 if HH > 1500 else 52) - lo)
            g.save(os.path.join(out, name + ".jpg"), quality=86, optimize=True)

        def draw(HH, name):
            g = im.crop((0, (H - HH) // 2, W, (H - HH) // 2 + HH))
            sx = lambda v: W - v if side else v
            top = 250 + tc.height - 2 * to if HH > 1500 else 200 + tc.height - 2 * to
            foot = HH - (300 if HH > 1500 else 255)
            ph = Phone(shot, 430 if HH > 1500 else 330).img(0.0, 4 if side else -4)
            if two:
                sx = lambda v: v - 235
            g.paste(ph, (int(sx(775) - ph.width / 2), int(top + (20 if HH > 1500 else -20))), ph)
            ph_ = (foot + (60 if HH > 1500 else 90)) - top - 20
            ph_ = min(ph_, 1190) * (0.86 if a == "s" else 1) * (0.82 if h in "az" else 1)
            if two:
                fy = foot + (60 if HH > 1500 else 90)
                for k_, X in ((P2[1], 800), (P2[0], 280)):
                    z = cast.clip(k_, a)
                    p = z.img(z.n // 2, ph_ * (0.95 if k_ == P2[1] else 1))
                    if k_ == P2[1]:
                        p = p.transpose(Image.FLIP_LEFT_RIGHT)
                    shadow(g, X, fy - 12, p.width * 0.75)
                    over(g, p, X - p.width / 2, fy - p.height)
                return fin(g, HH, name, foot)
            p = cl.img(cl.n // 2 if a != "t" else 0, ph_)
            if side and a == "p":
                p = p.transpose(Image.FLIP_LEFT_RIGHT)
            fy = foot + (60 if HH > 1500 else 90)
            shadow(g, sx(320), fy - 12, p.width * 0.75)
            over(g, p, sx(320) - p.width / 2, fy - ph_)
            fin(g, HH, name, foot)
        draw(1920, "c_" + c["f"])
        draw(1350, "p_" + c["f"])
        n += 1
    return n


if __name__ == "__main__":
    J = json.load(open(sys.argv[1]))
    o = sys.argv[2]
    os.makedirs(o, exist_ok=True)
    st = {"id": J.get("id", "x"), "ok": False, "at": int(time.time())}
    try:
        if J.get("cards"):
            st["n"] = cards(J, o)
        else:
            try:
                st["dur"] = round(render(J, o), 1)
            except Exception:
                if "live" not in sys.modules or os.environ.get("LIVE") == "0" or J.get("firm"):
                    raise
                traceback.print_exc()
                print("live: failed, the same video the old way", flush=True)
                os.environ["LIVE"] = "0"
                st["dur"] = round(render(J, o), 1)
        st["ok"] = True
    except Exception as ex:
        traceback.print_exc()
        st["err"] = str(ex)[:300]
    json.dump(st, open(os.path.join(o, st["id"] + ".json"), "w"))
    print(json.dumps(st))
