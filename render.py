#!/usr/bin/env python3
# AI Marketing — vertical video renderer (GitHub Actions, free).
# Input: job JSON (env JOB or file). Output: out/<id>.mp4 + out/<id>.json (status).
# Sources: stock video / image URLs (Pexels, Pixabay, Wikimedia Commons) or generated gradient.
# Text: Pillow overlays (DejaVu Sans Bold: Latin incl. Ş Ç Ö Ğ, Cyrillic, Turkish).
# Audio: optional voice (mp3 URL) + music (music/*.mp3 in repo or a soft generated pad).
import json, os, sys, re, random, subprocess, urllib.request, urllib.parse, glob, math, shutil, time, traceback

W, H, FPS = 1080, 1920, 30
XF = 0.45  # transition length (s)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TRANS = ["fade", "slideleft", "slideup", "smoothleft", "circleopen", "wipeleft", "fadeblack", "smoothup"]


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + p.stderr[-800:])
    return p.stdout


def probe_dur(path):
    try:
        out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path])
        return float(out.strip())
    except Exception:
        return 0.0


def fetch(url, path, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AIMarketingVideo/1.0 (GitHub Actions)"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
            if os.path.getsize(path) > 1000:
                return path
        except Exception as e:
            last = e
        time.sleep(2 + i * 3)
    raise RuntimeError("download failed: " + str(last)[:200])


EMOJI = re.compile("[\U00010000-\U0010FFFF☀-➿️‍⬀-⯿←-⇿]")


def clean(t):
    t = EMOJI.sub("", str(t or ""))
    t = re.sub(r"[ \t]+", " ", t).strip()
    return t


def hex2rgb(h, a=255):
    h = str(h or "#000000").lstrip("#")
    if len(h) != 6:
        h = "000000"
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def font(size, bold=True):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT if bold else FONT_R, size)
    except Exception:
        return ImageFont.load_default()


def wrap(draw, text, fnt, maxw):
    lines = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            test = (cur + " " + w).strip()
            if draw.textlength(test, font=fnt) <= maxw or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def fit_text(draw, text, maxw, maxh, start, minsize=34):
    size = start
    while size >= minsize:
        f = font(size)
        lines = wrap(draw, text, f, maxw)
        lh = int(size * 1.22)
        if len(lines) * lh <= maxh and all(draw.textlength(l, font=f) <= maxw for l in lines):
            return f, lines, lh
        size -= 4
    f = font(minsize)
    lines = wrap(draw, text, f, maxw)[: max(1, maxh // int(minsize * 1.22))]
    return f, lines, int(minsize * 1.22)


def text_block(draw, text, cx, top, maxw, maxh, size, fill, box=None, accent=None, align="center"):
    if not text:
        return top
    f, lines, lh = fit_text(draw, text, maxw, maxh, size)
    tw = max(draw.textlength(l, font=f) for l in lines)
    th = lh * len(lines)
    pad = 34
    if box:
        x0 = cx - tw / 2 - pad if align == "center" else 60
        draw.rounded_rectangle([x0, top - pad * 0.7, x0 + tw + pad * 2, top + th + pad * 0.7], radius=34, fill=box)
        if accent:
            draw.rounded_rectangle([x0, top - pad * 0.7, x0 + 14, top + th + pad * 0.7], radius=7, fill=accent)
    y = top
    for l in lines:
        lw = draw.textlength(l, font=f)
        x = cx - lw / 2 if align == "center" else 60 + pad
        draw.text((x + 3, y + 3), l, font=f, fill=(0, 0, 0, 150))
        draw.text((x, y), l, font=f, fill=fill)
        y += lh
    return top + th


def overlay_png(path, job, i, n, sc):
    from PIL import Image, ImageDraw
    pal = job.get("pal") or ["#0f3d3e", "#1f6f6b", "#f2b134", "#ffffff"]
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # top gradient for readability of the handle
    for yy in range(0, 260):
        d.line([(0, yy), (W, yy)], fill=(0, 0, 0, int(110 * (1 - yy / 260))))
    handle = clean(job.get("handle", ""))
    if handle:
        f = font(38)
        tw = d.textlength(handle, font=f)
        d.rounded_rectangle([W / 2 - tw / 2 - 26, 70, W / 2 + tw / 2 + 26, 70 + 64], radius=32, fill=(0, 0, 0, 120))
        d.text((W / 2 - tw / 2, 80), handle, font=f, fill=(255, 255, 255, 235))
    if i == 0 and job.get("hook"):
        text_block(d, clean(job["hook"]), W / 2, 260, W - 140, 520, 92, hex2rgb(pal[2]), box=(0, 0, 0, 150))
    body = clean(sc.get("text", ""))
    if body:
        # bottom third
        f, lines, lh = fit_text(d, body, W - 220, 520, 70)
        th = lh * len(lines)
        top = H - 420 - th
        text_block(d, body, W / 2, top, W - 220, 520, 70, (255, 255, 255, 255), box=(0, 0, 0, 165), accent=hex2rgb(pal[2]))
    # progress dots
    if n > 1:
        r = 9
        total = n * (r * 2 + 16)
        x = W / 2 - total / 2
        for k in range(n):
            d.ellipse([x, H - 150, x + r * 2, H - 150 + r * 2], fill=hex2rgb(pal[2]) if k == i else (255, 255, 255, 120))
            x += r * 2 + 16
    img.save(path)


def gradient_png(path, pal, seed):
    from PIL import Image, ImageDraw, ImageFilter
    c0, c1, ac = hex2rgb(pal[0]), hex2rgb(pal[1]), hex2rgb(pal[2])
    img = Image.new("RGB", (W + 240, H + 240))
    d = ImageDraw.Draw(img)
    for y in range(img.height):
        t = y / img.height
        d.line([(0, y), (img.width, y)], fill=tuple(int(c0[k] + (c1[k] - c0[k]) * t) for k in range(3)))
    rnd = random.Random(seed)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    for _ in range(7):
        r = rnd.randint(160, 420)
        x, y = rnd.randint(0, img.width), rnd.randint(0, img.height)
        g.ellipse([x - r, y - r, x + r, y + r], fill=(ac[0], ac[1], ac[2], rnd.randint(28, 60)))
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    img.save(path, quality=92)


def end_png(path, job):
    from PIL import Image, ImageDraw
    pal = job.get("pal") or ["#0f3d3e", "#1f6f6b", "#f2b134", "#ffffff"]
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = 560
    y = text_block(d, clean(job.get("brand", "")), W / 2, y, W - 160, 360, 96, (255, 255, 255, 255)) + 90
    y = text_block(d, clean(job.get("cta", "")), W / 2, y, W - 180, 420, 74, hex2rgb(pal[2]), box=(0, 0, 0, 120)) + 110
    h = clean(job.get("handle", ""))
    if h:
        f = font(60)
        tw = d.textlength(h, font=f)
        d.rounded_rectangle([W / 2 - tw / 2 - 40, y, W / 2 + tw / 2 + 40, y + 110], radius=55, fill=hex2rgb(pal[2]))
        d.text((W / 2 - tw / 2, y + 22), h, font=f, fill=hex2rgb(pal[0]))
    cr = clean(job.get("credits", ""))
    if cr:
        f = font(26, False)
        for k, l in enumerate(wrap(d, cr, f, W - 160)[:5]):
            lw = d.textlength(l, font=f)
            d.text((W / 2 - lw / 2, H - 250 + k * 34), l, font=f, fill=(255, 255, 255, 170))
    img.save(path)


def scene_clip(i, src, dur, ovl, out, tmp):
    """Make one scene: background (video / image / gradient) + text overlay, exactly dur seconds."""
    vf_tail = "fps=%d,format=yuv420p" % FPS
    if src["type"] == "video":
        base = ["-stream_loop", "-1", "-i", src["path"]]
        vf = "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1,eq=brightness=-0.03:saturation=1.08,%s" % (W, H, W, H, vf_tail)
    elif src.get("fit") == "blur":
        # whole photo visible (real-estate / product photos): blurred backdrop + slow pan of the full photo
        from PIL import Image
        iw, ih = Image.open(src["path"]).size
        base = ["-loop", "1", "-framerate", str(FPS), "-i", src["path"]]
        s = min(W * 1.08 / iw, H * 0.70 / ih)
        fw, fh = max(2, int(iw * s) // 2 * 2), max(2, int(ih * s) // 2 * 2)
        cw = min(fw, W) // 2 * 2
        ox, oy = (W - cw) // 2, max(0, (H - fh) // 2 - 90)
        vf = None
        fc = ("[0:v]split=2[a][f];[a]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,boxblur=28:2,eq=brightness=-0.12:saturation=0.9,setsar=1[bg];"
              "[f]scale=%d:%d,crop=%d:%d:x='(in_w-%d)*t/%.3f':y=0,setsar=1[fg];[bg][fg]overlay=%d:%d,%s[b];"
              "[1:v]format=rgba,fade=t=in:st=0.15:d=0.45:alpha=1[o];[b][o]overlay=0:0:shortest=1,format=yuv420p[v]") % (W, H, W, H, fw, fh, cw, fh, cw, dur, ox, oy, vf_tail)
        run(["ffmpeg", "-y", "-loglevel", "error"] + base + ["-loop", "1", "-framerate", str(FPS), "-i", ovl, "-filter_complex", fc, "-map", "[v]", "-t", "%.3f" % dur, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out])
        return
    else:
        from PIL import Image
        iw, ih = Image.open(src["path"]).size
        base = ["-loop", "1", "-framerate", str(FPS), "-i", src["path"]]
        # slow pan (Ken Burns) across the image
        if iw / ih >= W / H:
            sh = int(H * 1.08)
            sw = int(iw * sh / ih)
            sw += sw % 2
            vf = "scale=%d:%d,crop=%d:%d:x='(in_w-%d)*t/%.3f':y='(in_h-%d)/2',setsar=1,%s" % (sw, sh, W, H, W, dur, H, vf_tail)
        else:
            sw = int(W * 1.08)
            sh = int(ih * sw / iw)
            sh += sh % 2
            vf = "scale=%d:%d,crop=%d:%d:x='(in_w-%d)/2':y='(in_h-%d)*t/%.3f',setsar=1,%s" % (sw, sh, W, H, W, H, dur, vf_tail)
    fc = "[0:v]%s[b];[1:v]format=rgba,fade=t=in:st=0.15:d=0.45:alpha=1[o];[b][o]overlay=0:0:shortest=1,format=yuv420p[v]" % vf
    run(["ffmpeg", "-y", "-loglevel", "error"] + base + ["-loop", "1", "-framerate", str(FPS), "-i", ovl, "-filter_complex", fc, "-map", "[v]", "-t", "%.3f" % dur, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out])


UA = {"User-Agent": "AIMarketingVideo/1.0 (GitHub Actions; video renderer)"}
BAD_TITLE = re.compile(r"map|plan\b|diagram|logo|flag|coat of arms|drawing|scheme|stamp|banknote|coin|portrait|selfie|people|crowd|children|kids|interior|ceiling|detail", re.I)


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode("utf-8"))


def add_credit(job, text):
    cr = [c.strip() for c in str(job.get("credits") or "").split(" · ") if c.strip()]
    if text and text not in cr:
        cr.append(text)
    job["credits"] = " · ".join(cr)[:260]


COMMONS_SEEN = set()


def commons_image(job, q, path):
    """Real landmark photo from Wikimedia Commons (free licence), landscape, >=1600 px."""
    url = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6&gsrlimit=30&gsrsearch="
           + urllib.parse.quote(q + " filetype:bitmap") + "&prop=imageinfo&iiprop=url|size|mime|extmetadata&iiextmetadatafilter=LicenseShortName|Artist&iiurlwidth=1600")
    pages = (get_json(url).get("query") or {}).get("pages") or {}
    cands = []
    for pg in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        ii = (pg.get("imageinfo") or [{}])[0]
        m = ii.get("extmetadata") or {}
        lic = str((m.get("LicenseShortName") or {}).get("value", "")).strip()
        who = re.sub(r"<[^>]+>", "", str((m.get("Artist") or {}).get("value", "")))
        who = re.sub(r"\s+", " ", who).strip()[:40]
        w, h = int(ii.get("width") or 0), int(ii.get("height") or 1)
        if not ii.get("thumburl") or "jpeg" not in str(ii.get("mime", "")) or w < 1600 or w < h * 1.15:
            continue
        if not re.match(r"^(cc0|public domain|pd\b|cc[ -]by)", lic, re.I) or BAD_TITLE.search(str(pg.get("title", ""))):
            continue
        if ii["thumburl"] in COMMONS_SEEN:
            continue
        cands.append((ii["thumburl"], (who + " · " if who else "") + lic))
    if not cands:
        raise RuntimeError("no commons image for " + q)
    u, cr = random.Random(str(job.get("id")) + q).choice(cands[:8])
    COMMONS_SEEN.add(u)
    fetch(u, path)
    add_credit(job, cr + " · Wikimedia Commons")
    return path


MOOD_Q = {
    "calm": ["oriental instrumental", "piano instrumental", "ambient cinematic", "world music instrumental"],
    "warm": ["oriental instrumental", "middle eastern instrumental", "acoustic guitar instrumental", "ethnic instrumental"],
    "upbeat": ["upbeat instrumental", "happy acoustic", "uplifting instrumental", "world music upbeat"],
}


def openverse_music(job, tmp):
    """Free-licence (CC0 / CC BY) instrumental track from Openverse, preferring Jamendo musicians."""
    rnd = random.Random(str(job.get("id")))
    q = rnd.choice(job.get("music_q") or MOOD_Q.get(job.get("mood"), MOOD_Q["calm"]))
    j = get_json("https://api.openverse.org/v1/audio/?category=music&license=cc0,pdm,by&page_size=20&q=" + urllib.parse.quote(q))
    bad = re.compile(r"vocal|voice|speech|podcast|sound ?effect|sfx|noise|asmr|rap|remix", re.I)
    res = []
    for x in j.get("results") or []:
        d = int(x.get("duration") or 0)
        txt = str(x.get("title", "")) + " " + " ".join(t.get("name", "") for t in (x.get("tags") or []))
        if x.get("url", "").startswith("https") and 40000 <= d <= 480000 and str(x.get("license")) in ("cc0", "pdm", "by") and not bad.search(txt):
            res.append(x)
    jm = [x for x in res if x.get("source") == "jamendo"]
    if len(jm) >= 3:
        res = jm
    if not res:
        raise RuntimeError("no openverse music")
    x = rnd.choice(res)
    p = fetch(x["url"], os.path.join(tmp, "music_ov"))
    lic = "CC BY " + str(x.get("license_version") or "") if x.get("license") == "by" else str(x.get("license")).upper()
    add_credit(job, "Music: " + str(x.get("title", ""))[:40] + (" — " + str(x.get("creator"))[:30] if x.get("creator") else "") + " (" + lic.strip() + ")")
    return p


# Soft fallback music when music/*.mp3 is empty: a slow 4-chord progression (warm pad + gentle arpeggio).
CHORDS = {
    "calm": [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66], [164.81, 196.0, 246.94]],
    "warm": [[146.83, 220.0, 293.66], [130.81, 196.0, 261.63], [116.54, 174.61, 233.08], [130.81, 196.0, 246.94]],
    "upbeat": [[261.63, 329.63, 392.0], [196.0, 246.94, 293.66], [220.0, 261.63, 329.63], [174.61, 220.0, 261.63]],
}


def music(job, total, tmp):
    files = sorted(glob.glob("music/*.mp3"))
    mood = job.get("mood", "calm")
    if job.get("music_url"):  # auto-picked free-license track (CC0 / CC BY)
        try:
            p = fetch(job["music_url"], os.path.join(tmp, "music_auto"))
            if probe_dur(p) >= 20:
                return ["-stream_loop", "-1", "-i", p], 0.16
        except Exception as e:
            print("auto music skipped:", e)
    if not files and job.get("music_auto", True):  # nothing uploaded and no auto track from the bot: try Openverse from here
        try:
            p = openverse_music(job, tmp)
            if probe_dur(p) >= 20:
                return ["-stream_loop", "-1", "-i", p], 0.16
        except Exception as e:
            print("openverse music skipped:", e)
    if files:
        pick = [f for f in files if os.path.basename(f).lower().startswith((mood + "_", "any_"))] or [f for f in files if mood in os.path.basename(f).lower()] or files
        return ["-stream_loop", "-1", "-i", random.Random(job.get("id", "")).choice(pick)], 0.16
    ch = CHORDS.get(mood, CHORDS["calm"])
    L = 2.0 if mood == "upbeat" else 4.0  # chord length (s)
    env = "(1-exp(-4*mod(t,%.1f)))*(0.55+0.45*exp(-0.5*mod(t,%.1f)))*min(1,(%.1f-mod(t,%.1f))*4)" % (L, L, L, L)

    def chord(c):
        pad = "+".join("0.045*sin(2*PI*%.2f*t)+0.015*sin(2*PI*%.2f*t)" % (f, f * 2) for f in c)
        step = L / 4.0
        arp = "0.03*sin(2*PI*if(lt(mod(t,%.2f),%.2f),%.2f,if(lt(mod(t,%.2f),%.2f),%.2f,%.2f))*t)*exp(-3*mod(t,%.2f))" % (L, step, c[0] * 2, L, step * 2, c[1] * 2, c[2] * 2, step)
        return "(%s+%s)" % (pad, arp)

    seg = "mod(floor(t/%.1f),4)" % L
    expr = "if(eq(%s,0),%s,if(eq(%s,1),%s,if(eq(%s,2),%s,%s)))" % (seg, chord(ch[0]), seg, chord(ch[1]), seg, chord(ch[2]), chord(ch[3]))
    expr = "(%s)*%s" % (expr, env)
    return ["-f", "lavfi", "-t", "%.2f" % total, "-i", "aevalsrc='%s|%s':s=44100" % (expr, expr)], 1.8


def render(job, outdir):
    jid = re.sub(r"[^A-Za-z0-9_-]", "", str(job.get("id", "test")))[:40] or "test"
    tmp = "tmp_" + jid
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    pal = job.get("pal") or ["#0f3d3e", "#1f6f6b", "#f2b134", "#ffffff"]
    scenes = [s for s in (job.get("scenes") or []) if isinstance(s, dict)][:max(1, min(12, int(job.get("max") or 6)))]
    if not scenes:
        scenes = [{"text": job.get("hook", "")}]
    # voice
    voice, vdur = None, 0.0
    if job.get("voice_url"):
        try:
            voice = fetch(job["voice_url"], os.path.join(tmp, "voice.mp3"))
            vdur = probe_dur(voice)
            if vdur < 1:
                voice, vdur = None, 0.0
        except Exception as e:
            print("voice skipped:", e)
            voice = None
    END = 2.8
    n = len(scenes)
    if voice:
        content = max(vdur + 0.6 - END, n * 2.4)
        weights = [max(1.0, len(clean(s.get("say") or s.get("text") or ""))) for s in scenes]
        sw = sum(weights)
        durs = [max(2.4, content * w / sw) for w in weights]
    else:
        durs = [max(2.6, min(4.6, 1.6 + len(clean(s.get("text", ""))) / 22.0)) for s in scenes]
    if job.get("sdur") and not voice:
        durs = [max(2.0, min(6.0, float(job["sdur"]))) for s in scenes]
    durs = [d + XF for d in durs]  # transitions eat XF from each joint
    # backgrounds
    srcs = []
    for i, s in enumerate(scenes):
        src = s.get("src") or {}
        t = src.get("type")
        got = None
        if t == "commons" and src.get("q"):
            try:
                got = {"type": "image", "path": commons_image(job, src["q"], os.path.join(tmp, "src%d.jpg" % i))}
            except Exception as e:
                print("scene", i, "commons failed:", e)
        if t in ("video", "image") and src.get("url"):
            ext = ".mp4" if t == "video" else ".jpg"
            try:
                p = fetch(src["url"], os.path.join(tmp, "src%d%s" % (i, ext)))
                if t == "video" and probe_dur(p) < 0.5:
                    raise RuntimeError("bad video")
                got = {"type": t, "path": p}
                if t == "image" and (src.get("fit") or job.get("fit")) == "blur":
                    got["fit"] = "blur"
            except Exception as e:
                print("scene", i, "source failed:", e)
        if not got:
            p = os.path.join(tmp, "bg%d.jpg" % i)
            gradient_png(p, pal, str(job.get("id")) + str(i))
            got = {"type": "image", "path": p}
        srcs.append(got)
    clips = []
    for i, s in enumerate(scenes):
        ov = os.path.join(tmp, "ov%d.png" % i)
        overlay_png(ov, job, i, n, s)
        out = os.path.join(tmp, "c%d.mp4" % i)
        scene_clip(i, srcs[i], durs[i], ov, out, tmp)
        clips.append(out)
    # music is chosen before the end card so its credit can be shown there
    mus, mvol = music(job, sum(durs) + END + XF - XF * n + 1, tmp)
    # end card
    bg = os.path.join(tmp, "bgend.jpg")
    gradient_png(bg, pal, str(job.get("id")) + "end")
    ov = os.path.join(tmp, "ovend.png")
    end_png(ov, job)
    out = os.path.join(tmp, "cend.mp4")
    scene_clip(n, {"type": "image", "path": bg}, END + XF, ov, out, tmp)
    clips.append(out)
    durs.append(END + XF)
    # join with transitions
    rnd = random.Random(str(job.get("id")))
    inputs, fc, prev, off = [], [], "0:v", 0.0
    for c in clips:
        inputs += ["-i", c]
    for k in range(1, len(clips)):
        off += durs[k - 1] - XF
        lab = "x%d" % k
        fc.append("[%s][%d:v]xfade=transition=%s:duration=%.2f:offset=%.3f[%s]" % (prev, k, rnd.choice(TRANS), XF, off, lab))
        prev = lab
    total = sum(durs) - XF * (len(clips) - 1)
    joined = os.path.join(tmp, "joined.mp4")
    if fc:
        run(["ffmpeg", "-y", "-loglevel", "error"] + inputs + ["-filter_complex", ";".join(fc), "-map", "[%s]" % prev, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", joined])
    else:
        shutil.copy(clips[0], joined)
    # audio
    final = os.path.join(outdir, jid + ".mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", joined] + mus
    if voice:
        cmd += ["-i", voice]
        afc = "[1:a]volume=%.2f,afade=t=in:d=1.2,afade=t=out:st=%.2f:d=1.8[m];[2:a]adelay=350|350,apad,volume=1.6[v];[v][m]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[a]" % (mvol * 0.55, max(0.5, total - 1.8))
    else:
        afc = "[1:a]volume=%.2f,afade=t=in:d=1.2,afade=t=out:st=%.2f:d=1.8,alimiter=limit=0.95[a]" % (mvol, max(0.5, total - 1.8))
    cmd += ["-filter_complex", afc, "-map", "0:v", "-map", "[a]", "-t", "%.3f" % total, "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-maxrate", "6M", "-bufsize", "12M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart", final]
    run(cmd)
    size = os.path.getsize(final)
    info = {"ok": True, "id": jid, "dur": round(probe_dur(final), 2), "size": size, "w": W, "h": H, "voice": bool(voice), "at": int(time.time())}
    json.dump(info, open(os.path.join(outdir, jid + ".json"), "w"))
    shutil.rmtree(tmp, ignore_errors=True)
    return info


def main():
    outdir = sys.argv[2] if len(sys.argv) > 2 else "out"
    raw = os.environ.get("JOB") or (open(sys.argv[1]).read() if len(sys.argv) > 1 else "{}")
    try:
        job = json.loads(raw)
        if isinstance(job, str):
            job = json.loads(job)
    except Exception:
        job = {}
    jid = re.sub(r"[^A-Za-z0-9_-]", "", str(job.get("id", "test")))[:40] or "test"
    try:
        info = render(job, outdir)
        print("OK", json.dumps(info))
    except Exception as e:
        os.makedirs(outdir, exist_ok=True)
        err = str(e)[-600:]
        json.dump({"ok": False, "id": jid, "err": err, "at": int(time.time())}, open(os.path.join(outdir, jid + ".json"), "w"))
        traceback.print_exc()
        print("FAILED", err)


if __name__ == "__main__":
    main()
