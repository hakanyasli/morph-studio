#!/usr/bin/env python3
"""
morph_gui.py — Morph Studio, wizard front-end for latent_morph.py.

New in this version:
  • Light / Dark toggle (☀︎/☾) — all popups readable in both
  • English / Türkçe language switch
  • Fixed two-column spacing so each ⓘ sits with its own setting
  • Live preview / replay moved to the bottom centre, sharing space with
    the technical log (whichever is showing)

Optional drop-in assets, same folder as this file:
    EceArtStart.png / .jpg   → preloaded as Painting A
    EceArtEnd.png   / .jpg   → preloaded as Painting B
    EceArt*.mp3 (or any audio here) → preloaded as music
"""

import os
import re
import sys
import math
import queue
import random
import tempfile
import threading
import subprocess
import webbrowser
from datetime import datetime

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from PIL import Image, ImageTk
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False

FROZEN = getattr(sys, "frozen", False)          # True inside the .app bundle
HERE = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_fetch                               # noqa: E402

ENGINE = os.path.join(HERE, "latent_morph.py")
DEFAULT_MODEL = model_fetch.DEFAULT_KEY          # "turbo"
MODE_KEYS = ("turbo", "classic")
MODE_STEPS = {"turbo": 2, "classic": 20}
SEC_PER_STEP = {"turbo": 0.45, "classic": 0.75}   # calibrated on M2 Pro, see README
BLEND_COST = 2.4
REFINE = 0.34                                    # must match latent_morph default
DEFAULT_OUT_DIR = os.path.expanduser("~/Movies")
FRAME_RE = re.compile(r"frame\s+(\d+)/(\d+)")
DL_RE = re.compile(r"\[dl\]\s+(\d+)/(\d+)\s+MB")

APP_NAME = "Morph Studio"
APP_YEAR = "2026"
AUTHOR = "Hakan YASLI"
LINKEDIN = "https://www.linkedin.com/in/hakanyasli/"
GITHUB = "https://github.com/hakanyasli"

AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac")

LOG_NOISE = ("[transformers]", "unauthenticated requests", "FutureWarning",
             "deprecate(", "warnings.warn", "torchvision", "site-packages",
             "Loading pipeline components", "Loading weights", "it/s]", "s/it]")

DEFAULTS = {"strength": 0.60, "guidance": 7.5, "frames": 24, "steps": 2,
            "interp": 4, "fps": 12, "seed": 42, "size": "512",
            "pingpong": False, "ramp": True, "volume": 70, "fade": True,
            "blend": 0.80}

PALETTE = {
    "light": {"bg": "#f2f2f6", "card": "#ffffff", "fg": "#16161a",
              "sub": "#6a6a72", "accent": "#0a68d8", "field": "#ffffff",
              "border": "#d4d4dc", "logbg": "#101014", "logfg": "#dcdce2",
              "btn": "#e6e6ec", "sel": "#0a68d8"},
    "dark": {"bg": "#1c1c20", "card": "#26262c", "fg": "#ececf0",
             "sub": "#9a9aa4", "accent": "#69a9ff", "field": "#303038",
             "border": "#3a3a44", "logbg": "#0c0c10", "logfg": "#d8d8de",
             "btn": "#33333c", "sel": "#69a9ff"},
}

RED = (224, 50, 44)
VIOLET = (123, 47, 190)


def _lerp_hex(c1, c2, t):
    return "#%02x%02x%02x" % tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def draw_logo(cv, cx, cy, r):
    """Yin-yang of two gradient tadpoles: red⇄violet, no dots."""
    n = 28
    step = 180.0 / n
    for i in range(n):
        col = _lerp_hex(RED, VIOLET, i / (n - 1))
        cv.create_arc(cx - r, cy - r, cx + r, cy + r,
                      start=90 + i * step, extent=step + 0.8,
                      fill=col, outline=col, style="pieslice")
    for i in range(n):
        col = _lerp_hex(VIOLET, RED, i / (n - 1))
        cv.create_arc(cx - r, cy - r, cx + r, cy + r,
                      start=-90 + i * step, extent=step + 0.8,
                      fill=col, outline=col, style="pieslice")
    h = r / 2.0
    cv.create_oval(cx - h, cy - r, cx + h, cy,
                   fill=_lerp_hex(VIOLET, RED, 0.15), outline="")
    cv.create_oval(cx - h, cy, cx + h, cy + r,
                   fill=_lerp_hex(RED, VIOLET, 0.15), outline="")


# ===========================================================================
# Strings
# ===========================================================================
S = {
"en": {
 "subtitle": "painting → painting · latent-space morphs",
 "help": "Help", "about": "About",
 "back": "◀ Back", "next": "Next ▶", "reset": "⟲ Reset",
 "p1": "1 of 3 · Choose your paintings",
 "p2": "2 of 3 · Settings",
 "p3": "3 of 3 · Make the video",
 "paintings": "Paintings — any size or shape, never cropped",
 "painting_a": "Painting A", "painting_b": "Painting B",
 "browse": "Browse…", "change": "Change…",
 "prompts": "Describe each painting in a few words (this strongly affects quality)",
 "prompt_a": "Prompt A", "prompt_b": "Prompt B",
 "settings": "Settings — click any ⓘ for a plain explanation",
 "strength": "Strength (dreaminess)", "guidance": "Guidance",
 "frames": "Frames (AI renders)", "steps": "Steps per frame",
 "interp": "Smoothing ×", "fps": "FPS", "seed": "Seed",
 "size": "Size (px, longest edge)",
 "ramp": "Start and end on my real paintings",
 "pingpong": "Ping-pong loop",
 "music": "Music (optional)", "soundfile": "Sound file",
 "volume": "Volume (0–100)", "fade": "Fade in / out (5 s)",
 "whatyouget": "What you'll get",
 "savedhere": "Videos are saved here, auto-named Morph_<date>_<time>.mp4",
 "folder": "Folder",
 "make": "▶  Make my video", "stop": "■  Stop", "play": "Play video",
 "showlog": "Show technical details",
 "ready": "Ready when you are.",
 "est": ("▶  Finished video: {secs} seconds  ·  {total} frames  ·  longest edge "
         "{px}px  ·  roughly {mb} MB\n⏱  Estimated render time: {eta}   "
         "({f} AI frames × {s} steps)"),
 "sum": ("{secs} second video · longest edge {px}px · dreaminess {st} · {music}\n"
         "saving into {dir}"),
 "nomusic": "no music",
 "st_loading": "Loading the AI…", "st_nodl": "It is already on this Mac — no download needed.",
 "st_prep": "Preparing the one-time download…",
 "st_prep_sub": "About 2–3 GB. A megabyte counter will appear here.",
 "engine": "AI engine",
 "mode": "Mode",
 "mode_turbo": "Fast — SD-Turbo (recommended)",
 "mode_classic": "Classic — Stable Diffusion 1.5",
 "blend": "Blend with originals",
 "st_refine": "Adding frames where the motion jumps…",
 "st_refine_sub": "Painting extra in-betweens so no step is abrupt.",
 "st_dl": "Downloading the AI — one time only…",
 "st_dl_sub": "{got} MB of about {tot} MB. Later runs skip this entirely.",
 "st_look": "Looking at your two paintings…",
 "st_paint": "Painting {n} frames…", "st_slow": "This is the slow part.",
 "st_frame": "Painting frame {c} of {t}…", "st_pct": "{p}% complete",
 "st_smooth": "Smoothing the motion…", "st_almost": "Almost done.",
 "st_music": "Adding your music…",
 "st_stopping": "Stopping…", "st_stopping_sub": "Finishing the current frame first.",
 "st_done": "✓ Your video is ready.",
 "st_done_sub": "Saved as {f} — click 'Play video' to watch it.",
 "st_stopped": "Stopped — your partial video was saved.",
 "st_stopped_sub": "Saved as {f} (the frames painted before you stopped).",
 "st_nothing": "Stopped before anything could be saved.",
 "st_nothing_sub": "Too few frames had been painted to make a video.",
 "st_fail": "The video could not be made.",
 "st_fail_sub": "Tick 'Show technical details' below and read the last few lines.",
 "replay": "replay {i}/{n}", "frame": "frame {c}/{t}",
 "dlg_stop_t": "Stop?", "dlg_stop_h": "Stop making the video?",
 "dlg_stop_1": "The AI is still painting.",
 "dlg_stop_2": ("If you stop now, everything painted so far is still saved as a "
                "shorter video — only the unpainted frames will be missing."),
 "dlg_stop_3": "The file will be named …_unfinished.mp4",
 "dlg_stop_keep": "Cancel — keep painting",
 "dlg_stop_save": "Stop — save what exists",
 "btn_stop": "Stop", "btn_cancel": "Cancel",
 "dlg_reset_t": "Start over?", "dlg_reset_h": "Start over from the beginning?",
 "dlg_reset_1": "This will:",
 "dlg_reset_2": "•  stop any video being painted right now",
 "dlg_reset_3": "•  clear the progress and preview",
 "dlg_reset_4": "•  return every setting to its default",
 "dlg_reset_5": "then take you back to page 1.",
 "dlg_reset_6": "A video already saved on disk is not deleted.",
 "btn_startover": "Start over",
 "err_missing_t": "Missing file", "err_missing_b": "{n} is not set to a valid file.",
 "err_engine_t": "Engine missing",
 "err_engine_b": "latent_morph.py was not found next to this app:\n{p}\n\nKeep both files in the same folder.",
 "err_folder_t": "Folder problem", "err_folder_b": "Cannot write to:\n{p}",
 "err_busy_t": "Please wait", "err_busy_b": "Finish or stop the current video first.",
 "notfound_t": "Not found", "notfound_b": "The video file isn't there yet.",
 "setdefault": "Set to default ({v})", "ok": "OK",
 "credits": "Crafted with Claude by Anthropic\nPowered by SD-Turbo / Stable Diffusion 1.5 · PyTorch · MPS\nAttention blending inspired by FreeMorph (ICCV 2025)",
 "close": "Close",
 "images_ft": "Images", "audio_ft": "Audio", "allfiles": "All files",
 "pick_img": "Choose a painting", "pick_audio": "Choose a sound file",
 "pick_dir": "Choose where to save videos",
},
"tr": {
 "subtitle": "resimden resme · gizli-uzay geçişleri",
 "help": "Yardım", "about": "Hakkında",
 "back": "◀ Geri", "next": "İleri ▶", "reset": "⟲ Sıfırla",
 "p1": "1 / 3 · Resimlerinizi seçin",
 "p2": "2 / 3 · Ayarlar",
 "p3": "3 / 3 · Videoyu oluşturun",
 "paintings": "Resimler — her boyut ve oranda, asla kırpılmaz",
 "painting_a": "Resim A", "painting_b": "Resim B",
 "browse": "Gözat…", "change": "Değiştir…",
 "prompts": "Her resmi birkaç kelimeyle tanımlayın (kaliteyi güçlü biçimde etkiler)",
 "prompt_a": "Tanım A", "prompt_b": "Tanım B",
 "settings": "Ayarlar — açıklama için herhangi bir ⓘ düğmesine tıklayın",
 "strength": "Yoğunluk (rüya etkisi)", "guidance": "Yönlendirme",
 "frames": "Kare (yapay zekâ çizimi)", "steps": "Kare başına adım",
 "interp": "Yumuşatma ×", "fps": "Saniyedeki kare", "seed": "Tohum",
 "size": "Boyut (px, en uzun kenar)",
 "ramp": "Gerçek resimlerimle başla ve bitir",
 "pingpong": "Gidip gelen döngü",
 "music": "Müzik (isteğe bağlı)", "soundfile": "Ses dosyası",
 "volume": "Ses düzeyi (0–100)", "fade": "Yumuşak giriş / çıkış (5 sn)",
 "whatyouget": "Elde edeceğiniz sonuç",
 "savedhere": "Videolar buraya Morph_<tarih>_<saat>.mp4 adıyla kaydedilir",
 "folder": "Klasör",
 "make": "▶  Videomu oluştur", "stop": "■  Durdur", "play": "Videoyu oynat",
 "showlog": "Teknik ayrıntıları göster",
 "ready": "Hazır olduğunuzda başlayabiliriz.",
 "est": ("▶  Videonun süresi: {secs} saniye  ·  {total} kare  ·  en uzun kenar "
         "{px}px  ·  yaklaşık {mb} MB\n⏱  Tahmini oluşturma süresi: {eta}   "
         "({f} yapay zekâ karesi × {s} adım)"),
 "sum": ("{secs} saniyelik video · en uzun kenar {px}px · yoğunluk {st} · {music}\n"
         "kaydedilecek konum: {dir}"),
 "nomusic": "müzik yok",
 "st_loading": "Yapay zekâ yükleniyor…", "st_nodl": "Bu Mac'te zaten var — indirme gerekmiyor.",
 "st_prep": "Tek seferlik indirme hazırlanıyor…",
 "st_prep_sub": "Yaklaşık 2–3 GB. Burada bir megabayt sayacı görünecek.",
 "engine": "Yapay zekâ motoru",
 "mode": "Mod",
 "mode_turbo": "Hızlı — SD-Turbo (önerilen)",
 "mode_classic": "Klasik — Stable Diffusion 1.5",
 "blend": "Orijinallerle harmanla",
 "st_refine": "Hareketin sıçradığı yerlere kare ekleniyor…",
 "st_refine_sub": "Hiçbir geçiş sert olmasın diye ek ara kareler çiziliyor.",
 "st_dl": "Yapay zekâ indiriliyor — yalnızca bir kez…",
 "st_dl_sub": "{tot} MB'ın {got} MB'ı indirildi. Sonraki çalıştırmalar bu adımı atlar.",
 "st_look": "İki resminiz inceleniyor…",
 "st_paint": "{n} kare çiziliyor…", "st_slow": "Yavaş olan kısım burası.",
 "st_frame": "{t} karenin {c}. karesi çiziliyor…", "st_pct": "%{p} tamamlandı",
 "st_smooth": "Hareket yumuşatılıyor…", "st_almost": "Neredeyse bitti.",
 "st_music": "Müziğiniz ekleniyor…",
 "st_stopping": "Durduruluyor…", "st_stopping_sub": "Önce mevcut kare tamamlanıyor.",
 "st_done": "✓ Videonuz hazır.",
 "st_done_sub": "{f} olarak kaydedildi — izlemek için 'Videoyu oynat'a tıklayın.",
 "st_stopped": "Durduruldu — kısmi videonuz kaydedildi.",
 "st_stopped_sub": "{f} olarak kaydedildi (durdurmadan önce çizilen kareler).",
 "st_nothing": "Hiçbir şey kaydedilemeden durduruldu.",
 "st_nothing_sub": "Video oluşturmak için çizilen kare sayısı yetersizdi.",
 "st_fail": "Video oluşturulamadı.",
 "st_fail_sub": "Aşağıdaki 'Teknik ayrıntıları göster' kutusunu işaretleyip son satırları okuyun.",
 "replay": "tekrar {i}/{n}", "frame": "kare {c}/{t}",
 "dlg_stop_t": "Durdurulsun mu?", "dlg_stop_h": "Video oluşturma durdurulsun mu?",
 "dlg_stop_1": "Yapay zekâ hâlâ çiziyor.",
 "dlg_stop_2": ("Şimdi durdurursanız, o ana kadar çizilen her şey daha kısa bir "
                "video olarak yine de kaydedilir — yalnızca çizilmemiş kareler eksik olur."),
 "dlg_stop_3": "Dosya adı …_unfinished.mp4 olacaktır",
 "dlg_stop_keep": "Vazgeç — çizime devam et",
 "dlg_stop_save": "Durdur — mevcut olanı kaydet",
 "btn_stop": "Durdur", "btn_cancel": "Vazgeç",
 "dlg_reset_t": "Baştan mı başlanılsın?", "dlg_reset_h": "En baştan başlansın mı?",
 "dlg_reset_1": "Bu işlem:",
 "dlg_reset_2": "•  şu anda çizilen videoyu durdurur",
 "dlg_reset_3": "•  ilerlemeyi ve önizlemeyi temizler",
 "dlg_reset_4": "•  tüm ayarları varsayılana döndürür",
 "dlg_reset_5": "ve sizi 1. sayfaya geri götürür.",
 "dlg_reset_6": "Diske kaydedilmiş bir video silinmez.",
 "btn_startover": "Baştan başla",
 "err_missing_t": "Dosya eksik", "err_missing_b": "{n} geçerli bir dosyaya ayarlanmadı.",
 "err_engine_t": "Motor dosyası eksik",
 "err_engine_b": "latent_morph.py bu uygulamanın yanında bulunamadı:\n{p}\n\nİki dosyayı aynı klasörde tutun.",
 "err_folder_t": "Klasör sorunu", "err_folder_b": "Şuraya yazılamıyor:\n{p}",
 "err_busy_t": "Lütfen bekleyin", "err_busy_b": "Önce mevcut videoyu bitirin veya durdurun.",
 "notfound_t": "Bulunamadı", "notfound_b": "Video dosyası henüz orada değil.",
 "setdefault": "Varsayılana ayarla ({v})", "ok": "Tamam",
 "credits": "Anthropic'in Claude modeliyle hazırlandı\nSD-Turbo / Stable Diffusion 1.5 · PyTorch · MPS ile çalışır\nDikkat harmanlaması FreeMorph'tan (ICCV 2025) esinlenmiştir",
 "close": "Kapat",
 "images_ft": "Görseller", "audio_ft": "Ses", "allfiles": "Tüm dosyalar",
 "pick_img": "Bir resim seçin", "pick_audio": "Bir ses dosyası seçin",
 "pick_dir": "Videoların kaydedileceği yeri seçin",
},
}

HELP = {
"en": {
 "mode": ("Mode — which AI paints the frames",
   "Fast (SD-Turbo): paints a frame in 1–4 steps — several times quicker. "
   "Use 2 steps. Guidance is ignored in this mode.\n\n"
   "Classic (Stable Diffusion 1.5): the original engine — slower, a softer, "
   "more painterly look. Use 15–25 steps.\n\n"
   "Each mode downloads its own model once (~2–3 GB)."),
 "blend": ("Blend with originals — keeps the in-between frames honest",
   "While an in-between frame is painted, the AI also 'looks at' both of your "
   "paintings and borrows their real brush strokes and shapes, weighted by "
   "how far along the morph is (idea from FreeMorph, ICCV 2025).\n\n"
   "0 = off (more invention, more drift). 0.5–0.7 = coherent, recommended. "
   "1.0 = strongest pull towards the originals.\n\n"
   "Costs about 2–3× more time per frame."),
 "strength": ("Strength — how wild the transition gets",
   "Low (0.2–0.4): stays close to your paintings; gentle cross-fade.\n"
   "Medium (0.5–0.65): balanced — recognisable, with invented shapes.\n"
   "High (0.7–0.85): the dreamy, dissolving look.\n"
   "1.0: every middle frame is an independent invention — expect abrupt "
   "jumps that smoothing cannot hide.\n\n0.7 is a good start."),
 "guidance": ("Guidance — how hard the AI obeys your text prompts",
   "Low (2–5): loose, surprising, more faithful to the images.\n"
   "Medium (7–9): balanced default.\n"
   "High (11–15): forces the prompt; can look over-cooked."),
 "frames": ("Frames — how many pictures the AI actually paints",
   "The SLOW part: each frame is a full AI render, so doubling frames "
   "doubles the wait.\n\n8–16 to test, 24–60 for a finished piece.\n\n"
   "Frames need not control video length — raise Smoothing instead."),
 "steps": ("Steps per frame — how much polish each frame gets",
   "Fast mode: 1–4 only (2 recommended).\n"
   "Classic mode: 15–20 fast and usually fine. 30: good quality. 50+: mostly slower.\n\n"
   "Steps multiply with Frames: 16×100 costs the same as 80×20. Spend the "
   "time on Frames for a smoother video."),
 "interp": ("Smoothing — extra in-between frames, made instantly",
   "The AI paints your Frames; Smoothing blends extra frames between them at "
   "almost no cost, easing softly in and out.\n\n1 = off. 4 = video is 4× "
   "longer and flows.\n\n2–6 is the useful range."),
 "fps": ("FPS — frames shown per second",
   "Video length = total frames ÷ FPS.\n\nLower (8–12): longer, dreamlike.\n"
   "Higher (24–30): smoother but shorter."),
 "seed": ("Seed — the AI's random starting point",
   "Same seed + same settings = exactly the same video, every time.\n\n"
   "Click 🎲 for a fresh roll. Every video's seed is written into its "
   "settings file, so you can always reproduce one you liked."),
 "size": ("Size — the LONGEST edge of the finished video, in pixels",
   "Your paintings are never cropped: the video keeps their shape and the "
   "longest side gets this many pixels (leftover space is black).\n\n"
   "384: fast for testing. 512: sweet spot. 640/768: sharper but much "
   "slower and can crash 8 GB Macs."),
 "pingpong": ("Ping-pong loop",
   "Plays the morph forwards then backwards so it ends where it began and "
   "loops seamlessly. Doubles the length for free."),
 "ramp": ("Start and end on my real paintings",
   "ON (recommended): the video begins as your actual painting A, dissolves "
   "through hallucination, and settles onto your actual painting B.\n\n"
   "OFF: every frame is re-imagined — your originals never appear."),
 "music": ("Music (optional)",
   "Pick a sound file (mp3, m4a, wav, aac, ogg, flac) to use as the "
   "soundtrack. Shorter music repeats; longer music stops with the video."),
 "volume": ("Volume — how loud the music is",
   "0 = silent, 100 = the file's full loudness. 60–80 usually sits nicely "
   "under a video."),
 "fade": ("Fade in / out",
   "Raises the music from silence over the first 5 seconds and lowers it "
   "back over the last 5. On short videos the fades shrink automatically."),
},
"tr": {
 "mode": ("Mod — kareleri hangi yapay zekânın çizeceği",
   "Hızlı (SD-Turbo): bir kareyi 1–4 adımda çizer — birkaç kat daha hızlı. "
   "2 adım kullanın. Bu modda Yönlendirme dikkate alınmaz.\n\n"
   "Klasik (Stable Diffusion 1.5): eski motor — daha yavaş, daha yumuşak ve "
   "resimsi bir görünüm. 15–25 adım kullanın.\n\n"
   "Her mod kendi modelini bir kez indirir (~2–3 GB)."),
 "blend": ("Orijinallerle harmanla — ara kareleri resimlerinize sadık tutar",
   "Bir ara kare çizilirken yapay zekâ iki resminize de 'bakar' ve onların "
   "gerçek fırça izlerini ve biçimlerini, geçişin ne kadar ilerlediğine göre "
   "ödünç alır (fikir FreeMorph'tan, ICCV 2025).\n\n"
   "0 = kapalı (daha çok uydurma, daha çok sapma). 0,5–0,7 = tutarlı, "
   "önerilen. 1,0 = orijinallere en güçlü çekim.\n\n"
   "Kare başına süreyi yaklaşık 2–3 kat artırır."),
 "strength": ("Yoğunluk — geçişin ne kadar serbest olacağı",
   "Düşük (0,2–0,4): resimlerinize yakın kalır; yumuşak bir geçiş.\n"
   "Orta (0,5–0,65): dengeli — tanınabilir, arada yeni biçimler.\n"
   "Yüksek (0,7–0,85): rüya gibi, eriyen görünüm.\n"
   "1,0: ortadaki her kare bağımsız bir üretimdir — yumuşatmanın "
   "gizleyemeyeceği ani sıçramalar olur.\n\n0,7 iyi bir başlangıçtır."),
 "guidance": ("Yönlendirme — yapay zekânın metne ne kadar uyacağı",
   "Düşük (2–5): serbest, şaşırtıcı, görsellere daha sadık.\n"
   "Orta (7–9): dengeli varsayılan.\n"
   "Yüksek (11–15): metni zorlar; aşırı işlenmiş görünebilir."),
 "frames": ("Kare — yapay zekânın gerçekten çizdiği resim sayısı",
   "YAVAŞ olan kısım: her kare tam bir yapay zekâ çizimidir; kareyi iki "
   "katına çıkarmak bekleme süresini de ikiye katlar.\n\nDenemek için 8–16, "
   "bitmiş bir çalışma için 24–60.\n\nVideo süresini uzatmak için kare "
   "yerine Yumuşatma değerini artırın."),
 "steps": ("Kare başına adım — her karenin ne kadar işleneceği",
   "Hızlı mod: yalnızca 1–4 (2 önerilir).\n"
   "Klasik mod: 15–20 hızlı ve genelde yeterli. 30: iyi kalite. 50+: çoğunlukla "
   "sadece daha yavaş.\n\nAdımlar kare sayısıyla çarpılır: 16×100 ile "
   "80×20 aynı süreyi alır. Süreyi kareye ayırmak daha akıcı video verir."),
 "interp": ("Yumuşatma — anında oluşturulan ara kareler",
   "Yapay zekâ karelerinizi çizer; Yumuşatma bunların arasına neredeyse "
   "bedava ara kareler ekler ve geçişleri yumuşatır.\n\n1 = kapalı. "
   "4 = video 4 kat uzun ve akıcı olur.\n\nKullanışlı aralık 2–6."),
 "fps": ("Saniyedeki kare — saniyede gösterilen kare sayısı",
   "Video süresi = toplam kare ÷ saniyedeki kare.\n\nDüşük (8–12): daha "
   "uzun, rüya gibi.\nYüksek (24–30): daha akıcı ama daha kısa."),
 "seed": ("Tohum — yapay zekânın rastgele başlangıç noktası",
   "Aynı tohum + aynı ayarlar = her seferinde tamamen aynı video.\n\n"
   "Yeni bir deneme için 🎲 düğmesine tıklayın. Her videonun tohumu ayar "
   "dosyasına yazılır; beğendiğiniz bir videoyu her zaman yeniden "
   "üretebilirsiniz."),
 "size": ("Boyut — bitmiş videonun EN UZUN kenarı, piksel olarak",
   "Resimleriniz asla kırpılmaz: video onların oranını korur ve en uzun "
   "kenar bu piksel değerini alır (artan alan siyah kalır).\n\n"
   "384: denemeler için hızlı. 512: en verimli değer. 640/768: daha net "
   "ama çok daha yavaş; 8 GB Mac'lerde çökebilir."),
 "pingpong": ("Gidip gelen döngü",
   "Geçişi önce ileri, sonra geri oynatır; video başladığı yerde biter ve "
   "kusursuz döngü oluşturur. Süreyi bedavaya ikiye katlar."),
 "ramp": ("Gerçek resimlerimle başla ve bitir",
   "AÇIK (önerilir): video gerçek A resminizle başlar, ortada hayali "
   "biçimlere dönüşür ve gerçek B resminizde son bulur.\n\n"
   "KAPALI: her kare yeniden yorumlanır — orijinalleriniz hiç görünmez."),
 "music": ("Müzik (isteğe bağlı)",
   "Ses dosyası seçin (mp3, m4a, wav, aac, ogg, flac). Müzik videodan "
   "kısaysa tekrarlanır, uzunsa video bitince durur."),
 "volume": ("Ses düzeyi — müziğin yüksekliği",
   "0 = sessiz, 100 = dosyanın tam sesi. 60–80 genelde videonun altında "
   "hoş durur."),
 "fade": ("Yumuşak giriş / çıkış",
   "Müziği ilk 5 saniyede sessizlikten yükseltir ve son 5 saniyede tekrar "
   "sessizliğe indirir. Kısa videolarda süre otomatik kısalır."),
},
}


def draw_flag_uk(cv, w=30, h=20):
    cv.delete("flag")
    cv.create_rectangle(0, 0, w, h, fill="#012169", outline="", tags="flag")
    cv.create_line(0, 0, w, h, fill="#ffffff", width=5, tags="flag")
    cv.create_line(w, 0, 0, h, fill="#ffffff", width=5, tags="flag")
    cv.create_line(0, 0, w, h, fill="#C8102E", width=2, tags="flag")
    cv.create_line(w, 0, 0, h, fill="#C8102E", width=2, tags="flag")
    cv.create_line(w / 2, 0, w / 2, h, fill="#ffffff", width=7, tags="flag")
    cv.create_line(0, h / 2, w, h / 2, fill="#ffffff", width=7, tags="flag")
    cv.create_line(w / 2, 0, w / 2, h, fill="#C8102E", width=4, tags="flag")
    cv.create_line(0, h / 2, w, h / 2, fill="#C8102E", width=4, tags="flag")


def draw_flag_tr(cv, w=30, h=20):
    cv.delete("flag")
    cv.create_rectangle(0, 0, w, h, fill="#E30A17", outline="", tags="flag")
    r = h * 0.32
    cx, cy = w * 0.38, h / 2
    cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#ffffff",
                   outline="", tags="flag")
    r2 = r * 0.78
    cx2 = cx + r * 0.36
    cv.create_oval(cx2 - r2, cy - r2, cx2 + r2, cy + r2, fill="#E30A17",
                   outline="", tags="flag")
    sx, sy, sr = w * 0.66, h / 2, h * 0.15
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = sr if i % 2 == 0 else sr * 0.42
        pts += [sx + rad * math.cos(ang), sy + rad * math.sin(ang)]
    cv.create_polygon(pts, fill="#ffffff", outline="", tags="flag")


def draw_theme_icon(cv, dark_mode, fg, bg, size=22):
    """Crescent moon when in dark mode, sun when in light mode."""
    cv.delete("ico")
    c = size / 2.0
    if dark_mode:
        cv.create_oval(c - 8, c - 8, c + 8, c + 8, fill=fg, outline="", tags="ico")
        cv.create_oval(c - 3, c - 10, c + 12, c + 6, fill=bg, outline="", tags="ico")
    else:
        cv.create_oval(c - 5, c - 5, c + 5, c + 5, fill=fg, outline="", tags="ico")
        for i in range(8):
            a = i * math.pi / 4
            cv.create_line(c + 7 * math.cos(a), c + 7 * math.sin(a),
                           c + 10 * math.cos(a), c + 10 * math.sin(a),
                           fill=fg, width=2, tags="ico")


class MorphWizard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.lang = "en"
        self.theme = "dark"
        self.title(f"{APP_NAME} — painting → painting")
        # Open at the TOP-LEFT of the screen and never taller than the display,
        # so the navigation buttons are always visible on 13" MacBooks.
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        win_w = min(860, max(sw - 80, 700))
        win_h = min(720, max(sh - 140, 560))
        self.geometry(f"{win_w}x{win_h}+40+40")
        self.minsize(700, 540)

        self.proc = None
        self.log_q = queue.Queue()
        self._thumbs = {}
        self._determinate = False
        self._total = 0
        self._help_pop = None
        self._info_widgets = set()
        self.current_out = ""
        self.stopped = False
        self._frame_history = []
        self._anim_job = None
        self._anim_idx = 0
        self.page_idx = 0
        self._scales = []

        # ---- state ----
        self.path_a = tk.StringVar()
        self.path_b = tk.StringVar()
        self.prompt_a = tk.StringVar(value="abstract painting, flowing organic forms, rich luminous texture")
        self.prompt_b = tk.StringVar(value="abstract painting, flowing organic forms, rich luminous texture")
        self.strength = tk.DoubleVar(value=DEFAULTS["strength"])
        self.guidance = tk.DoubleVar(value=DEFAULTS["guidance"])
        self.frames = tk.IntVar(value=DEFAULTS["frames"])
        self.steps = tk.IntVar(value=DEFAULTS["steps"])
        self.interp = tk.IntVar(value=DEFAULTS["interp"])
        self.fps = tk.IntVar(value=DEFAULTS["fps"])
        self.seed = tk.IntVar(value=DEFAULTS["seed"])
        self.size = tk.StringVar(value=DEFAULTS["size"])
        self.pingpong = tk.BooleanVar(value=DEFAULTS["pingpong"])
        self.ramp = tk.BooleanVar(value=DEFAULTS["ramp"])
        self.audio_path = tk.StringVar()
        self.volume = tk.IntVar(value=DEFAULTS["volume"])
        self.fade = tk.BooleanVar(value=DEFAULTS["fade"])
        self.out_dir = tk.StringVar(value=DEFAULT_OUT_DIR)
        self.model = tk.StringVar(value=DEFAULT_MODEL)
        self.blend = tk.DoubleVar(value=DEFAULTS["blend"])
        self.show_log = tk.BooleanVar(value=False)

        self.VARMAP = {"blend": self.blend,
                       "strength": self.strength, "guidance": self.guidance,
                       "frames": self.frames, "steps": self.steps,
                       "interp": self.interp, "fps": self.fps,
                       "seed": self.seed, "size": self.size,
                       "pingpong": self.pingpong, "ramp": self.ramp,
                       "volume": self.volume, "fade": self.fade}

        for v in (self.frames, self.interp, self.fps, self.steps,
                  self.pingpong, self.size, self.model, self.blend):
            v.trace_add("write", lambda *_: self._update_estimate())

        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        self._build_shell()
        self._apply_theme()
        self._load_default_assets()
        self.bind_all("<Button-1>", self._maybe_close_help, add="+")
        # developer aid for screenshots/tests: MORPH_START_PAGE=1 opens settings
        _sp = os.getenv("MORPH_START_PAGE", "")
        if _sp.isdigit() and 0 <= int(_sp) <= 2:
            self.after(400, lambda: self._show_page(int(_sp)))

    # ================================================================ i18n
    def t(self, key, **kw):
        s = S[self.lang].get(key, S["en"].get(key, key))
        return s.format(**kw) if kw else s

    @property
    def C(self):
        return PALETTE[self.theme]

    # ================================================================ shell
    def _build_shell(self):
        self.head = ttk.Frame(self)
        self.head.pack(fill="x", padx=12, pady=(10, 0))
        self.logo_cv = tk.Canvas(self.head, width=28, height=28,
                                 highlightthickness=0)
        self.logo_cv.pack(side="left", padx=(0, 8))
        draw_logo(self.logo_cv, 14, 14, 13)
        ttk.Label(self.head, text=APP_NAME, font=("", 16, "bold")).pack(side="left")

        self.btn_about = ttk.Button(self.head, text=self.t("about"),
                                    command=self._about, width=8)
        self.btn_about.pack(side="right", padx=2)
        self.btn_help = ttk.Button(self.head, text=self.t("help"),
                                   command=self._help_window, width=8)
        self.btn_help.pack(side="right", padx=(2, 10))

        # theme icon (sun / crescent moon)
        self.theme_cv = tk.Canvas(self.head, width=24, height=24,
                                  highlightthickness=0, cursor="hand2")
        self.theme_cv.pack(side="right", padx=(6, 4))
        self.theme_cv.bind("<Button-1>", lambda _e: self._toggle_theme())

        # language: two flags, the active one framed
        flags = ttk.Frame(self.head)
        flags.pack(side="right", padx=4)
        self.flag_en = tk.Canvas(flags, width=34, height=24,
                                 highlightthickness=0, cursor="hand2")
        self.flag_en.pack(side="left", padx=2)
        self.flag_en.bind("<Button-1>", lambda _e: self._set_lang("en"))
        self.flag_tr = tk.Canvas(flags, width=34, height=24,
                                 highlightthickness=0, cursor="hand2")
        self.flag_tr.pack(side="left", padx=2)
        self.flag_tr.bind("<Button-1>", lambda _e: self._set_lang("tr"))

        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True)

        self.nav = ttk.Frame(self)
        self.nav.pack(fill="x", padx=12, pady=8)
        self.btn_back = ttk.Button(self.nav, text=self.t("back"), command=self._back)
        self.btn_back.pack(side="left")
        self.step_lbl = ttk.Label(self.nav, text="")
        self.step_lbl.pack(side="left", expand=True)
        self.btn_next = ttk.Button(self.nav, text=self.t("next"), command=self._next)
        self.btn_next.pack(side="right")

        self._build_pages()

    def _build_pages(self):
        self._info_widgets = set()
        self._scales = []
        self.pages = [self._page_images(), self._page_params(), self._page_run()]
        self._show_page(self.page_idx)
        self._update_estimate()

    def _rebuild(self):
        if self._running():
            messagebox.showinfo(self.t("err_busy_t"), self.t("err_busy_b"))
            return False
        self._stop_anim()
        for p in getattr(self, "pages", []):
            p.destroy()
        self.btn_about.configure(text=self.t("about"))
        self.btn_help.configure(text=self.t("help"))
        self.btn_back.configure(text=self.t("back"))
        self._build_pages()
        self._apply_theme()
        return True

    def _draw_icons(self):
        c = self.C
        gold = "#e0a516"
        for cv, drawer, lang in ((self.flag_en, draw_flag_uk, "en"),
                                 (self.flag_tr, draw_flag_tr, "tr")):
            cv.configure(bg=c["bg"])
            cv.delete("all")
            drawer(cv, 30, 20)
            cv.move("flag", 2, 2)
            active = (self.lang == lang)
            cv.create_rectangle(1, 1, 33, 23, outline=(gold if active else c["bg"]),
                                width=2)
        self.theme_cv.configure(bg=c["bg"])
        draw_theme_icon(self.theme_cv, self.theme == "dark", c["fg"], c["bg"], 24)

    def _set_lang(self, lang):
        if lang == self.lang:
            return
        old = self.lang
        self.lang = lang
        if not self._rebuild():
            self.lang = old
            return
        self._draw_icons()

    def _toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        self._apply_theme()

    def _apply_theme(self):
        c = self.C
        self.configure(bg=c["bg"])
        st = self.style
        st.configure(".", background=c["bg"], foreground=c["fg"],
                     fieldbackground=c["field"], bordercolor=c["border"],
                     lightcolor=c["card"], darkcolor=c["bg"])
        st.configure("TFrame", background=c["bg"])
        st.configure("TLabel", background=c["bg"], foreground=c["fg"])
        st.configure("TLabelframe", background=c["bg"], foreground=c["fg"],
                     bordercolor=c["border"])
        st.configure("TLabelframe.Label", background=c["bg"], foreground=c["sub"])
        st.configure("TButton", background=c["btn"], foreground=c["fg"],
                     bordercolor=c["border"], focuscolor=c["accent"])
        st.map("TButton", background=[("active", c["accent"]),
                                      ("disabled", c["bg"])],
               foreground=[("active", "#ffffff"), ("disabled", c["sub"])])
        st.configure("TCheckbutton", background=c["bg"], foreground=c["fg"])
        st.map("TCheckbutton", background=[("active", c["bg"])],
               indicatorcolor=[("selected", c["accent"])])
        st.configure("TEntry", fieldbackground=c["field"], foreground=c["fg"],
                     insertcolor=c["fg"], bordercolor=c["border"])
        st.configure("TSpinbox", fieldbackground=c["field"], foreground=c["fg"],
                     background=c["btn"], arrowcolor=c["fg"],
                     bordercolor=c["border"])
        st.configure("TCombobox", fieldbackground=c["field"], foreground=c["fg"],
                     background=c["btn"], arrowcolor=c["fg"])
        st.map("TCombobox", fieldbackground=[("readonly", c["field"])],
               foreground=[("readonly", c["fg"])])
        st.configure("TScale", background=c["bg"], troughcolor=c["field"])
        st.configure("Horizontal.TProgressbar", background=c["accent"],
                     troughcolor=c["field"], bordercolor=c["border"],
                     lightcolor=c["accent"], darkcolor=c["accent"])
        st.configure("TScrollbar", background=c["btn"], troughcolor=c["bg"],
                     arrowcolor=c["fg"])

        for cv in (self.logo_cv,):
            cv.configure(bg=c["bg"])
        _icon_cvs = {self.logo_cv, getattr(self, "flag_en", None),
                     getattr(self, "flag_tr", None), getattr(self, "theme_cv", None)}
        for w in self._iter_tk_widgets(self):
            try:
                if isinstance(w, tk.Canvas):
                    if w not in _icon_cvs:
                        w.configure(bg=c["bg"])
                elif isinstance(w, tk.Label):
                    w.configure(bg=c["bg"],
                                fg=(c["accent"] if w.cget("text") == "ⓘ" else c["fg"]))
            except Exception:
                pass
        for s, _val in getattr(self, "_scales", []):
            try:
                s.configure(bg=c["accent"], fg=c["fg"], troughcolor=c["field"],
                            activebackground=c["sel"], highlightbackground=c["bg"])
            except Exception:
                pass
        if hasattr(self, "log"):
            self.log.configure(bg=c["logbg"], fg=c["logfg"], insertbackground=c["logfg"])
        self._draw_icons()

    def _iter_tk_widgets(self, parent):
        for w in parent.winfo_children():
            yield w
            for sub in self._iter_tk_widgets(w):
                yield sub

    # ================================================================ defaults
    def _load_default_assets(self):
        for base, var, key in (("EceArtStart", self.path_a, "a"),
                               ("EceArtEnd", self.path_b, "b")):
            for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
                p = os.path.join(HERE, base + ext)
                if os.path.isfile(p):
                    var.set(p)
                    self._show_thumb(p, key, 72)
                    break
        if not self.audio_path.get():
            cands = []
            try:
                for fn in sorted(os.listdir(HERE)):
                    if fn.lower().endswith(AUDIO_EXTS):
                        cands.append(os.path.join(HERE, fn))
            except OSError:
                pass
            pref = [c for c in cands if os.path.basename(c).startswith("EceArt")]
            pick = pref or cands
            if pick:
                self.audio_path.set(pick[0])

    def _apply_defaults(self):
        self.model.set(DEFAULT_MODEL)
        for k, v in DEFAULTS.items():
            self.VARMAP[k].set(v)
        self.prompt_a.set("abstract painting, flowing organic forms, rich luminous texture")
        self.prompt_b.set("abstract painting, flowing organic forms, rich luminous texture")
        self.path_a.set("")
        self.path_b.set("")
        self.audio_path.set("")
        for key in ("a", "b"):
            lbl = getattr(self, f"thumb_{key}", None)
            if lbl is not None:
                lbl.configure(image="")
        self._load_default_assets()

    # ================================================================ dialogs
    def _styled_confirm(self, title, heading, items, ok_text, cancel_text):
        c = self.C
        d = tk.Toplevel(self)
        d.title(title)
        d.configure(bg=c["card"])
        d.resizable(False, False)
        d.transient(self)
        d.grab_set()
        frm = tk.Frame(d, bg=c["card"], padx=24, pady=16)
        frm.pack(fill="both", expand=True)

        cv = tk.Canvas(frm, width=56, height=56, bg=c["card"],
                       highlightthickness=0)
        cv.pack(pady=(2, 8))
        draw_logo(cv, 28, 28, 26)

        tk.Label(frm, text=heading, font=("", 16, "bold"), bg=c["card"],
                 fg=c["fg"], wraplength=380).pack(pady=(0, 10))
        fonts = {"body": ("", 12), "bold": ("", 12, "bold"),
                 "italic": ("", 11, "italic"), "small": ("", 10)}
        cols = {"body": c["fg"], "bold": c["fg"], "italic": c["sub"],
                "small": c["sub"]}
        for style, text in items:
            if not text:
                tk.Frame(frm, bg=c["card"], height=6).pack()
                continue
            tk.Label(frm, text=text, font=fonts[style], bg=c["card"],
                     fg=cols[style], justify="left",
                     wraplength=380).pack(anchor="w", pady=2)

        res = {"ok": False}
        btns = tk.Frame(frm, bg=c["card"])
        btns.pack(fill="x", pady=(16, 2))

        def _ok():
            res["ok"] = True
            d.destroy()

        ttk.Button(btns, text=cancel_text, command=d.destroy).pack(
            side="left", expand=True, padx=6)
        ttk.Button(btns, text=ok_text, command=_ok).pack(
            side="right", expand=True, padx=6)

        d.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - d.winfo_width()) // 2
        y = self.winfo_y() + (self.winfo_height() - d.winfo_height()) // 3
        d.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        d.wait_window()
        return res["ok"]

    # ================================================================ ⓘ popups
    def _info(self, parent, key):
        b = tk.Label(parent, text="ⓘ", fg=self.C["accent"], bg=self.C["bg"],
                     cursor="hand2", font=("", 13, "bold"))
        b.bind("<Button-1>", lambda e, k=key: self._open_help(e, k))
        self._info_widgets.add(str(b))
        return b

    def _open_help(self, event, key):
        self._close_help()
        c = self.C
        title, body = HELP[self.lang][key]
        pop = tk.Toplevel(self)
        pop.overrideredirect(True)
        pop.attributes("-topmost", True)
        frm = tk.Frame(pop, bg=c["card"], bd=1, relief="solid",
                       highlightbackground=c["border"])
        frm.pack(fill="both", expand=True)
        tk.Label(frm, text=title, bg=c["card"], fg=c["accent"],
                 font=("", 13, "bold"), justify="left", anchor="w",
                 wraplength=380).pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(frm, text=body, bg=c["card"], fg=c["fg"], justify="left",
                 anchor="w", wraplength=380).pack(fill="x", padx=14, pady=2)
        btns = tk.Frame(frm, bg=c["card"])
        btns.pack(fill="x", padx=14, pady=(8, 12))
        if key in DEFAULTS:
            ttk.Button(btns, text=self.t("setdefault", v=DEFAULTS[key]),
                       command=lambda k=key: self._set_default(k)).pack(side="left")
        ttk.Button(btns, text=self.t("ok"), command=self._close_help).pack(side="right")
        x = min(event.x_root + 12, self.winfo_screenwidth() - 430)
        y = min(event.y_root + 12, self.winfo_screenheight() - 320)
        pop.geometry(f"+{x}+{y}")
        self._help_pop = pop

    def _set_default(self, key):
        self.VARMAP[key].set(DEFAULTS[key])
        self._close_help()

    def _close_help(self):
        if self._help_pop is not None:
            try:
                self._help_pop.destroy()
            except Exception:
                pass
            self._help_pop = None

    def _maybe_close_help(self, event):
        if self._help_pop is None:
            return
        try:
            if str(event.widget) in self._info_widgets:
                return
            if event.widget.winfo_toplevel() is not self._help_pop:
                self._close_help()
        except Exception:
            self._close_help()

    # ================================================================ About/Help
    def _about(self):
        w = tk.Toplevel(self)
        w.title(f"{self.t('about')} {APP_NAME}")
        w.resizable(False, False)
        # Float above the main window instead of replacing it — the app stays
        # visible behind, and closing this returns focus without minimising.
        w.transient(self)
        w.geometry("470x430+%d+%d" % (self.winfo_x() + 120, self.winfo_y() + 70))
        bg = "#14141c"
        frm = tk.Frame(w, bg=bg)
        frm.pack(fill="both", expand=True)

        cv = tk.Canvas(frm, width=78, height=78, bg=bg, highlightthickness=0)
        cv.pack(pady=(20, 4))
        draw_logo(cv, 39, 39, 35)

        tk.Label(frm, text=APP_NAME, font=("", 22, "bold"),
                 fg="#ffffff", bg=bg).pack()
        tk.Label(frm, text=self.t("subtitle"), fg="#9aa0b4", bg=bg).pack(pady=(0, 12))

        link = tk.Label(frm, text=f"{AUTHOR} · {APP_YEAR}",
                        font=("", 14, "bold"), fg="#7f9cf5", bg=bg, cursor="hand2")
        link.pack()
        link.bind("<Button-1>", lambda _e: webbrowser.open(LINKEDIN))

        def _badge(kind, label, url):
            row = tk.Frame(frm, bg=bg, cursor="hand2")
            row.pack(pady=3)
            cv2 = tk.Canvas(row, width=22, height=22, bg=bg, highlightthickness=0)
            cv2.pack(side="left", padx=(0, 8))
            if kind == "in":
                cv2.create_rectangle(1, 1, 21, 21, fill="#0A66C2", outline="")
                cv2.create_text(11, 12, text="in", fill="#ffffff", font=("", 11, "bold"))
            else:
                cv2.create_oval(1, 1, 21, 21, fill="#f0f6fc", outline="")
                cv2.create_polygon(6, 8, 8, 4, 10, 8, fill="#24292e", outline="")
                cv2.create_polygon(12, 8, 14, 4, 16, 8, fill="#24292e", outline="")
                cv2.create_oval(5, 7, 17, 17, fill="#24292e", outline="")
                cv2.create_oval(8, 10, 10, 12, fill="#f0f6fc", outline="")
                cv2.create_oval(12, 10, 14, 12, fill="#f0f6fc", outline="")
            t = tk.Label(row, text=label, fg="#7f9cf5", bg=bg,
                         font=("", 10, "underline"))
            t.pack(side="left")
            for wd in (row, cv2, t):
                wd.bind("<Button-1>", lambda _e, u=url: webbrowser.open(u))

        _badge("in", "linkedin.com/in/hakanyasli", LINKEDIN)
        _badge("gh", "github.com/hakanyasli", GITHUB)

        tk.Label(frm, text=self.t("credits"), fg="#5c6378", bg=bg,
                 justify="center").pack(pady=(12, 0))
        tk.Button(frm, text=self.t("close"), command=w.destroy).pack(pady=12)
        w.lift()
        w.focus_force()

    def _help_window(self):
        c = self.C
        w = tk.Toplevel(self)
        w.title(f"{APP_NAME} — {self.t('help')}")
        w.transient(self)
        w.geometry("660x580+%d+%d" % (self.winfo_x() + 150, self.winfo_y() + 50))
        w.configure(bg=c["card"])
        txt = tk.Text(w, wrap="word", padx=20, pady=16, bg=c["card"],
                      fg=c["fg"], relief="flat", insertbackground=c["fg"])
        sb = ttk.Scrollbar(w, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        txt.tag_configure("h1", font=("", 20, "bold"), foreground=c["fg"], spacing3=10)
        txt.tag_configure("h2", font=("", 15, "bold"), foreground=c["accent"],
                          spacing1=16, spacing3=5)
        txt.tag_configure("bold", font=("", 13, "bold"), foreground=c["fg"], spacing1=9)
        txt.tag_configure("body", font=("", 12), foreground=c["fg"], spacing3=4)

        txt.insert("end", f"{APP_NAME} — {self.t('help')}\n", "h1")
        txt.insert("end", self.t("subtitle") + "\n", "body")
        for key in ("strength", "guidance", "frames", "steps", "interp", "fps",
                    "seed", "size", "ramp", "pingpong", "music", "volume", "fade"):
            title, body = HELP[self.lang][key]
            txt.insert("end", title + "\n", "h2")
            txt.insert("end", body + "\n", "body")
        txt.configure(state="disabled")
        w.lift()
        w.focus_force()
    def _out_frames(self):
        n = max(self.frames.get(), 1)
        i = min(max(self.interp.get(), 1), 8)
        total = (n - 1) * i + 1 if (i > 1 and n > 1) else n
        if self.pingpong.get() and total > 2:
            total = total * 2 - 2
        return total

    def _ai_frames(self):
        """Frames the engine paints: the evenly spaced ones + refinement."""
        n = max(self.frames.get(), 1)
        return n + (int(round(n * REFINE)) if n >= 3 else 0)

    def _update_estimate(self, *_):
        if not hasattr(self, "est"):
            return
        try:
            total = self._out_frames()
            fps = max(self.fps.get(), 1)
            px = int(self.size.get())
            # seconds per UNet step at 512 px on an M-series Mac (measured);
            # blending runs painting A and B alongside each frame (3× batch)
            turbo = self.model.get() == "turbo"
            steps = min(self.steps.get(), 4) if turbo else self.steps.get()
            per = SEC_PER_STEP["turbo" if turbo else "classic"]
            mult = BLEND_COST if self.blend.get() > 0 else 1.0
            ai = self._ai_frames()
            work = ai * steps * self.strength.get() ** (0 if turbo else 1) \
                * per * mult * (px / 512.0) ** 2 + ai * 0.35
            eta = f"{work:.0f} s" if work < 90 else f"~{work / 60:.0f} min"
            mb = total * (px * px * 3) / 1024 / 1024 * 0.06
            self.est.configure(text=self.t(
                "est", secs=f"{total / fps:.1f}", total=total, px=px,
                mb=f"{mb:.1f}", eta=eta, f=ai, s=steps))
        except Exception:
            pass

    # ================================================================ paging
    def _show_page(self, idx):
        for p in self.pages:
            p.pack_forget()
        self.page_idx = idx
        self.pages[idx].pack(fill="both", expand=True, padx=12, pady=6)
        self.step_lbl.configure(text=self.t(["p1", "p2", "p3"][idx]), anchor="center")
        self.btn_back.configure(state=("disabled" if idx == 0 else "normal"))
        self.btn_next.configure(
            text=self.t("reset") if idx == 2 else self.t("next"), state="normal")
        if idx == 2:
            self._refresh_summary()

    def _next(self):
        if self.page_idx == 2:
            self._confirm_reset()
            return
        if self.page_idx == 0 and not self._validate_images():
            return
        self._show_page(self.page_idx + 1)

    def _back(self):
        if self._running() and not self._confirm_stop():
            return
        self._show_page(max(self.page_idx - 1, 0))

    def _validate_images(self):
        for p, name in [(self.path_a.get(), self.t("painting_a")),
                        (self.path_b.get(), self.t("painting_b"))]:
            if not p or not os.path.isfile(p):
                messagebox.showerror(self.t("err_missing_t"),
                                     self.t("err_missing_b", n=name))
                return False
        return True

    # ================================================================ stop/reset
    def _running(self):
        return self.proc is not None and self.proc.poll() is None

    def _confirm_stop(self):
        ok = self._styled_confirm(
            self.t("dlg_stop_t"), self.t("dlg_stop_h"),
            [("body", self.t("dlg_stop_1")),
             ("body", self.t("dlg_stop_2")),
             ("italic", self.t("dlg_stop_3")),
             ("small", ""),
             ("bold", self.t("dlg_stop_keep")),
             ("bold", self.t("dlg_stop_save"))],
            self.t("btn_stop"), self.t("btn_cancel"))
        if ok:
            self._do_stop()
        return bool(ok)

    def _do_stop(self):
        if self._running():
            self.stopped = True
            self.proc.terminate()
            self._set_status(self.t("st_stopping"), self.t("st_stopping_sub"))

    def _confirm_reset(self):
        ok = self._styled_confirm(
            self.t("dlg_reset_t"), self.t("dlg_reset_h"),
            [("body", self.t("dlg_reset_1")),
             ("bold", self.t("dlg_reset_2")),
             ("bold", self.t("dlg_reset_3")),
             ("bold", self.t("dlg_reset_4")),
             ("body", self.t("dlg_reset_5")),
             ("small", ""),
             ("italic", self.t("dlg_reset_6"))],
            self.t("btn_startover"), self.t("btn_cancel"))
        if not ok:
            return
        if self._running():
            self.stopped = True
            self.proc.terminate()
        self._stop_anim()
        self._frame_history = []
        self.live_lbl.configure(image="")
        self.live_cap.configure(text="")
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0, maximum=100)
        self._set_status(self.t("ready"), "")
        self.btn_open.configure(state="disabled")
        self._log_clear()
        self._apply_defaults()
        self._show_page(0)

    # ================================================================ page 1
    def _page_images(self):
        f = ttk.Frame(self.container)
        box = ttk.LabelFrame(f, text=self.t("paintings"))
        box.pack(fill="x", pady=4)
        self._image_row(box, 0, self.t("painting_a"), self.path_a, "a")
        self._image_row(box, 1, self.t("painting_b"), self.path_b, "b")

        pr = ttk.LabelFrame(f, text=self.t("prompts"))
        pr.pack(fill="x", pady=10)
        for r, (lbl, var) in enumerate([(self.t("prompt_a"), self.prompt_a),
                                        (self.t("prompt_b"), self.prompt_b)]):
            ttk.Label(pr, text=lbl).grid(row=r, column=0, sticky="w", padx=10, pady=5)
            ttk.Entry(pr, textvariable=var).grid(row=r, column=1, sticky="we", padx=10, pady=5)
        pr.columnconfigure(1, weight=1)
        return f

    def _image_row(self, parent, row, label, var, key):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=7)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="we", padx=10, pady=7)
        ttk.Button(parent, text=self.t("browse"),
                   command=lambda: self._pick_image(var, key)).grid(row=row, column=2, padx=10, pady=7)
        thumb = ttk.Label(parent)
        thumb.grid(row=row, column=3, padx=10, pady=7)
        setattr(self, f"thumb_{key}", thumb)
        if var.get():
            self._show_thumb(var.get(), key, 72)
        parent.columnconfigure(1, weight=1)

    def _pick_image(self, var, key):
        p = filedialog.askopenfilename(
            title=self.t("pick_img"),
            filetypes=[(self.t("images_ft"), "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                       (self.t("allfiles"), "*.*")])
        if p:
            var.set(p)
            self._show_thumb(p, key, 72)

    def _show_thumb(self, path, key, px):
        if not HAVE_PIL or not path or not os.path.isfile(path):
            return None
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((px, px))
            ph = ImageTk.PhotoImage(im)
            self._thumbs[key] = ph
            lbl = getattr(self, f"thumb_{key}", None)
            if lbl is not None:
                lbl.configure(image=ph)
            return ph
        except Exception:
            return None

    # ================================================================ page 2
    def _page_params(self):
        f = ttk.Frame(self.container)

        # ---- AI engine: mode + attention blending ----
        eng = ttk.LabelFrame(f, text=self.t("engine"))
        eng.pack(fill="x", pady=4)
        labels = [self.t("mode_" + k) for k in MODE_KEYS]
        self.mode_label = tk.StringVar(
            value=self.t("mode_" + (self.model.get() if self.model.get() in MODE_KEYS
                                    else DEFAULT_MODEL)))
        ttk.Label(eng, text=self.t("mode")).grid(row=0, column=0, sticky="w", padx=(12, 6), pady=5)
        cb = ttk.Combobox(eng, textvariable=self.mode_label, values=labels,
                          state="readonly", width=34)
        cb.grid(row=0, column=1, columnspan=5, sticky="w", padx=6, pady=5)
        cb.bind("<<ComboboxSelected>>", self._on_mode)
        self._info(eng, "mode").grid(row=0, column=6, sticky="w", padx=(6, 12))
        self._slider_row(eng, 1, self.t("blend"), self.blend, 0.0, 1.0, "blend")
        for col, ms in ((0, 170), (1, 100), (2, 30), (3, 70), (4, 170), (5, 100), (6, 30)):
            eng.columnconfigure(col, minsize=ms)

        par = ttk.LabelFrame(f, text=self.t("settings"))
        par.pack(fill="x", pady=4)

        # 7-column grid: 0 label | 1 field | 2 ⓘ | 3 GAP | 4 label | 5 field | 6 ⓘ
        self._slider_row(par, 0, self.t("strength"), self.strength, 0.0, 1.0, "strength")
        self._slider_row(par, 1, self.t("guidance"), self.guidance, 1.0, 15.0, "guidance")

        spins = [(self.t("frames"), self.frames, 4, 600, "frames"),
                 (self.t("steps"), self.steps, 1, 100, "steps"),
                 (self.t("interp"), self.interp, 1, 8, "interp"),
                 (self.t("fps"), self.fps, 6, 60, "fps")]
        for i, (lbl, var, lo, hi, key) in enumerate(spins):
            r = 2 + i // 2
            c = 0 if i % 2 == 0 else 4
            ttk.Label(par, text=lbl).grid(row=r, column=c, sticky="w", padx=(12, 6), pady=5)
            ttk.Spinbox(par, from_=lo, to=hi, textvariable=var, width=7).grid(
                row=r, column=c + 1, sticky="w", padx=6, pady=5)
            self._info(par, key).grid(row=r, column=c + 2, sticky="w", padx=(6, 12))

        ttk.Label(par, text=self.t("seed")).grid(row=4, column=0, sticky="w", padx=(12, 6), pady=5)
        seedbox = ttk.Frame(par)
        seedbox.grid(row=4, column=1, sticky="w", padx=6, pady=5)
        ttk.Spinbox(seedbox, from_=0, to=999999, textvariable=self.seed, width=7).pack(side="left")
        dice = tk.Label(seedbox, text="🎲", cursor="hand2", font=("", 15))
        dice.pack(side="left", padx=(8, 0))
        dice.bind("<Button-1>", lambda _e: self.seed.set(random.randint(0, 999999)))
        self._info(par, "seed").grid(row=4, column=2, sticky="w", padx=(6, 12))

        ttk.Label(par, text=self.t("size")).grid(row=4, column=4, sticky="w", padx=(12, 6), pady=5)
        ttk.Combobox(par, textvariable=self.size, values=["384", "512", "640", "768"],
                     width=6, state="readonly").grid(row=4, column=5, sticky="w", padx=6, pady=5)
        self._info(par, "size").grid(row=4, column=6, sticky="w", padx=(6, 12))

        ttk.Checkbutton(par, text=self.t("ramp"), variable=self.ramp).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 8))
        self._info(par, "ramp").grid(row=5, column=2, sticky="w", padx=(6, 12))
        ttk.Checkbutton(par, text=self.t("pingpong"), variable=self.pingpong).grid(
            row=5, column=4, columnspan=2, sticky="w", padx=12, pady=(10, 8))
        self._info(par, "pingpong").grid(row=5, column=6, sticky="w", padx=(6, 12))

        par.columnconfigure(0, minsize=170)
        par.columnconfigure(1, minsize=100)
        par.columnconfigure(2, minsize=30)
        par.columnconfigure(3, minsize=70)     # the gap between the two columns
        par.columnconfigure(4, minsize=170)
        par.columnconfigure(5, minsize=100)
        par.columnconfigure(6, minsize=30)

        # ---- music ----
        mus = ttk.LabelFrame(f, text=self.t("music"))
        mus.pack(fill="x", pady=8)
        ttk.Label(mus, text=self.t("soundfile")).grid(row=0, column=0, sticky="w", padx=(12, 6), pady=5)
        ttk.Entry(mus, textvariable=self.audio_path).grid(row=0, column=1, sticky="we", padx=6, pady=5)
        ttk.Button(mus, text=self.t("browse"), command=self._pick_audio).grid(row=0, column=2, padx=6, pady=5)
        ttk.Button(mus, text="✕", width=2,
                   command=lambda: self.audio_path.set("")).grid(row=0, column=3, padx=(0, 6))
        self._info(mus, "music").grid(row=0, column=4, sticky="w", padx=(6, 12))

        ttk.Label(mus, text=self.t("volume")).grid(row=1, column=0, sticky="w", padx=(12, 6), pady=5)
        volbox = ttk.Frame(mus)
        volbox.grid(row=1, column=1, sticky="w", padx=6, pady=5)
        ttk.Spinbox(volbox, from_=0, to=100, textvariable=self.volume, width=6).pack(side="left")
        self._info(volbox, "volume").pack(side="left", padx=(8, 0))
        fadebox = ttk.Frame(mus)
        fadebox.grid(row=1, column=2, columnspan=2, sticky="w", padx=6, pady=5)
        ttk.Checkbutton(fadebox, text=self.t("fade"), variable=self.fade).pack(side="left")
        self._info(fadebox, "fade").pack(side="left", padx=(8, 0))
        mus.columnconfigure(1, weight=1)

        est = ttk.LabelFrame(f, text=self.t("whatyouget"))
        est.pack(fill="x", pady=8)
        self.est = ttk.Label(est, text="", justify="left", font=("", 12))
        self.est.pack(anchor="w", padx=12, pady=10)

        out = ttk.LabelFrame(f, text=self.t("savedhere"))
        out.pack(fill="x", pady=4)
        ttk.Label(out, text=self.t("folder")).grid(row=0, column=0, sticky="w", padx=10, pady=5)
        ttk.Entry(out, textvariable=self.out_dir).grid(row=0, column=1, sticky="we", padx=10, pady=5)
        ttk.Button(out, text=self.t("change"), command=self._pick_out_dir).grid(row=0, column=2, padx=10, pady=5)
        out.columnconfigure(1, weight=1)
        return f

    def _on_mode(self, _e=None):
        lab = self.mode_label.get()
        for k in MODE_KEYS:
            if lab == self.t("mode_" + k):
                if k != self.model.get():
                    self.model.set(k)
                    self.steps.set(MODE_STEPS[k])
                break

    def _slider_row(self, parent, row, label, var, lo, hi, key):
        c = self.C
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(12, 6), pady=5)
        val = ttk.Label(parent, text=f"{var.get():.2f}", width=6, anchor="e")
        val.grid(row=row, column=5, sticky="w", padx=6)
        # classic tk.Scale: the knob colour is fully controllable, so it stays
        # visible in both light and dark themes (ttk.Scale is not).
        s = tk.Scale(parent, from_=lo, to=hi, orient="horizontal",
                     resolution=0.01, showvalue=0,
                     variable=var, bg=c["bg"], fg=c["fg"],
                     troughcolor=c["field"], activebackground=c["accent"],
                     highlightthickness=0, bd=1, relief="raised",
                     sliderrelief="raised", sliderlength=22, width=14,
                     command=lambda _v, v=var, l=val: l.config(text=f"{float(v.get()):.2f}"))
        s.configure(background=c["accent"])
        s.grid(row=row, column=1, columnspan=4, sticky="we", padx=6, pady=5)
        self._scales.append((s, val))
        self._info(parent, key).grid(row=row, column=6, sticky="w", padx=(6, 12))

    def _pick_audio(self):
        p = filedialog.askopenfilename(
            title=self.t("pick_audio"),
            filetypes=[(self.t("audio_ft"), " ".join("*" + e for e in AUDIO_EXTS)),
                       (self.t("allfiles"), "*.*")])
        if p:
            self.audio_path.set(p)

    def _pick_out_dir(self):
        p = filedialog.askdirectory(title=self.t("pick_dir"),
                                    initialdir=self.out_dir.get() or DEFAULT_OUT_DIR)
        if p:
            self.out_dir.set(p)

    # ================================================================ page 3
    def _page_run(self):
        f = ttk.Frame(self.container)

        top = ttk.Frame(f)
        top.pack(fill="x", pady=4)
        self.sum_thumb_a = ttk.Label(top)
        self.sum_thumb_a.pack(side="left", padx=4)
        ttk.Label(top, text="→", font=("", 16)).pack(side="left", padx=4)
        self.sum_thumb_b = ttk.Label(top)
        self.sum_thumb_b.pack(side="left", padx=4)
        self.summary = ttk.Label(top, text="", justify="left")
        self.summary.pack(side="left", padx=14)

        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=8)
        self.btn_go = ttk.Button(bar, text=self.t("make"), command=self._start)
        self.btn_go.pack(side="left", padx=4)
        self.btn_cancel = ttk.Button(bar, text=self.t("stop"), command=self._cancel,
                                     state="disabled")
        self.btn_cancel.pack(side="left", padx=4)
        self.btn_open = ttk.Button(bar, text=self.t("play"), command=self._open_out,
                                   state="disabled")
        self.btn_open.pack(side="left", padx=4)

        self.progress = ttk.Progressbar(f, mode="determinate")
        self.progress.pack(fill="x", padx=4, pady=6)

        self.status = ttk.Label(f, text=self.t("ready"), font=("", 14))
        self.status.pack(anchor="w", padx=6, pady=(2, 0))
        self.substatus = ttk.Label(f, text="", foreground=self.C["sub"])
        self.substatus.pack(anchor="w", padx=6, pady=(0, 8))

        ttk.Checkbutton(f, text=self.t("showlog"), variable=self.show_log,
                        command=self._toggle_log).pack(anchor="w", padx=6)

        # bottom area: preview (centred) OR technical log — never both
        self.bottom = ttk.Frame(f)
        self.bottom.pack(fill="both", expand=True, pady=6)

        self.previewf = ttk.Frame(self.bottom)
        inner = ttk.Frame(self.previewf)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        self.live_lbl = ttk.Label(inner)
        self.live_lbl.pack()
        self.live_cap = ttk.Label(inner, text="", foreground=self.C["sub"],
                                  font=("", 10))
        self.live_cap.pack(pady=(6, 0))

        self.logf = ttk.Frame(self.bottom)
        self.log = tk.Text(self.logf, wrap="word", state="disabled",
                           bg=self.C["logbg"], fg=self.C["logfg"],
                           insertbackground=self.C["logfg"], relief="flat")
        self.log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(self.logf, command=self.log.yview)
        sb.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=sb.set)

        self._toggle_log()
        return f

    def _toggle_log(self):
        if self.show_log.get():
            self.previewf.pack_forget()
            self.logf.pack(fill="both", expand=True)
        else:
            self.logf.pack_forget()
            self.previewf.pack(fill="both", expand=True)

    def _refresh_summary(self):
        pa = self._show_thumb(self.path_a.get(), "sum_a", 60)
        pb = self._show_thumb(self.path_b.get(), "sum_b", 60)
        if pa:
            self.sum_thumb_a.configure(image=pa)
        if pb:
            self.sum_thumb_b.configure(image=pb)
        total = self._out_frames()
        music = (os.path.basename(self.audio_path.get())
                 if self.audio_path.get() else self.t("nomusic"))
        self.summary.configure(text=self.t(
            "sum", secs=f"{total / max(self.fps.get(), 1):.1f}",
            px=self.size.get(), st=f"{self.strength.get():.2f}",
            music=music, dir=self.out_dir.get()))

    # ================================================================ run
    @staticmethod
    def _gui_model_cached(model_key):
        try:
            return model_fetch.is_cached(model_key)
        except Exception:
            return False

    def _set_status(self, main, sub=""):
        self.status.configure(text=main)
        self.substatus.configure(text=sub)

    def _start(self):
        if not self._validate_images():
            self._show_page(0)
            return
        if not os.path.isfile(ENGINE):
            messagebox.showerror(self.t("err_engine_t"),
                                 self.t("err_engine_b", p=ENGINE))
            return
        out_dir = self.out_dir.get() or DEFAULT_OUT_DIR
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception:
            messagebox.showerror(self.t("err_folder_t"),
                                 self.t("err_folder_b", p=out_dir))
            return

        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.current_out = os.path.join(out_dir, f"Morph_{ts}.mp4")
        self.preview_path = os.path.join(tempfile.gettempdir(),
                                         f"morph_preview_{os.getpid()}.png")
        try:
            if os.path.exists(self.preview_path):
                os.remove(self.preview_path)
        except Exception:
            pass
        self._stop_anim()
        self._frame_history = []
        self.live_lbl.configure(image="")
        self.live_cap.configure(text="")

        env = os.environ.copy()
        env.update({
            "MORPH_IMG_A": self.path_a.get(), "MORPH_IMG_B": self.path_b.get(),
            "MORPH_OUT": self.current_out, "MORPH_MODEL": self.model.get(),
            "MORPH_PROMPT_A": self.prompt_a.get(), "MORPH_PROMPT_B": self.prompt_b.get(),
            "MORPH_FRAMES": str(self.frames.get()), "MORPH_STEPS": str(self.steps.get()),
            "MORPH_INTERP": str(min(max(self.interp.get(), 1), 8)),
            "MORPH_RAMP": "1" if self.ramp.get() else "0",
            "MORPH_DTYPE": "float32",
            "MORPH_STRENGTH": f"{self.strength.get():.3f}",
            "MORPH_GUIDANCE": f"{self.guidance.get():.3f}",
            "MORPH_SIZE": self.size.get(), "MORPH_FPS": str(self.fps.get()),
            "MORPH_SEED": str(self.seed.get()),
            "MORPH_PINGPONG": "1" if self.pingpong.get() else "0",
            "MORPH_PREVIEW": self.preview_path,
            "MORPH_AUDIO": self.audio_path.get(),
            "MORPH_VOLUME": str(self.volume.get()),
            "MORPH_FADE": "1" if self.fade.get() else "0",
            "MORPH_BLEND": f"{self.blend.get():.3f}",
            "PYTHONUNBUFFERED": "1", "TRANSFORMERS_VERBOSITY": "error",
            "PYTHONWARNINGS": "ignore",
        })

        self._log_clear()
        self._log(f"[i] launching {sys.executable} {ENGINE}\n")
        self._determinate = False
        self.stopped = False
        self._total = self._ai_frames()
        self.progress.configure(mode="determinate", maximum=100, value=0)
        if self._gui_model_cached(self.model.get()):
            self._set_status(self.t("st_loading"), self.t("st_nodl"))
        else:
            self._set_status(self.t("st_prep"), self.t("st_prep_sub"))

        self.btn_go.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.btn_open.configure(state="disabled")

        # Inside the .app, sys.executable is the app itself: re-launch it in
        # engine mode. From source, run the engine script with this Python.
        cmd = [sys.executable, "--engine"] if FROZEN else [sys.executable, ENGINE]
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        self.after(100, self._drain)

    def _reader(self):
        for line in self.proc.stdout:
            self.log_q.put(line)
        self.log_q.put(None)

    def _translate(self, line):
        if "found on this Mac" in line:
            return (self.t("st_loading"), self.t("st_nodl"))
        if "model ready" in line:
            return (self.t("st_look"), "")
        if "rendering" in line:
            return (self.t("st_paint", n=self._total), self.t("st_slow"))
        if "refining" in line:
            return (self.t("st_refine"), self.t("st_refine_sub"))
        if "interpolating" in line:
            return (self.t("st_smooth"), self.t("st_almost"))
        if "adding music" in line:
            return (self.t("st_music"), "")
        if "stop requested" in line:
            return (self.t("st_stopping"), self.t("st_stopping_sub"))
        return None

    @staticmethod
    def _is_noise(line):
        return any(n in line for n in LOG_NOISE)

    def _drain(self):
        try:
            while True:
                line = self.log_q.get_nowait()
                if line is None:
                    return self._finished()
                if not self._is_noise(line):
                    self._log(line)

                d = DL_RE.search(line)
                if d:
                    got, tot = int(d.group(1)), int(d.group(2))
                    self.progress.configure(mode="determinate", maximum=tot,
                                            value=min(got, tot))
                    self._set_status(self.t("st_dl"),
                                     self.t("st_dl_sub", got=got, tot=tot))
                    continue
                if "STOPPED_SAVED" in line:
                    self.current_out = line.split("STOPPED_SAVED", 1)[1].strip()
                    continue
                if "STOPPED_EARLY" in line:
                    self.current_out = ""
                    continue

                tr = self._translate(line)
                if tr:
                    self._set_status(*tr)
                if "rendering" in line:
                    self._determinate = False

                m = FRAME_RE.search(line)
                if m:
                    cur, tot = int(m.group(1)), int(m.group(2))
                    if not self._determinate:
                        self.progress.configure(mode="determinate", maximum=tot)
                        self._determinate = True
                    self.progress.configure(value=cur)
                    self._set_status(self.t("st_frame", c=cur, t=tot),
                                     self.t("st_pct", p=int(cur / tot * 100)))
                    self._update_preview(cur, tot)
        except queue.Empty:
            pass
        self.after(100, self._drain)

    def _update_preview(self, cur, tot):
        if not HAVE_PIL:
            return
        p = getattr(self, "preview_path", "")
        if not p or not os.path.isfile(p):
            return
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((260, 260))
            self._frame_history.append(im)
            ph = ImageTk.PhotoImage(im)
            self._thumbs["live"] = ph
            self.live_lbl.configure(image=ph)
            self.live_cap.configure(text=self.t("frame", c=cur, t=tot))
        except Exception:
            pass

    def _start_anim(self):
        if len(self._frame_history) < 2:
            return
        self._anim_idx = 0
        self._anim_tick()

    def _anim_tick(self):
        if not self._frame_history:
            return
        n = len(self._frame_history)
        i = self._anim_idx % n
        try:
            ph = ImageTk.PhotoImage(self._frame_history[i])
            self._thumbs["live"] = ph
            self.live_lbl.configure(image=ph)
            self.live_cap.configure(text=self.t("replay", i=i + 1, n=n))
        except Exception:
            return
        self._anim_idx += 1
        self._anim_job = self.after(1000, self._anim_tick)

    def _stop_anim(self):
        if self._anim_job is not None:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None

    def _finished(self):
        self.proc.poll()
        self.progress.stop()
        self.btn_go.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        made = bool(self.current_out) and os.path.isfile(self.current_out)
        name = os.path.basename(self.current_out) if made else ""

        if self.stopped:
            if made:
                self.progress.configure(mode="determinate", maximum=1, value=1)
                self._set_status(self.t("st_stopped"), self.t("st_stopped_sub", f=name))
                self.btn_open.configure(state="normal")
                self._start_anim()
            else:
                self.progress.configure(value=0)
                self._set_status(self.t("st_nothing"), self.t("st_nothing_sub"))
        elif made:
            self.progress.configure(mode="determinate", maximum=1, value=1)
            self._set_status(self.t("st_done"), self.t("st_done_sub", f=name))
            self.btn_open.configure(state="normal")
            self._start_anim()
        else:
            self._set_status(self.t("st_fail"), self.t("st_fail_sub"))
        self.stopped = False
        self.proc = None

    def _cancel(self):
        if self._running():
            self._confirm_stop()

    def _open_out(self):
        p = self.current_out
        if p and os.path.isfile(p):
            subprocess.run(["open", p])
        else:
            messagebox.showinfo(self.t("notfound_t"), self.t("notfound_b"))

    # ================================================================ log
    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _log_clear(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")


def _run_engine():
    """Engine mode (used by the .app): run latent_morph.py in this process."""
    import runpy
    runpy.run_path(ENGINE, run_name="__main__")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if "--engine" in sys.argv:
        _run_engine()
    else:
        MorphWizard().mainloop()
