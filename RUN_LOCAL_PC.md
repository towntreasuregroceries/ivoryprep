# Run transcription on your own PC (GTX 1080, 8 GB)

Same pipeline as the free Colab notebook — Transkun V2 + de-reverb + optional
stem separation + PM2S tempo/meter/key — but running on your own GPU, with no
session limits, no changing URLs and no uploads leaving your network.

Your GTX 1080 is Pascal (compute 6.1, 8 GB). That runs this stack comfortably in
fp32. Expect roughly **1–2 minutes per 4-minute song** with demucs separation,
**20–40 seconds** for solo piano.

---

## A. PC only, no phone (the simplest setup)

1. Double-click **`run_windows.bat`**.
2. Wait for the browser to open **http://localhost:8000** — that *is* the app.
3. Tap the ☰ drawer → **Upload MP3 / Audio to Transcribe** → pick a song.

That's it. No tunnel, no pasting URLs, no phone: the same process serves the
player and the API on one address, and the app auto-detects the server it was
loaded from (the status row turns green on its own).

Notes for the PC-only path:

- **Keyboard is king here:** `Space` play/pause, arrows to nudge the selected
  note, `Alt+↑/↓` octave, `Alt+-` hand reassignment, `[` `]` shorten/lengthen,
  `Ctrl/Cmd+Z` undo. The inspector column is visible on a wide screen, so **Ask
  Tony** is right there.
- **Install it as a desktop app:** in Chrome/Edge, ⋮ → *Cast, save and share* →
  *Install page as app* / *Apps* → *Install this site as an app*. It gets its own
  window and works with the server closed (import/ZIP + practice still work).
- **No tunnel needed.** Skip the `https://….trycloudflare.com` line entirely; it
  only matters when a *phone* has to reach the PC.
- **Re-running the launcher** later just starts the server again — `dist/` and
  `.venv` are kept, so it goes straight to "Starting".
- **No ffmpeg install needed:** if Windows has no `ffmpeg.exe`, the server copies the
  one bundled with the `imageio-ffmpeg` wheel into `backend/work/bin/` and uses it.
- **The player is rebuilt on every launch.** `git pull` changes `piano-practice-pwa/src`,
  and a stale `dist/` would serve an old UI (a fixed bug can look unfixed); the
  npm build takes about a second once dependencies are installed.
- **Keep the console window open** while transcribing. Closing it stops the
  server; the app keeps running, but uploads stop until you start it again.

If you'd rather use the hosted player on the PC (e.g. to keep bookmarks with the
phone), open the Pages URL and paste `http://localhost:8000` into **Server URL**.
Chrome treats `localhost` as a trusted origin, so that specific address is not
blocked as mixed content — a LAN IP like `192.168.x.x` *is*.

---

## B. Why you were getting `404` on the phone

The app remembers the last **Server URL** you typed. Right now it remembers the
old (dead) Modal address, so every upload went to a server that no longer exists.
That is all the 404 means.

Two free replacements:

| | Effort | Needs | Speed |
|---|---|---|---|
| **A. Colab tunnel** | open notebook → run section 7 → paste URL | a Colab tab open | fast (T4) |
| **B. This PC server** | one-time install → `python backend/serve.py --tunnel` | PC on | fast (your 1080) |

Either way the fix on the phone is the same: **drawer → Advanced: live server
transcription → Server URL → paste → Recheck turns green → upload.**

You can also clear the dead address: tap **Forget** in that panel.

### What runs where

| | Phone | PC |
|---|---|---|
| Practise / play / edit / Tony | ✅ browser or installed PWA | ✅ browser (*or* as an installed app) |
| Import a Colab ZIP | ✅ | ✅ |
| **Run the transcription model** | ❌ (no GPU, model far too big) | ✅ `backend/serve.py` or Colab |

So: the PC transcribes, the phone practises. Start the server on the PC, paste its
URL into the phone once, and the phone can then upload MP3s all evening. Without
the server running, the app still does everything except live upload.

---

## 1. One-time install (Windows)

1. **Python 3.12** from python.org — tick *Add python.exe to PATH*.
   Use **3.12 or 3.11, not 3.13+**: Transkun V2's `ncls` dependency only ships
   prebuilt wheels for those two versions, and on 3.13 pip tries to compile it
   and fails with *"Microsoft Visual C++ 14.0 or greater is required"*. The
   launcher now picks 3.12/3.11 automatically and offers `winget` if neither is
   installed.
2. **ffmpeg** and **cloudflared**:

   ```powershell
   winget install Gyan.FFmpeg
   winget install Cloudflare.cloudflared
   ```

   (Close and reopen the terminal afterwards so PATH refreshes.)

3. **torch with Pascal support** (this is the step that matters — the default
   PyPI wheel can leave `torch.cuda.is_available()` False on a 1080):

   ```powershell
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   You want `True NVIDIA GeForce GTX 1080`.

4. **The rest**:

   ```powershell
   cd ivoryprep
   pip install -r backend/requirements-local.txt
   ```

5. **Optional but recommended — Transkun V2 Aug weights** (better pedal and
   note accuracy). Put the `.pt` + `.conf` pair anywhere under
   `backend/models/transkun_v2_aug/`. If you skip this, the server uses the
   stock Transkun V2 weights, which still work.

---

## 2. Start it

**Easiest: double-click `run_windows.bat`.** It creates a `.venv`, installs
everything on the first run, warns you about missing ffmpeg/cloudflared or a GPU
torch can't see, then starts the server (and serves the player too, if `dist/`
exists). Keep the window open while you practise.

Manual equivalent:

```powershell
python backend/serve.py --tunnel
```

You get:

```
IvoryPrep local backend
  torch      : 2.4.1+cu118
  cuda       : True  NVIDIA GeForce GTX 1080 8.0
  ...
  LAN URL    : http://192.168.0.14:8000
================================================================
HTTPS URL (works on mobile data) — paste into IvoryPrep:
   https://some-words-here.trycloudflare.com
================================================================
```

Paste that `https://….trycloudflare.com` URL into the app's **Server URL**.
The status row turns green with `v16`, and **Upload MP3** now works on the phone.

`--tunnel` matters because GitHub Pages is served over HTTPS, and browsers refuse
to let an HTTPS page call a plain `http://192.168.x.x` address (mixed content).
The tunnel gives you an HTTPS door to the same PC.

### Useful flags

```powershell
python backend/serve.py                              # LAN only (no tunnel)
python backend/serve.py --tunnel --song-type solo_piano
python backend/serve.py --tunnel --model hybrid      # Transkun + ByteDance fusion
python backend/serve.py --app piano-practice-pwa/dist --tunnel
python backend/serve.py --separator bs_roformer_sw   # try only if VRAM allows
python backend/serve.py --work-dir D:\ivoryprep-work # scratch space for big WAVs
```

`--app` also serves the built player from the same machine, so you get one origin
and no mixed-content problem even without a tunnel — just open
`http://192.168.0.14:8000` on the phone (build it first:
`cd piano-practice-pwa && npm run build`).

---

### Engines (what actually transcribes)

| Engine | Needs | Quality | Notes |
|---|---|---|---|
| **Transkun V2** | Python 3.11/3.12 | best on piano | `backend/requirements-transkun.txt` |
| **ByteDance** (`piano_transcription_inference`) | any Python, no compiler | very good | auto-used when Transkun is unavailable |

The server imports the chosen engine at startup and prints
`engines : transkun=no bytedance=yes`, downgrading rather than failing mid-song.
`/health` reports the same as JSON (`engines`, `engineError`).

### Model weights

- **ByteDance checkpoint** (~165 MB): downloaded with Python (not `wget`) into
  `backend/models/bytedance/`, or pre-fetched by the launcher. Delete it to force
  a re-download.
- **Transkun V2 Aug** (optional, better accuracy): drop the `.pt` + `.conf` pair
  into `backend/models/transkun_v2_aug/`.
- **demucs `htdemucs_6s`**: pulled by torch on the first full-band song.
- **One weight folder:** the launcher sets `IVORYPREP_MODEL_DIR=<repo>\backend\models`
  so the prefetch and the server agree (the pipeline's built-in default is a Colab path).

### YouTube links (paste and go)

The server downloads the link itself, so "paste a link" works on your PC — no Colab.

Two 2026 requirements, both handled by the launcher:

1. **`yt-dlp[default]`** — the `[default]` extra ships YouTube's JS challenge-solver
   scripts. The launcher upgrades it on every start.
2. **A JavaScript runtime** — YouTube scrambles formats behind JavaScript. Either
   `pip install "yt-dlp[deno]"` (the launcher tries this) or **Node.js 22+**, which
   `serve.py` detects and passes as `--js-runtimes node`.

The banner prints exactly what it found, e.g.
`youtube : yt-dlp 2026.12.12 · js runtime node:C:\Program Files\nodejs\node.exe`,
and `/health` exposes the same under `youtube`.

If a link still fails, the message names the cause:

| Message | Meaning | Fix |
|---|---|---|
| "bot check" | YouTube wants a signed-in session for that IP | cookies once: `IVORYPREP_YTDLP_COOKIES=C:\path\cookies.txt` in `backend/.env`, or transcribe the MP3 |
| "needs a JavaScript runtime" | no Deno/Node 22+ | `pip install "yt-dlp[deno]"` |
| "403" | stale signature/cookies | `pip install -U "yt-dlp[default]"` |
| "private, age-restricted, region-locked or deleted" | nothing can download it | pick another link or upload the audio |

A home connection is the easy case — datacenter IPs (Colab, Modal, VPS) are the ones
YouTube challenges hardest. Downloads are serialized, so there is no burst-rate
problem. Cookies are only needed for private/age-restricted/members-only content;
treat a cookies file like a password, and prefer a throwaway account.

### The GPU accuracy engine (Transkun V2)

Yes — your `NVIDIA P104-100` is enough, and this is the model that uses it. Transkun V2
is the state of the art on piano note accuracy and materially better than ByteDance on
inner voices, which is exactly what a choir-heavy track needs.

Why it needs its own environment: Transkun depends on `ncls`, whose **Windows wheels stop
at CPython 3.11**. Your main venv is 3.13, so `pip install transkun` there can only try
to compile C++ and fail. So the launcher builds a small dedicated environment that owns
its own CUDA torch, and the server drives its console script as a subprocess — same GPU,
no compiler, main venv untouched.

**It will look frozen — that's the download, not a hang.** The launcher prints a box
that says so, then pip's progress bars appear per wheel. torch CUDA is a single ~2.4 GB
wheel, so on a 15–25 Mbit/s line expect **20–45 minutes**, and the estimate printed by
pip will jump around. To watch it from a second window:

```powershell
Get-ChildItem "$env:LOCALAPPDATA\pip\Cache" -Recurse -File |
  Measure-Object Length -Sum | Select-Object @{n='Megabytes';e={[math]::Round($_.Sum/1MB)}}
```

Run it twice a minute apart — if the number grows, it is downloading. If you'd rather
practise now, `Ctrl+C`, then:

```bat
set IVORYPREP_SKIP_TRANSKUN=1
run_windows.bat
```

ByteDance keeps working; you only lose accuracy, never features. Re-running without the
skip later resumes and reuses everything already downloaded.

**Setup (automatic):** install Python 3.11 once, then re-run `run_windows.bat`:

```bat
winget install -e --id Python.Python.3.11
```

The launcher then creates `.venv311` and installs `torch+torchaudio` (cu118) and
`transkun` — about **2.5 GB**, one time. It prints:

```
   engine torch: 2.7.1+cu118 cuda: True
Accuracy engine ready (Transkun V2).
```

and the server banner changes from `transkun=no` to `transkun=yes`:

```
  engines    : transkun=yes bytedance=yes
  transkun   : C:\…\.venv311\Scripts\transkun.exe
```

Use it explicitly with `python backend/serve.py --model transkun` (`auto` picks it up
automatically once it exists). Manual path, if you prefer:

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
.venv311\Scripts\python.exe -m pip install transkun
```

Skip it entirely with `set IVORYPREP_SKIP_TRANSKUN=1`. Point at another install with
`IVORYPREP_TRANSKUN_EXE=C:\path\to\transkun.exe`.

### Other models worth knowing

| Model | What it buys you | Verdict for this app |
|---|---|---|
| **Transkun V2** | best piano note accuracy, GPU | ships now (`.venv311`) |
| **BS-RoFormer-SW** | much cleaner piano *stem* on dense mixes | `--separator bs_roformer_sw`; 8 GB is tight, may need CPU offload |
| **YourMT3+** | multi-instrument (hears the whole band, splits by instrument) | strongest idea for gospel, heavy install (its own env + checkpoints) |
| **Aria-AMT** | newer autoregressive piano model, GitHub-only weights | promising, not on PyPI; would also need its own env |
| **ByteDance (current)** | zero extra setup, works everywhere | keep as the fallback |
| **pm2s** | tempo/meter/key (fixes 6/8 vs 4/4) | Colab-only, not pip-installable |

The instruction to keep in mind: **better separation beats better transcription** when the
mix is dense. If Transkun still sounds like a sketch on this track, BS-RoFormer (or a
piano-only source) is the next lever, not another model swap.

### Why a full-band gospel track sounds like nonsense

A solo-piano model (ByteDance, Transkun) is trained on **one piano, no band**. Feed it a
choir, organ and drums and it reports the choir's sustained harmonies as chord clusters
— which is why a run can end with "13 notes / 28 semitones at once". That is the model
inventing, not the song.

What the pipeline now does about it:

1. **Polyphony cap** — more than 10 simultaneous notes (12 for a solo-piano source) is
   physically impossible, so the extra notes are dropped and counted:
   `Polyphony cap: removed 214 note(s) … (model bleed, not music)`.
2. **Stem reporting** — the console and the app say which source was transcribed:
   `source=isolated piano stem rms=0.021 notes/s=8.4 polyphonyRemoved=214 handMoves=173`.
   A very low `rms` on the piano stem means htdemucs found almost no piano, i.e. treat
   the result as a sketch.
3. **A plain warning** when a solo-piano engine transcribed a full-band mix.

What actually improves accuracy, in order:

| Change | Effect |
|---|---|
| Upload a piano-only recording (or the isolated piano stem) | biggest single jump |
| Transkun V2 engine (Python 3.12 venv) | better inner voices than ByteDance |
| BS-RoFormer-SW separation instead of htdemucs_6s | cleaner piano stem on dense mixes (needs VRAM) |
| `--song-type solo_piano` for a dry piano track | skips separation entirely |

### How hands are split

- At most **5 notes per hand** and **13 semitones of reach** at any instant.
- The DP decides per onset, then a **repair pass** re-checks the *sounding* set
  (held notes + new ones) and moves the most movable note to the other hand when
  that keeps both hands legal. It also undoes left/right crossings.
- Anything still impossible is **printed**, not hidden:
  `Hand split note: R still needs 5 notes / 17 semitones at once (source audio has a
  simultaneous stack wider than two hands - likely bleed)`.
  That message means the *transcription* invented a cluster (bleed/shimmer), not that
  the splitter gave up: try `Solo Piano` for a dry recording, or the Transkun engine.
- Manual override stays available: select notes → assign hand, or ask Tony
  ("move the left hand", "drop the left hand an octave").

### Optional: Gemini chord polish

Chord symbols come from a Viterbi pass over the notes, so they are honest but
sometimes clumsy (`Ab9/Db` where the notes really spell a `Db` triad). With a free
Gemini key the server sends that pass's per-bar pitch-class/bass summary and keeps
only answers inside the known chord vocabulary.

1. Key from <https://aistudio.google.com/apikey>.
2. Save it in **`backend/.env`** (git-ignored):

   ```
   GEMINI_API_KEY=your-key-here
   ```

   The launcher offers to write this file for you on the next start.
3. The banner shows `gemini : enabled (...)`, `/health` exposes `gemini`, and the
   console prints either `Gemini chord polish applied to N bars via <model>` or the
   exact reason it was skipped.

Model chain: `gemini-3.5-flash-lite → gemini-3.1-flash-lite → gemini-2.5-flash-lite`
(override with `GEMINI_MODEL=a,b`). **Only chord names are affected** — notes,
timing, hands and pedal stay neural-only, and they are never sent anywhere. Tony
stays fully local.

> Treat that key as a password. If it is ever pasted into a chat, a screenshot or a
> commit, revoke it in AI Studio and generate a new one.

## 3. 8 GB VRAM notes

- **`htdemucs_6s` (default)** — comfortable, 4–6 GB peak. Keep it.
- **`bs_roformer_sw`** — the Colab default, noticeably cleaner stems, but it can
  OOM at 8 GB. Try it with `--separator bs_roformer_sw`; if you see
  `CUDA out of memory`, go back to demucs.
- Solo piano doesn't need separation at all: `--song-type solo_piano` skips it
  and runs 3–5× faster.
- If the GPU is also driving your display, 8 GB can feel tight on long songs —
  `--work-dir` on a fast disk helps, and closing Chrome tabs helps more.

---

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| `error: Microsoft Visual C++ 14.0 ... ncls` / `Failed building wheel for ncls` | You are on Python 3.13+. Install Python 3.12 (or let the launcher offer winget) and run again — `ncls` has no 3.13 wheel. Nothing needs changing on your GPU side. |
| `No module named 'fastapi'` (or numpy) at startup | A half-finished first install. Re-run `run_windows.bat` — it now checks the packages on **every** run instead of trusting `.venv` to exist, and repairs what's missing. |
| `'wget' is not recognized` / `FileNotFoundError: ...note_F1=0.9677...pth` | The ByteDance package downloads its own weights with `wget`, which Windows lacks. Fixed: the pipeline now fetches the ~165 MB checkpoint with Python into `backend/models/bytedance/`, with progress. The launcher pre-fetches it during setup. |
| `No module named 'audioread'` (ByteDance engine) | `pip install audioread` — the engine imports it without declaring it. The launcher now checks the engine import and repairs this automatically. |
| `/health` green but upload says `500` | Watch the console — usually `transkun` missing, or a file ffmpeg can't decode. Note the server bundles its own ffmpeg, so a missing system ffmpeg is no longer a blocker. |
| `[WARN] missing: ffmpeg` | `pip install imageio-ffmpeg` (the launcher installs it), or `winget install Gyan.FFmpeg`. |
| Warnings about NumPy on startup | Cosmetic — torch imported before numpy existed in that session. It disappears once the packages are installed and the server is restarted. |
| `torch.cuda.is_available()` is `False` | Reinstall torch with the `cu118` index (step 1.3). Pascal needs the older CUDA build. |
| `CUDA out of memory` | Use `--separator htdemucs_6s`, or `--song-type solo_piano`. |
| Phone can't reach the LAN URL | Windows Defender Firewall → allow Python on *Private* networks, and keep both devices on the same Wi-Fi. |
| Phone still shows the old 404 | The tunnel URL is new each run — re-paste it, or tap **Forget** then paste. |
| Tunnel URL loads but uploads fail | The PC server must stay running while you transcribe; closing the terminal kills it. |

The server keeps a job queue, so tapping Upload twice just queues the second song
instead of fighting the GPU.
