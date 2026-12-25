# IvoryPrep Permanent GPU Backend (Modal)

Deploys **Transkun V2** + **`yt-dlp`** + optional **`htdemucs_6s`** on a **Modal T4 GPU** so IvoryPrep works as a true **single-app** Songscription.ai-style tool — paste a YouTube link inside IvoryPrep, tap **Transcribe**, and practice immediately with zero Colab bouncing.

- **Cost:** \$0 when idle (`scaledown_window=60`). Modal's free starter tier easily covers personal solo practice.
- **One-time deploy (~2 minutes):**

```bash
pip install modal
modal token new
modal deploy backend/modal_backend.py
```

Modal prints a **permanent HTTPS URL**, like:
```
https://<your-workspace>--ivoryprep-transcriber-fastapi-app.modal.run
```

Paste that URL **once** into **IvoryPrep → Setlist → Backend** (or ask me to hardcode it into `App.tsx` and redeploy GitHub Pages so you never even have to paste it on your phone!).
