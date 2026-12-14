#!/usr/bin/env python3
"""Make voice lines from tts-jobs/*.json with free Microsoft Edge voices (edge-tts).

Simple job: {"id","voices":[...],"rate","pitch","lines":[{"id","text","lang"}]}
  -> tts-out/<id>/<line>.mp3 + <line>.json (word timings)
Variant job: add "variants":[{"name","voice","rate","pitch"}]
  -> tts-out/<id>/<variant>/<line>.mp3
"verify": true transcribes every clip with faster-whisper (language = line "lang")
so pronunciation can be checked without listening. Results go to status.json.
A job is skipped when its status.json exists (delete it to rerun).
"""
import asyncio, base64, glob, json, os, subprocess, traceback, urllib.request, urllib.error
import edge_tts

GKEY = os.environ.get("GEMINI_API_KEY", "").strip()
GAPI = "https://generativelanguage.googleapis.com/v1beta"

def gemini_tts(text, voice, style, model, mp3):
    """Gemini TTS: natural-language style direction + prebuilt voice. Key never printed."""
    body = {"contents": [{"parts": [{"text": f"{style}: {text}" if style else text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
    r = urllib.request.Request(f"{GAPI}/models/{model}:generateContent", data=json.dumps(body).encode(),
                               headers={"x-goog-api-key": GKEY, "Content-Type": "application/json"})
    try:
        res = json.loads(urllib.request.urlopen(r, timeout=180).read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:600]}") from None
    pcm = base64.b64decode(res["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "-", "-b:a", "160k", mp3],
                   input=pcm, check=True)

async def one(text, voice, rate, pitch, mp3, js):
    c = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    words = []
    with open(mp3, "wb") as f:
        async for ch in c.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                words.append({"t": ch["offset"] / 1e7, "d": ch["duration"] / 1e7, "w": ch["text"]})
    json.dump(words, open(js, "w"), ensure_ascii=False)

def verify(clips):
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8")
    out = {}
    for key, path, lang in clips:
        import subprocess, numpy as np
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                             capture_output=True, check=True).stdout
        audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        segs, _ = m.transcribe(audio, language=lang or None, beam_size=5)
        out[key] = " ".join(s.text.strip() for s in segs)
    return out

async def main():
    for path in sorted(glob.glob("tts-jobs/*.json")):
        job = json.load(open(path))
        out = f"tts-out/{job['id']}"
        if os.path.exists(f"{out}/status.json"):
            continue
        os.makedirs(out, exist_ok=True)
        st = {"job": path, "ok": False}
        try:
            avail = {v["ShortName"] for v in await edge_tts.list_voices()}
            variants = job.get("variants")
            if not variants:
                v = next((v for v in job.get("voices", ["it-IT-IsabellaNeural"]) if v in avail), None)
                variants = [{"name": "", "voice": v, "rate": job.get("rate", "+0%"), "pitch": job.get("pitch", "+0Hz")}]
            clips = []
            for var in variants:
                eng = var.get("engine", "edge")
                if eng == "edge" and var["voice"] not in avail:
                    raise RuntimeError(f"voice not available: {var['voice']}")
                d = os.path.join(out, var["name"]) if var["name"] else out
                os.makedirs(d, exist_ok=True)
                for ln in job["lines"]:
                    mp3 = f"{d}/{ln['id']}.mp3"
                    try:
                        if eng == "gemini":
                            gemini_tts(ln["text"], var["voice"], var.get("style", ""), var.get("model", "gemini-2.5-flash-preview-tts"), mp3)
                        else:
                            await one(ln["text"], ln.get("voice", var["voice"]), var.get("rate", "+0%"), var.get("pitch", "+0Hz"), mp3, f"{d}/{ln['id']}.json")
                    except Exception as e:
                        st.setdefault("line_errors", {})[f"{var['name']}/{ln['id']}"] = str(e)[:700]
                        continue
                    clips.append((f"{var['name']}/{ln['id']}", mp3, ln.get("lang")))
            st["variants"] = variants
            if job.get("verify"):
                st["transcripts"] = verify(clips)
                st["expected"] = {ln["id"]: ln["text"] for ln in job["lines"]}
            st["ok"] = True
        except Exception as e:
            st["error"] = str(e); st["trace"] = traceback.format_exc()[-2000:]
        json.dump(st, open(f"{out}/status.json", "w"), indent=2, ensure_ascii=False)

asyncio.run(main())
