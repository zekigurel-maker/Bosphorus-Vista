#!/usr/bin/env python3
"""Make voice lines from tts-jobs/*.json with free Microsoft Edge voices (edge-tts).

Job: {"id": "x", "voices": ["it-IT-IsabellaMultilingualNeural", ...], "rate": "+0%",
      "lines": [{"id": "01", "text": "..."}, ...]}
Writes tts-out/<id>/<line>.mp3, <line>.json (word timings) and tts-out/<id>/status.json.
A job is skipped when its status.json exists (delete it to rerun).
"""
import asyncio, glob, json, os, traceback
import edge_tts

async def one(text, voice, rate, mp3, js):
    c = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    words = []
    with open(mp3, "wb") as f:
        async for ch in c.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                words.append({"t": ch["offset"] / 1e7, "d": ch["duration"] / 1e7, "w": ch["text"]})
    json.dump(words, open(js, "w"), ensure_ascii=False)

async def main():
    for path in sorted(glob.glob("tts-jobs/*.json")):
        job = json.load(open(path))
        out = f"tts-out/{job['id']}"
        if os.path.exists(f"{out}/status.json"):
            continue
        os.makedirs(out, exist_ok=True)
        st = {"job": path, "ok": False}
        voices = job.get("voices") or ["it-IT-IsabellaMultilingualNeural"]
        try:
            avail = {v["ShortName"] for v in await edge_tts.list_voices()}
            st["italian_voices"] = sorted(v for v in avail if v.startswith("it-") or "Multilingual" in v)
            voice = next((v for v in voices if v in avail), None)
            if not voice:
                raise RuntimeError("none of the requested voices is available")
            st["voice"] = voice
            for ln in job["lines"]:
                await one(ln["text"], voice, job.get("rate", "+0%"), f"{out}/{ln['id']}.mp3", f"{out}/{ln['id']}.json")
            st["ok"] = True
        except Exception as e:
            st["error"] = str(e); st["trace"] = traceback.format_exc()[-2000:]
        json.dump(st, open(f"{out}/status.json", "w"), indent=2, ensure_ascii=False)

asyncio.run(main())
