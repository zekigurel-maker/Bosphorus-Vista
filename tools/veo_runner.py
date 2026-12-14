#!/usr/bin/env python3
"""Run Gemini image / Veo video jobs from veo-jobs/*.json.

Each job file holds {"id": "...", "steps": [ ... ]}. A step is either
  {"type": "image", "out": "veo-out/x.png", "prompt": "...", "refs": ["characters/a.png"], "model": "auto"}
  {"type": "video", "out": "veo-out/x.mp4", "prompt": "...", "firstFrame": "veo-out/x.png",
   "refs": [...], "aspectRatio": "9:16", "durationSeconds": 8, "negativePrompt": "...", "model": "auto"}
Results and a status file (veo-out/<id>.status.json) are written for every job.
A job is skipped when its status file already exists (delete it to rerun).
The API key comes from the GEMINI_API_KEY environment variable and is never printed.
"""
import base64, glob, json, mimetypes, os, sys, time, traceback, urllib.error, urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
KEY = os.environ.get("GEMINI_API_KEY", "").strip()

VIDEO_PREF = ["veo-3.1-fast-generate-preview", "veo-3.1-fast-generate-001", "veo-3.1-generate-preview",
              "veo-3.1-generate-001", "veo-3.0-fast-generate-001", "veo-3.0-generate-001"]
IMAGE_PREF = ["gemini-2.5-flash-image", "gemini-2.5-flash-image-preview", "gemini-3-pro-image-preview"]


def req(method, url, body=None, raw=False, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"x-goog-api-key": KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            b = resp.read()
            return b if raw else json.loads(b or b"{}")
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"HTTP {e.code} on {method} {url.split('?')[0]}: {msg}") from None


def list_models():
    out, token = [], ""
    while True:
        res = req("GET", f"{API}/models?pageSize=1000" + (f"&pageToken={token}" if token else ""))
        out += res.get("models", [])
        token = res.get("nextPageToken")
        if not token:
            return out


def pick(models, kind, wanted):
    names = {m["name"].split("/", 1)[1]: m for m in models}
    if wanted and wanted != "auto":
        return wanted
    pref = VIDEO_PREF if kind == "video" else IMAGE_PREF
    for p in pref:
        if p in names:
            return p
    if kind == "video":
        cands = [n for n, m in names.items() if "veo" in n and "predictLongRunning" in m.get("supportedGenerationMethods", [])]
        cands.sort(reverse=True)                  # newest version first
        cands.sort(key=lambda n: "fast" not in n)  # cheaper fast models first (stable)
    else:
        cands = [n for n, m in names.items() if "image" in n and "generateContent" in m.get("supportedGenerationMethods", [])]
    if not cands:
        raise RuntimeError(f"No {kind} model available for this API key")
    return cands[0]


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode(), (mimetypes.guess_type(path)[0] or "image/png")


def run_image(step, models):
    model = pick(models, "image", step.get("model"))
    parts = []
    for ref in step.get("refs", []):
        data, mime = b64(ref)
        parts.append({"inlineData": {"mimeType": mime, "data": data}})
    parts.append({"text": step["prompt"]})
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE"]}}
    if step.get("aspectRatio"):
        body["generationConfig"]["imageConfig"] = {"aspectRatio": step["aspectRatio"]}
    res = req("POST", f"{API}/models/{model}:generateContent", body, timeout=300)
    for cand in res.get("candidates", []):
        for p in cand.get("content", {}).get("parts", []):
            if "inlineData" in p:
                os.makedirs(os.path.dirname(step["out"]), exist_ok=True)
                with open(step["out"], "wb") as f:
                    f.write(base64.b64decode(p["inlineData"]["data"]))
                return {"model": model, "out": step["out"]}
    raise RuntimeError("No image returned: " + json.dumps(res)[:1500])


def run_video(step, models):
    model = pick(models, "video", step.get("model"))
    inst = {"prompt": step["prompt"]}
    if step.get("firstFrame"):
        data, mime = b64(step["firstFrame"])
        inst["image"] = {"bytesBase64Encoded": data, "mimeType": mime}
    if step.get("refs"):
        inst["referenceImages"] = []
        for ref in step["refs"]:
            data, mime = b64(ref)
            inst["referenceImages"].append({"image": {"bytesBase64Encoded": data, "mimeType": mime},
                                            "referenceType": "asset"})
    params = {k: step[k] for k in ("aspectRatio", "durationSeconds", "negativePrompt", "resolution",
                                   "personGeneration", "seed") if k in step}
    op = req("POST", f"{API}/models/{model}:predictLongRunning", {"instances": [inst], "parameters": params})
    name = op["name"]
    t0 = time.time()
    while not op.get("done"):
        if time.time() - t0 > 900:
            raise RuntimeError("Timed out waiting for video")
        time.sleep(10)
        op = req("GET", f"{API}/{name}")
    if "error" in op:
        raise RuntimeError("Veo error: " + json.dumps(op["error"])[:1500])
    resp = op.get("response", {})
    samples = resp.get("generateVideoResponse", {}).get("generatedSamples") or resp.get("generatedVideos") or []
    if not samples:
        raise RuntimeError("No video returned (maybe filtered): " + json.dumps(resp)[:1500])
    uri = samples[0]["video"]["uri"]
    data = req("GET", uri, raw=True, timeout=600)
    os.makedirs(os.path.dirname(step["out"]), exist_ok=True)
    with open(step["out"], "wb") as f:
        f.write(data)
    return {"model": model, "out": step["out"], "seconds": round(time.time() - t0)}


def main():
    if not KEY:
        print("GEMINI_API_KEY secret is missing")
    os.makedirs("veo-out", exist_ok=True)
    models = None
    for jf in sorted(glob.glob("veo-jobs/*.json")):
        job = json.load(open(jf))
        status_path = f"veo-out/{job['id']}.status.json"
        if os.path.exists(status_path):
            continue
        status = {"job": jf, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}
        try:
            if not KEY:
                raise RuntimeError("GEMINI_API_KEY secret is missing in the repository")
            if models is None:
                models = list_models()
                status["available_video_models"] = sorted(m["name"].split("/", 1)[1] for m in models if "veo" in m["name"])
                status["available_image_models"] = sorted(m["name"].split("/", 1)[1] for m in models if "image" in m["name"])
            for step in job["steps"]:
                fn = run_image if step["type"] == "image" else run_video
                status["steps"].append({"ok": True, **fn(step, models)})
            status["ok"] = True
        except Exception as e:
            status["ok"] = False
            status["error"] = str(e)
            status["trace"] = traceback.format_exc()[-1500:]
        status["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        json.dump(status, open(status_path, "w"), indent=2)
        print(json.dumps({k: v for k, v in status.items() if k != "trace"}, indent=2))


if __name__ == "__main__":
    main()
