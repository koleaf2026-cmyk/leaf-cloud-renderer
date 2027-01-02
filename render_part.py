import os
import re
import sys
import json
import shutil
import asyncio
import subprocess
from pathlib import Path
import edge_tts


def _ytdlp_base_args() -> list[str]:
    args = ["yt-dlp", "--no-playlist"]
    if shutil.which("node"):
        args.extend(["--js-runtimes", "node"])
    return args


def _run_ytdlp_download(
    base_extra: list[str],
    source_url: str,
    work: Path,
    glob_pattern: str,
    min_bytes: int = 2048,
) -> Path:
    """Tries cookies + JS runtime first, then alternate YouTube clients, returning the actual downloaded file."""
    cookies_file = work / "cookies.txt"
    strategies: list[tuple[str, list[str]]] = []
    if cookies_file.exists() and cookies_file.stat().st_size > 20:
        strategies.append(("default+cookies", ["--cookies", str(cookies_file)]))
        strategies.append((
            "android_web+cookies",
            ["--cookies", str(cookies_file), "--extractor-args", "youtube:player_client=android,tv_embedded,web"],
        ))
    strategies.append(("default", []))
    strategies.append((
        "android_tv_web",
        ["--extractor-args", "youtube:player_client=android,tv_embedded,web"],
    ))
    strategies.append((
        "ios_web",
        ["--extractor-args", "youtube:player_client=ios,web"],
    ))

    last_err = ""
    for label, extra in strategies:
        for stale in work.glob(glob_pattern):
            try:
                stale.unlink()
            except Exception:
                pass
        cmd = [*_ytdlp_base_args(), *base_extra, *extra, source_url]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        hits = sorted(
            [p for p in work.glob(glob_pattern) if p.is_file() and p.stat().st_size >= min_bytes],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if proc.returncode == 0 and hits:
            return hits[0]
        if hits:
            return hits[0]
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = " | ".join(tail[-3:])[:260]
        last_err = f"[{label}] {msg or f'exit {proc.returncode}'}"
        print(f"yt-dlp attempt failed: {last_err}", flush=True)

    raise RuntimeError(f"yt-dlp failed across all strategies: {last_err}")


VAULT_SRC_RE = re.compile(r"^vault://(uploads/[A-Za-z0-9_-]{6,64}\.(mp4|mov|webm|mkv|m4v))$")


def _download_vault_source_cached(source_url: str, work: Path) -> Path:
    m = VAULT_SRC_RE.match((source_url or "").strip())
    if not m:
        raise RuntimeError(f"Invalid vault source reference: {source_url!r}")
    rel_path = m.group(1)
    ext = m.group(2)
    cached = work / f"vault_source.{ext}"
    if cached.exists() and cached.stat().st_size > 1024:
        return cached
    hf_token = os.getenv("HF_TOKEN", "").strip()
    hf_repo = os.getenv("HF_VAULT_REPO", "").strip()
    if not (hf_token and hf_repo):
        raise RuntimeError("Missing HF_TOKEN or HF_VAULT_REPO to fetch manual uploaded video.")
    from huggingface_hub import hf_hub_download
    dl = hf_hub_download(repo_id=hf_repo, filename=rel_path, repo_type="dataset", token=hf_token)
    shutil.copy2(dl, cached)
    return cached


def _slice_local_video_with_ffmpeg(src_path: Path, start_sec: float, end_sec: float, out_path: Path, audio_only: bool = False) -> Path:
    span = max(1.0, end_sec - start_sec)
    if audio_only:
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_sec:.2f}",
            "-t", f"{span:.2f}",
            "-i", str(src_path),
            "-vn", "-ac", "1", "-ar", "16000",
            str(out_path),
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_sec:.2f}",
            "-t", f"{span:.2f}",
            "-i", str(src_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_path),
        ], check=True)
    return out_path


def run_auto_asr_part(manifest: dict, part_spec: dict, part_num: str, work: Path):
    """Generates exact millisecond .SRT cues via CPU faster-whisper (int8) when video has no captions."""
    from faster_whisper import WhisperModel

    p_start = max(0.0, float(part_spec.get("partStartSec", 0)))
    p_end = float(part_spec.get("partEndSec", p_start + 600))
    prefix = f"asr_slice_{part_num}"
    out_tpl = str(work / f"{prefix}.%(ext)s")
    aud_wav = work / f"asr_mono_{part_num}.wav"
    src_url = str(manifest.get("sourceUrl") or "").strip()

    if src_url.startswith("vault://"):
        vault_src = _download_vault_source_cached(src_url, work)
        _slice_local_video_with_ffmpeg(vault_src, p_start, p_end, aud_wav, audio_only=True)
    else:
        downloaded = _run_ytdlp_download(
            [
                "-f", "bestaudio/best[height<=480]/best",
                "--download-sections", f"*{p_start:.2f}-{p_end:.2f}",
                "-o", out_tpl,
            ],
            src_url,
            work,
            f"{prefix}.*",
            min_bytes=1024,
        )
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(downloaded),
            "-vn", "-ac", "1", "-ar", "16000",
            str(aud_wav),
        ], check=True)

    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    segments, _ = model.transcribe(str(aud_wav), vad_filter=True)

    cues = []
    for seg in segments:
        txt = seg.text.strip()
        if txt:
            cues.append({
                "start": round(p_start + float(seg.start), 2),
                "end": round(p_start + max(float(seg.start) + 0.45, float(seg.end)), 2),
                "text": txt,
            })
    if not cues:
        cues = [{"start": p_start, "end": min(p_end, p_start + 4.0), "text": "..."}]

    out_json = work / f"asr_part_{part_num}.json"
    out_json.write_text(json.dumps({"part": part_num, "cues": cues}, ensure_ascii=False), encoding="utf-8")


def run_preview_clip_part(manifest: dict, work: Path):
    """Downloads a 20s 480p clip via yt-dlp, remuxes faststart H.264/AAC, and uploads to HF Vault."""
    hf_token = os.getenv("HF_TOKEN", "").strip()
    hf_repo = os.getenv("HF_VAULT_REPO", "").strip()
    if not (hf_token and hf_repo):
        raise RuntimeError("Missing HF_TOKEN or HF_VAULT_REPO for preview clip upload.")

    source_url = str(manifest.get("sourceUrl") or "").strip()
    raw_key = str(manifest.get("previewKey") or manifest.get("jobId") or "preview")
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "", raw_key)[:48] or "preview"
    start_sec = max(0.0, float(manifest.get("startSec") or 0.0))
    end_sec = max(start_sec + 5.0, min(start_sec + 25.0, float(manifest.get("endSec") or (start_sec + 20.0))))

    raw_prefix = "preview_raw"
    out_mp4 = work / "preview_clip.mp4"
    fmt = "bestvideo[height<=480][vcodec^=avc1]+bestaudio[acodec^=mp4a]/best[height<=480][ext=mp4]/best[height<=480]/best"
    downloaded = _run_ytdlp_download(
        [
            "-f", fmt,
            "--merge-output-format", "mp4",
            "--download-sections", f"*{start_sec:.2f}-{end_sec:.2f}",
            "--force-keyframes-at-cuts",
            "-o", str(work / f"{raw_prefix}.%(ext)s"),
        ],
        source_url,
        work,
        f"{raw_prefix}.*",
        min_bytes=4096,
    )

    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(downloaded),
        "-t", "20",
        "-vf", "scale='min(854,iw)':-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)

    from huggingface_hub import HfApi
    vault_path = f"previews/{safe_key}.mp4"
    api = HfApi(token=hf_token)
    api.upload_file(
        path_or_fileobj=str(out_mp4),
        path_in_repo=vault_path,
        repo_id=hf_repo,
        repo_type="dataset",
        commit_message=f"Upload 20s preview clip {safe_key}",
    )
    meta = {
        "ok": True,
        "preview_key": safe_key,
        "vault_path": vault_path,
        "size_bytes": out_mp4.stat().st_size,
        "start_sec": round(start_sec, 2),
        "end_sec": round(end_sec, 2),
    }
    (work / "preview_done.json").write_text(json.dumps(meta), encoding="utf-8")


async def synth_part_edge_tts(
    lines: list[dict], voice: str, rate_str: str, work: Path, pitch_str: str = "+0Hz"
) -> list[Path]:
    sem = asyncio.Semaphore(12)

    async def one(idx: int, text: str) -> Path:
        out_mp3 = work / f"line_{idx:04d}.mp3"
        clean = text.strip() or "။"
        async with sem:
            for attempt in range(3):
                try:
                    comm = edge_tts.Communicate(text=clean, voice=voice, rate=rate_str, pitch=pitch_str)
                    chunks = [c["data"] async for c in comm.stream() if c["type"] == "audio"]
                    if chunks:
                        out_mp3.write_bytes(b"".join(chunks))
                        return out_mp3
                except Exception:
                    await asyncio.sleep(0.4 * (attempt + 1))
        # Silent fallback so 1 transient Microsoft hiccup never kills a 6-hour render
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
            "-t", "0.8", str(out_mp3),
        ], check=True)
        return out_mp3

    return await asyncio.gather(*(one(i, ln["text"]) for i, ln in enumerate(lines)))


def fmt_ass_time(sec: float) -> str:
    s = max(0.0, sec)
    return f"{int(s // 3600)}:{int((s % 3600) // 60):02d}:{s % 60:05.2f}"


def hex_to_ass_color(hex_str: str) -> str:
    h = hex_str.lstrip("#")
    if len(h) != 6:
        return "&H00FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b.upper()}{g.upper()}{r.upper()}"


def maybe_run_rvc(mixed_wav: Path, cfg: dict, work: Path) -> Path:
    rvc_cfg = cfg.get("rvc") or {}
    if not rvc_cfg.get("enabled"):
        return mixed_wav
    model_name = (rvc_cfg.get("modelName") or "my_voice").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    hf_repo = os.getenv("HF_VAULT_REPO", "").strip()
    if not (hf_token and hf_repo):
        return mixed_wav
    try:
        from huggingface_hub import hf_hub_download
        from rvc_python.infer import RVCInference

        pth_path = hf_hub_download(repo_id=hf_repo, filename=f"rvc/{model_name}.pth", repo_type="dataset", token=hf_token)
        idx_path = ""
        try:
            idx_path = hf_hub_download(repo_id=hf_repo, filename=f"rvc/{model_name}.index", repo_type="dataset", token=hf_token)
        except Exception:
            pass

        rvc_out = work / "mixed_audio_rvc.wav"
        rvc = RVCInference(device="cpu")
        rvc.load_model(pth_path, version="v2", index_path=idx_path)
        rvc.set_params(
            f0method="pm",
            f0up_key=int(rvc_cfg.get("pitch", 0)),
            index_rate=float(rvc_cfg.get("indexRate", 0.70)),
            protect=float(rvc_cfg.get("protect", 0.35)),
            rms_mix_rate=0.25,
        )
        rvc.infer_file(str(mixed_wav), str(rvc_out))
        if rvc_out.exists() and rvc_out.stat().st_size > 1000:
            return rvc_out
    except Exception as e:
        print(f"RVC skipped (falling back to pure Edge-TTS): {e}")
    return mixed_wav


def main():
    part_num = str(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "render"
    work = Path("work")
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    if mode == "preview":
        run_preview_clip_part(manifest, work)
        return

    part_spec = manifest["parts"][part_num]

    if mode == "asr":
        run_auto_asr_part(manifest, part_spec, part_num, work)
        return

    cfg = manifest.get("config", {})
    lines = part_spec.get("lines", [])

    # 1. Fast 12-Stream Parallel Edge-TTS
    target_lang = cfg.get("targetLanguage") or cfg.get("stage3Language") or "my"
    default_voice = "en-US-GuyNeural" if target_lang == "en" else "my-MM-ThihaNeural"
    default_speed = 1.10 if target_lang == "en" else 1.33
    voice = cfg.get("voice") or cfg.get("edgeVoice") or default_voice
    speed = max(0.75, min(1.60, float(cfg.get("voiceSpeed", default_speed))))
    rate_str = f"{int(round((speed - 1.0) * 100)):+d}%"
    try:
        pitch_hz = max(-50, min(50, int(round(float(cfg.get("voicePitch", 0) or 0)))))
    except (TypeError, ValueError):
        pitch_hz = 0
    pitch_str = f"{pitch_hz:+d}Hz"
    mp3_files = asyncio.run(synth_part_edge_tts(lines, voice, rate_str, work, pitch_str))

    # 2. Probe Exact TTS Durations -> 0.50x-1.50x Speed Sync & Single-Line ASS Subtitles
    segments, ass_events, cat_audio = [], [], []
    cursor = 0.0
    for idx, mp3_path in enumerate(mp3_files):
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp3_path)],
            capture_output=True, text=True,
        )
        tts_dur = max(0.35, float(pr.stdout.strip() or 1.5))
        ln = lines[idx]
        s_start = float(ln["start"])
        s_end = max(s_start + 0.4, float(ln["end"]))
        src_span = s_end - s_start
        rate = min(1.50, max(0.50, src_span / tts_dur))
        slot_dur = max(tts_dur, src_span / 1.50) if (src_span / tts_dur) > 1.50 else tts_dur

        segments.append({"srcStart": s_start, "srcEnd": s_end, "rate": round(rate, 4), "slotDur": round(slot_dur, 4)})
        padded_wav = work / f"pad_{idx:04d}.wav"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path),
            "-af", f"apad=whole_dur={slot_dur:.3f}", "-ar", "48000", "-ac", "2", str(padded_wav),
        ], check=True)
        cat_audio.append(f"file '{padded_wav.resolve().as_posix()}'")
        clean_sub = ln["text"].replace("\n", " ").replace("{", "(").replace("}", ")")
        ass_events.append(f"Dialogue: 0,{fmt_ass_time(cursor)},{fmt_ass_time(cursor + tts_dur)},Default,,0,0,0,,{clean_sub}")
        cursor += slot_dur

    aud_list = work / "aud_list.txt"
    aud_list.write_text("\n".join(cat_audio), encoding="utf-8")
    mixed_wav = work / "mixed_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", str(aud_list), "-c:a", "pcm_s16le", str(mixed_wav),
    ], check=True)

    # Optional Whole-Part RVC v2 Voice Conversion
    final_audio = maybe_run_rvc(mixed_wav, cfg, work)

    # 3. Acquire ONLY This 10-Min Slice (HF Vault for Manual Upload, yt-dlp for Link Fetch)
    p_start = max(0.0, float(part_spec.get("partStartSec", 0)))
    p_end = float(part_spec.get("partEndSec", p_start + 600))
    dl_start = max(0.0, p_start - 2.0)
    dl_end = p_end + 5.0
    max_h = 1080 if cfg.get("resolution", "1080p") == "1080p" else 720
    src_prefix = "slice"
    src_url = str(manifest.get("sourceUrl") or "").strip()
    if src_url.startswith("vault://"):
        vault_src = _download_vault_source_cached(src_url, work)
        src_mp4 = _slice_local_video_with_ffmpeg(
            vault_src,
            dl_start,
            dl_end,
            work / f"{src_prefix}.mp4",
            audio_only=False,
        )
    else:
        fmt = f"bestvideo[height<={max_h}][vcodec^=avc1]+bestaudio[acodec^=mp4a]/best[height<={max_h}][ext=mp4]/best[height<={max_h}]/best"
        src_mp4 = _run_ytdlp_download(
            [
                "-f", fmt,
                "--merge-output-format", "mp4",
                "--download-sections", f"*{dl_start:.2f}-{dl_end:.2f}",
                "--force-keyframes-at-cuts",
                "-o", str(work / f"{src_prefix}.%(ext)s"),
            ],
            src_url,
            work,
            f"{src_prefix}.*",
            min_bytes=4096,
        )

    # 4. FFmpeg Compositor (1:1 Parity with Frontend Calibration Studio)
    def clamp_f(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    out_w = 1920 if cfg.get("resolution", "1080p") == "1080p" else 1280
    out_h = 1080 if cfg.get("resolution", "1080p") == "1080p" else 720
    if cfg.get("ratio") == "9:16":
        out_w, out_h = (1080, 1920) if cfg.get("resolution", "1080p") == "1080p" else (720, 1280)

    fps = int(cfg.get("fps") or cfg.get("exportFps") or 24)
    bitrate = "3800k" if cfg.get("resolution", "1080p") == "1080p" else "2200k"
    flip = bool(cfg["mirrorFlip"]) if "mirrorFlip" in cfg else bool(cfg.get("flip", True))
    zoom = max(0.8, min(2.0, float(cfg.get("zoom", 109)) / 100.0))
    off_x = clamp_f(float(cfg["panX"] if "panX" in cfg else cfg.get("offsetX", 3)), -100.0, 100.0)
    off_y = clamp_f(float(cfg["panY"] if "panY" in cfg else cfg.get("offsetY", -16)), -100.0, 100.0)
    fit_mode = str(cfg.get("fitMode", "fit"))
    canvas_bg_mode = str(cfg.get("canvasBgMode", "blur"))

    # Pro Color Grade math mirroring src/utils/studio.ts -> computeEffectiveColorGrade()
    strength = clamp_f(float(cfg.get("colorStrength", 100)), 0.0, 180.0) / 100.0
    exposure = clamp_f(float(cfg.get("exposure", 0)), -100.0, 100.0) * strength
    highlights = clamp_f(float(cfg.get("highlights", 0)), -100.0, 100.0) * strength
    shadows = clamp_f(float(cfg.get("shadows", 0)), -100.0, 100.0) * strength
    temperature = clamp_f(float(cfg.get("temperature", 0)), -100.0, 100.0) * strength
    tint = clamp_f(float(cfg.get("tint", 0)), -100.0, 100.0) * strength
    sharpen = clamp_f(float(cfg.get("sharpen", 12)), 0.0, 100.0) * min(1.5, strength)
    vignette = clamp_f(float(cfg.get("vignette", 0)), 0.0, 100.0) * min(1.5, strength)
    fade = clamp_f(float(cfg.get("fade", 0)), 0.0, 100.0) * min(1.5, strength)
    skin_protect = bool(cfg.get("skinProtect", True))

    base_b = clamp_f(float(cfg.get("brightness", 90)), 50.0, 160.0) / 100.0
    base_c = clamp_f(float(cfg.get("contrast", 118)), 50.0, 180.0) / 100.0
    base_s = clamp_f(float(cfg.get("saturation", 118)), 0.0, 200.0) / 100.0
    raw_sat_delta = (base_s - 1.0) * strength
    sat_delta = raw_sat_delta * 0.7 if (skin_protect and raw_sat_delta > 0) else raw_sat_delta

    exposure_boost = exposure / 220.0
    hs_lift = shadows * 0.0012 - highlights * 0.0005
    eff_b = clamp_f(1.0 + (base_b - 1.0) * strength + exposure_boost + hs_lift, 0.35, 1.85)
    eff_c = clamp_f(1.0 + (base_c - 1.0) * strength - fade / 500.0 + sharpen / 900.0, 0.4, 2.05)
    eff_s = clamp_f(1.0 + sat_delta, 0.0, 2.2)
    ff_b = clamp_f(eff_b - 1.0, -0.6, 0.6)

    temp_norm = clamp_f(temperature / 100.0, -1.0, 1.0)
    tint_norm = clamp_f(tint / 100.0, -1.0, 1.0)
    sh_norm = clamp_f(shadows / 100.0, -1.0, 1.0)
    hi_norm = clamp_f(highlights / 100.0, -1.0, 1.0)
    rs = clamp_f(sh_norm * 0.14 + temp_norm * 0.08, -0.5, 0.5)
    gs = clamp_f(sh_norm * 0.14 - tint_norm * 0.10, -0.5, 0.5)
    bs = clamp_f(sh_norm * 0.14 - temp_norm * 0.10, -0.5, 0.5)
    rh = clamp_f(hi_norm * 0.16 + temp_norm * 0.14, -0.5, 0.5)
    gh = clamp_f(hi_norm * 0.16 - tint_norm * 0.10, -0.5, 0.5)
    bh = clamp_f(hi_norm * 0.16 - temp_norm * 0.14, -0.5, 0.5)

    grade_filters = [f"eq=brightness={ff_b:.3f}:contrast={eff_c:.3f}:saturation={eff_s:.3f}"]
    if abs(rs) + abs(gs) + abs(bs) + abs(rh) + abs(gh) + abs(bh) > 0.005:
        grade_filters.append(f"colorbalance=rs={rs:.3f}:gs={gs:.3f}:bs={bs:.3f}:rh={rh:.3f}:gh={gh:.3f}:bh={bh:.3f}")
    if fade > 1.0:
        black_lift = min(0.25, (fade / 100.0) * 0.18)
        grade_filters.append(f"curves=all='0/{black_lift:.3f} 1/1'")
    if sharpen > 1.0:
        amt = min(2.0, (sharpen / 100.0) * 1.4)
        grade_filters.append(f"unsharp=5:5:{amt:.2f}:5:5:0.0")
    if vignette > 1.0:
        import math
        angle = math.pi / (6.5 - min(4.2, (vignette / 100.0) * 4.0))
        grade_filters.append(f"vignette=angle={angle:.3f}")
    if cfg.get("colorLut") == "custom-cube" and (work / "lut.cube").exists():
        grade_filters.append("lut3d=file=work/lut.cube")

    grade_chain = ",".join(grade_filters)

    fc, cat_v = [], []
    for idx, seg in enumerate(segments):
        s0 = max(0.0, seg["srcStart"] - dl_start)
        s1 = max(s0 + 0.1, seg["srcEnd"] - dl_start)
        rate, slot_dur = seg["rate"], seg["slotDur"]
        hold_sec = max(0.0, round(slot_dur - ((s1 - s0) / rate), 3))
        ch = f"[0:v]trim=start={s0:.3f}:end={s1:.3f},setpts=(PTS-STARTPTS)/{rate:.4f}"
        if hold_sec > 0.02:
            ch += f",tpad=stop_mode=clone:stop_duration={hold_sec:.3f}"
        ch += f",trim=duration={slot_dur:.3f},setpts=PTS-STARTPTS"
        if flip:
            ch += ",hflip"
        ch += f"[s{idx}]"
        fc.append(ch)
        cat_v.append(f"[s{idx}]")

    fc.append(f"{''.join(cat_v)}concat=n={len(segments)}:v=1:a=0[vcat]")

    scaled_w = max(2, int(round(out_w * zoom / 2) * 2))
    scaled_h = max(2, int(round(out_h * zoom / 2) * 2))
    pan_shift_x = int(round((off_x / 100.0) * out_w * 0.35))
    pan_shift_y = int(round((off_y / 100.0) * out_h * 0.35))

    if fit_mode == "fill":
        fw = max(out_w, scaled_w)
        fh = max(out_h, scaled_h)
        cx = max(0, min(fw - out_w, int(round(((fw - out_w) / 2.0) * (1.0 - off_x / 100.0)))))
        cy = max(0, min(fh - out_h, int(round(((fh - out_h) / 2.0) * (1.0 - off_y / 100.0)))))
        fc.append(
            f"[vcat]fps={fps},scale={fw}:{fh}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}:{cx}:{cy},{grade_chain}[vgraded]"
        )
    else:
        if canvas_bg_mode == "blur":
            fc.append(f"[vcat]fps={fps},split=2[vf_src][vb_src]")
            fc.append(
                f"[vb_src]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                f"crop={out_w}:{out_h},gblur=sigma=22,eq=brightness=-0.08[vbg]"
            )
            fc.append(
                f"[vf_src]scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=decrease[vfg]"
            )
        else:
            fc.append(
                f"[vcat]fps={fps},scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=decrease[vfg]"
            )
            fc.append(f"color=c=black:s={out_w}x{out_h}:r={fps}[vbg]")
        fc.append(
            f"[vbg][vfg]overlay=(W-w)/2+{pan_shift_x}:(H-h)/2+{pan_shift_y}:shortest=1,"
            f"{grade_chain}[vgraded]"
        )
    cur = "[vgraded]"

    # Bottom Blur Band + B1 / B2 Extra Boxes (Gaussian or Mosaic + True Feather Alpha)
    blur_style = str(cfg.get("blurStyle", "gaussian"))
    bb = cfg.get("bottomBlur") or cfg.get("blurBand") or {}
    blur_enabled = bool(bb["enabled"]) if "enabled" in bb else bool(cfg.get("blurEnabled", True))

    blur_boxes = []
    if blur_enabled and int(bb.get("intensity", 15)) > 0:
        blur_boxes.append({
            "x": 0.0,
            "y": float(bb.get("y", 82)),
            "w": 100.0,
            "h": float(bb.get("height", 13)),
            "sigma": int(bb.get("intensity", 15)),
            "feather": float(bb.get("feather", 55)),
            "is_band": True,
        })

    extra_candidates = []
    for k in ("extraBlur1", "extraBlur2"):
        if isinstance(cfg.get(k), dict):
            extra_candidates.append(cfg[k])
    if not extra_candidates and isinstance(cfg.get("extraBlurBoxes"), list):
        extra_candidates = cfg["extraBlurBoxes"]
    for ex in extra_candidates:
        if ex.get("enabled") and int(ex.get("intensity", 0)) > 0:
            blur_boxes.append({
                "x": float(ex.get("x", 4)),
                "y": float(ex.get("y", 4)),
                "w": float(ex.get("width", 18)),
                "h": float(ex.get("height", 10)),
                "sigma": int(ex.get("intensity", 14)),
                "feather": float(ex.get("feather", 50)),
                "is_band": False,
            })

    for b_idx, box in enumerate(blur_boxes):
        bx = max(0, min(out_w - 8, int(round((box["x"] / 100.0) * out_w))))
        by = max(0, min(out_h - 8, int(round((box["y"] / 100.0) * out_h))))
        bw = max(8, min(out_w - bx, int(round((box["w"] / 100.0) * out_w))))
        bh = max(8, min(out_h - by, int(round((box["h"] / 100.0) * out_h))))
        sigma = max(4, int(box["sigma"]))
        feather_pct = clamp_f(box["feather"], 0.0, 100.0)

        if blur_style == "mosaic":
            block = max(6, min(28, int(round(sigma * 0.85))))
            dw = max(2, bw // block)
            dh = max(2, bh // block)
            fx_core = f"scale={dw}:{dh}:flags=neighbor,scale={bw}:{bh}:flags=neighbor"
        else:
            fx_core = f"gblur=sigma={sigma}"

        if feather_pct > 2.0:
            if box["is_band"]:
                f_px = max(2, int(round((feather_pct / 100.0) * bh * 0.45)))
                alpha_expr = f"255*min(1\\,min(Y/{f_px}\\,(H-1-Y)/{f_px}))"
            else:
                fx_px = max(2, int(round((feather_pct / 100.0) * bw * 0.35)))
                fy_px = max(2, int(round((feather_pct / 100.0) * bh * 0.35)))
                alpha_expr = f"255*min(1\\,min(min(X\\,W-1-X)/{fx_px}\\,min(Y\\,H-1-Y)/{fy_px}))"
            fx_core += f",format=yuva420p,geq=lum='lum(X\\,Y)':cb='cb(X\\,Y)':cr='cr(X\\,Y)':a='{alpha_expr}'"

        nxt = f"[vb{b_idx}]"
        fc.append(
            f"{cur}split=2[b{b_idx}][t{b_idx}];"
            f"[t{b_idx}]crop={bw}:{bh}:{bx}:{by},{fx_core}[bl{b_idx}];"
            f"[b{b_idx}][bl{b_idx}]overlay={bx}:{by}{nxt}"
        )
        cur = nxt

    # Custom Font / Default Font ASS Subtitles (Canonical + Legacy Keys & CapCut Styles)
    sub_cfg = cfg.get("subtitle", {})
    custom_font = cfg.get("customFont") or {}
    default_font = "Inter" if target_lang == "en" else "Noto Sans Myanmar"
    sub_font_choice = cfg.get("subtitleFontFamily") or sub_cfg.get("fontFamily", default_font)
    font_name = (
        custom_font.get("name")
        if custom_font.get("enabled") and custom_font.get("name") and sub_font_choice == "Custom"
        else None
    ) or (default_font if sub_font_choice == "Custom" else sub_font_choice)

    sub_preset = str(cfg.get("subtitlePreset") or sub_cfg.get("preset") or "classic-white")
    sub_size = float(cfg.get("subtitleFontSize", sub_cfg.get("fontSize", 16)))
    font_px = max(24, int(round(sub_size * (out_w / 640.0) * 1.30)))
    primary_col = hex_to_ass_color(str(cfg.get("subtitleColor") or sub_cfg.get("color", "#ffffff")))
    bold_on = bool(cfg["subtitleBold"]) if "subtitleBold" in cfg else bool(sub_cfg.get("bold", True))
    bold_flag = -1 if bold_on else 0
    outline_on = bool(cfg["subtitleOutline"]) if "subtitleOutline" in cfg else bool(sub_cfg.get("outline", True))
    outline_w = int(round(float(cfg.get("subtitleOutlineWidth", 3 if outline_on else 0))))
    shadow_px = int(round(float(cfg.get("subtitleShadow", 2 if outline_on else 0))))
    default_bg = 80 if sub_preset == "tiktok-pill" else (65 if sub_preset == "cinema-box" else 0)
    bg_opacity = clamp_f(float(cfg.get("subtitleBgOpacity", default_bg)), 0.0, 100.0)
    spacing = float(cfg.get("subtitleLetterSpacing", 0)) * 0.6

    if bg_opacity > 1.0:
        ass_alpha = int(round((1.0 - bg_opacity / 100.0) * 255))
        border_style = 3
        outline_col = f"&H{ass_alpha:02X}000000"
        back_col = f"&H{ass_alpha:02X}000000"
        eff_outline = max(outline_w, 8)
        eff_shadow = 0
    else:
        border_style = 1
        outline_col = "&H00000000"
        back_col = "&H8022E54A" if sub_preset == "neon-glow" else "&H80000000"
        eff_outline = max(0, outline_w)
        eff_shadow = max(0, shadow_px)

    lock_blur = (
        bool(cfg["lockToBlurZone"]) if "lockToBlurZone" in cfg else bool(sub_cfg.get("lockToBlurZone", True))
    ) and blur_enabled
    manual_y = float(cfg.get("subtitleManualY", sub_cfg.get("yOffsetPct", 91)))
    center_y_pct = (float(bb.get("y", 82)) + float(bb.get("height", 13)) / 2.0) if lock_blur else manual_y
    margin_v = max(16, int(round(((100.0 - center_y_pct) / 100.0) * out_h - (font_px * 0.5))))

    ass_path = work / "subs.ass"
    ass_text = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {out_w}\nPlayResY: {out_h}\nWrapStyle: 2\n"
        f"[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,{font_name},{font_px},{primary_col},{outline_col},{back_col},{bold_flag},0,0,0,100,100,{spacing:.1f},0,{border_style},{eff_outline},{eff_shadow},2,40,40,{margin_v},1\n"
        f"[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
        + "\n".join(ass_events)
    )
    ass_path.write_text(ass_text, encoding="utf-8")
    fc.append(f"{cur}ass='{ass_path.as_posix()}'[vsub]")
    cur = "[vsub]"

    # Upper-Right Static PNG Logo Overlay (Never Mirrored)
    logo_path = work / "logo.png"
    logo_cfg = cfg.get("logo", {})
    extra_inputs = []
    if logo_path.exists() and logo_cfg.get("enabled", True):
        extra_inputs = ["-i", str(logo_path)]
        lg_w = max(24, int(round((float(logo_cfg.get("sizePct", 8)) / 100.0) * out_w)))
        lg_alpha = max(0.1, min(1.0, float(logo_cfg.get("opacityPct", 85)) / 100.0))
        mx = int(round((float(logo_cfg.get("marginRightPct", 3)) / 100.0) * out_w))
        my = int(round((float(logo_cfg.get("marginTopPct", 3)) / 100.0) * out_h))
        fc.append(f"[2:v]scale={lg_w}:-1,format=rgba,colorchannelmixer=aa={lg_alpha:.2f}[lg];{cur}[lg]overlay=W-w-{mx}:{my}[vout]")
    else:
        fc.append(f"{cur}null[vout]")

    out_mp4 = work / f"out_part_{part_num}.mp4"
    cmd_ff = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "4",
        "-i", str(src_mp4), "-i", str(final_audio), *extra_inputs,
        "-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "superfast", "-b:v", bitrate, "-maxrate", "4500k", "-bufsize", "8000k",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.run(cmd_ff, check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        part_arg = str(sys.argv[1]) if len(sys.argv) > 1 else "1"
        mode_arg = str(sys.argv[2]) if len(sys.argv) > 2 else "render"
        try:
            work_dir = Path("work")
            work_dir.mkdir(parents=True, exist_ok=True)
            err_payload = {
                "part": part_arg,
                "mode": mode_arg,
                "error": str(exc)[:400],
            }
            (work_dir / "runner_error.json").write_text(json.dumps(err_payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        print(f"RUNNER_ERROR [{mode_arg} part={part_arg}]: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
