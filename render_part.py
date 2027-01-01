import os
import sys
import json
import asyncio
import subprocess
from pathlib import Path
import edge_tts


def run_auto_asr_part(manifest: dict, part_spec: dict, part_num: str, work: Path):
    """Generates exact millisecond .SRT cues via CPU faster-whisper (int8) when video has no captions."""
    from faster_whisper import WhisperModel

    p_start = max(0.0, float(part_spec.get("partStartSec", 0)))
    p_end = float(part_spec.get("partEndSec", p_start + 600))
    aud_mp3 = work / f"asr_slice_{part_num}.mp3"

    cmd = [
        "yt-dlp", "--no-playlist", "-x", "--audio-format", "mp3",
        "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000",
        "--download-sections", f"*{p_start:.2f}-{p_end:.2f}",
        "-o", str(aud_mp3),
    ]
    if (work / "cookies.txt").exists():
        cmd.extend(["--cookies", str(work / "cookies.txt")])
    cmd.append(manifest["sourceUrl"])
    subprocess.run(cmd, check=True)

    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    segments, _ = model.transcribe(str(aud_mp3), vad_filter=True)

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


async def synth_part_edge_tts(lines: list[dict], voice: str, rate_str: str, work: Path) -> list[Path]:
    sem = asyncio.Semaphore(12)

    async def one(idx: int, text: str) -> Path:
        out_mp3 = work / f"line_{idx:04d}.mp3"
        clean = text.strip() or "။"
        async with sem:
            for attempt in range(3):
                try:
                    comm = edge_tts.Communicate(text=clean, voice=voice, rate=rate_str)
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
    voice = cfg.get("edgeVoice") or default_voice
    speed = max(0.75, min(1.60, float(cfg.get("voiceSpeed", default_speed))))
    rate_str = f"{int(round((speed - 1.0) * 100)):+d}%"
    mp3_files = asyncio.run(synth_part_edge_tts(lines, voice, rate_str, work))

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

    # 3. Download ONLY This 10-Min Slice via yt-dlp (+2s / +5s padding)
    p_start = max(0.0, float(part_spec.get("partStartSec", 0)))
    p_end = float(part_spec.get("partEndSec", p_start + 600))
    dl_start = max(0.0, p_start - 2.0)
    dl_end = p_end + 5.0
    max_h = 1080 if cfg.get("resolution", "1080p") == "1080p" else 720
    src_mp4 = work / "slice.mp4"
    fmt = f"bestvideo[height<={max_h}][vcodec^=avc1]+bestaudio[acodec^=mp4a]/best[height<={max_h}]"
    cmd_dl = [
        "yt-dlp", "--no-playlist", "-f", fmt, "--merge-output-format", "mp4",
        "--download-sections", f"*{dl_start:.2f}-{dl_end:.2f}",
        "--force-keyframes-at-cuts", "-o", str(src_mp4),
    ]
    if (work / "cookies.txt").exists():
        cmd_dl.extend(["--cookies", str(work / "cookies.txt")])
    cmd_dl.append(manifest["sourceUrl"])
    subprocess.run(cmd_dl, check=True)

    # 4. FFmpeg Compositor
    out_w = 1920 if cfg.get("resolution", "1080p") == "1080p" else 1280
    out_h = 1080 if cfg.get("resolution", "1080p") == "1080p" else 720
    if cfg.get("ratio") == "9:16":
        out_w, out_h = (1080, 1920) if cfg.get("resolution", "1080p") == "1080p" else (720, 1280)

    fps = int(cfg.get("exportFps", 24))
    bitrate = "3800k" if cfg.get("resolution", "1080p") == "1080p" else "2200k"
    flip = bool(cfg.get("flip", True))
    zoom = max(0.5, float(cfg.get("zoom", 109)) / 100.0)
    off_x = max(-100.0, min(100.0, float(cfg.get("offsetX", 3))))
    off_y = max(-100.0, min(100.0, float(cfg.get("offsetY", -16))))
    brightness = (float(cfg.get("brightness", 90)) - 100.0) / 100.0
    contrast = float(cfg.get("contrast", 118)) / 100.0
    saturation = float(cfg.get("saturation", 118)) / 100.0

    scaled_w = max(out_w, int(round(out_w * zoom / 2) * 2))
    scaled_h = max(out_h, int(round(out_h * zoom / 2) * 2))
    crop_x = max(0, min(scaled_w - out_w, int(round(((scaled_w - out_w) / 2.0) * (1.0 + off_x / 100.0)))))
    crop_y = max(0, min(scaled_h - out_h, int(round(((scaled_h - out_h) / 2.0) * (1.0 + off_y / 100.0)))))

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
    fc.append(
        f"[vcat]fps={fps},scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=increase,"
        f"crop={out_w}:{out_h}:{crop_x}:{crop_y},"
        f"eq=brightness={brightness:.2f}:contrast={contrast:.2f}:saturation={saturation:.2f}[vgraded]"
    )
    cur = "[vgraded]"

    # Bottom Blur Band + B1 / B2 Extra Boxes
    blur_boxes = []
    bb = cfg.get("blurBand", {})
    if cfg.get("blurEnabled", True) and int(bb.get("intensity", 15)) > 0:
        blur_boxes.append({"x": 0, "y": bb.get("y", 82), "w": 100, "h": bb.get("height", 13), "sigma": bb.get("intensity", 15)})
    for ex in cfg.get("extraBlurBoxes", []):
        if ex.get("enabled") and int(ex.get("intensity", 0)) > 0:
            blur_boxes.append({"x": ex["x"], "y": ex["y"], "w": ex["width"], "h": ex["height"], "sigma": ex["intensity"]})

    for b_idx, box in enumerate(blur_boxes):
        bx = max(0, min(out_w - 8, int(round((float(box["x"]) / 100.0) * out_w))))
        by = max(0, min(out_h - 8, int(round((float(box["y"]) / 100.0) * out_h))))
        bw = max(8, min(out_w - bx, int(round((float(box["w"]) / 100.0) * out_w))))
        bh = max(8, min(out_h - by, int(round((float(box["h"]) / 100.0) * out_h))))
        sigma = max(4, int(box["sigma"]))
        nxt = f"[vb{b_idx}]"
        fc.append(
            f"{cur}split=2[b{b_idx}][t{b_idx}];"
            f"[t{b_idx}]crop={bw}:{bh}:{bx}:{by},gblur=sigma={sigma}[bl{b_idx}];"
            f"[b{b_idx}][bl{b_idx}]overlay={bx}:{by}{nxt}"
        )
        cur = nxt

    # Custom Font / Default Font ASS Subtitles (Locked to Blur Zone)
    sub_cfg = cfg.get("subtitle", {})
    custom_font = cfg.get("customFont", {})
    default_font = "Inter" if target_lang == "en" else "Noto Sans Myanmar"
    font_name = (custom_font.get("name") if custom_font.get("enabled") and custom_font.get("name") else None) or sub_cfg.get("fontFamily", default_font)
    font_px = max(24, int(round(float(sub_cfg.get("fontSize", 16)) * (out_w / 640.0) * 1.30)))
    primary_col = hex_to_ass_color(sub_cfg.get("color", "#ffffff"))
    bold_flag = -1 if sub_cfg.get("bold", True) else 0
    outline_px = 4 if sub_cfg.get("outline", True) else 0
    lock_blur = sub_cfg.get("lockToBlurZone", True) and cfg.get("blurEnabled", True)
    center_y_pct = (float(bb.get("y", 82)) + float(bb.get("height", 13)) / 2.0) if lock_blur else float(sub_cfg.get("yOffsetPct", 91))
    margin_v = max(16, int(round(((100.0 - center_y_pct) / 100.0) * out_h - (font_px * 0.5))))

    ass_path = work / "subs.ass"
    ass_text = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {out_w}\nPlayResY: {out_h}\nWrapStyle: 2\n"
        f"[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,{font_name},{font_px},{primary_col},&H00000000,&H80000000,{bold_flag},0,0,0,100,100,0,0,1,{outline_px},2,2,40,40,{margin_v},1\n"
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
    main()
