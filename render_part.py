import os
import re
import sys
import json
import zlib
import array
import struct
import shutil
import asyncio
import subprocess
from concurrent.futures import ThreadPoolExecutor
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
        # Fast keyframe stream-copy fallback (zero video re-encoding).
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_sec:.2f}",
            "-t", f"{span:.2f}",
            "-i", str(src_path),
            "-c", "copy", "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            str(out_path),
        ], check=True)
    return out_path


class SequentialFrameReader:
    """O(1)-memory streaming rawvideo frame reader that mimics Dub 5.tsx GOP streaming & frame reuse."""

    def __init__(self, src_mp4: Path, width: int, height: int, fps: int, need_scale: bool = False):
        self.src_mp4 = src_mp4
        self.width = max(2, int(width))
        self.height = max(2, int(height))
        self.fps = max(1, int(fps))
        self.need_scale = need_scale
        self.frame_bytes = (self.width * self.height * 3) // 2  # yuv420p
        self._proc: subprocess.Popen | None = None
        self._seek_sec = 0.0
        self._cur_idx = -1
        self._cur_buf = bytearray(self.frame_bytes)
        self._cur_mv = memoryview(self._cur_buf)
        self._tmp_buf = bytearray(self.frame_bytes)
        self._eof = False

    def _read_exact(self, buf: bytearray) -> bool:
        if self._proc is None or self._proc.stdout is None:
            return False
        mv = memoryview(buf)
        got = 0
        total = len(buf)
        while got < total:
            n = self._proc.stdout.readinto(mv[got:])
            if not n:
                return False
            got += n
        return True

    def _open_at(self, seek_sec: float) -> None:
        self.close()
        self._seek_sec = max(0.0, float(seek_sec))
        vf_parts = [f"fps={self.fps}"]
        if self.need_scale:
            vf_parts.append(f"scale={self.width}:{self.height}:flags=fast_bilinear")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2",
            "-ss", f"{self._seek_sec:.3f}",
            "-i", str(self.src_mp4),
            "-an", "-sn",
            "-vf", ",".join(vf_parts),
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._cur_idx = -1
        self._eof = False

    def _cur_time(self) -> float:
        return self._seek_sec + (self._cur_idx / self.fps)

    def get_frame_at(self, target_sec: float) -> memoryview | None:
        t = max(0.0, float(target_sec))
        # Re-seek if no decoder yet, target moved backward (overlapping cues), or large forward skip (>8s).
        if (
            self._proc is None
            or (self._cur_idx >= 0 and t < self._cur_time() - (0.5 / self.fps))
            or (self._cur_idx >= 0 and (t - self._cur_time()) > 8.0)
            or (self._cur_idx < 0 and (t - self._seek_sec) > 8.0)
        ):
            self._open_at(t)

        target_rel_idx = max(0, int(round((t - self._seek_sec) * self.fps)))
        if self._cur_idx == target_rel_idx and self._cur_idx >= 0:
            return self._cur_mv
        if self._eof:
            return self._cur_mv if self._cur_idx >= 0 else None

        while self._cur_idx < target_rel_idx:
            if not self._read_exact(self._tmp_buf):
                self._eof = True
                break
            # Swap references to avoid copying 3MB buffers per frame.
            self._cur_buf, self._tmp_buf = self._tmp_buf, self._cur_buf
            self._cur_mv = memoryview(self._cur_buf)
            self._cur_idx += 1

        return self._cur_mv if self._cur_idx >= 0 else None

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def stream_retimed_segments_to_stdin(
    src_mp4: Path,
    frame_w: int,
    frame_h: int,
    need_scale: bool,
    fps: int,
    segments: list[dict],
    dl_start: float,
    enc_stdin,
) -> int:
    """Streams exact retimed/held YUV420p frames sequentially into the single encoder FFmpeg stdin."""
    reader = SequentialFrameReader(src_mp4, frame_w, frame_h, fps, need_scale=need_scale)
    out_frame_idx = 0
    timeline_cursor = 0.0
    last_good: bytes | None = None
    try:
        for seg in segments:
            s0 = max(0.0, float(seg["srcStart"]) - dl_start)
            s1 = max(s0 + 0.05, float(seg["srcEnd"]) - dl_start)
            rate = max(0.1, float(seg["rate"]))
            slot_dur = max(0.04, float(seg["slotDur"]))
            timeline_cursor += slot_dur
            seg_end_frame = int(round(timeline_cursor * fps))
            n_out = max(1, seg_end_frame - out_frame_idx)

            for k in range(n_out):
                want_t = min(s1, s0 + (k / fps) * rate)
                frame = reader.get_frame_at(want_t)
                if frame is not None:
                    enc_stdin.write(frame)
                    last_good = frame
                elif last_good is not None:
                    enc_stdin.write(last_good)
                else:
                    # Safety fallback: mid-gray silence frame only if source starts completely empty.
                    enc_stdin.write(b"\x80" * reader.frame_bytes)
                out_frame_idx += 1
    except BrokenPipeError:
        pass
    finally:
        reader.close()
    return out_frame_idx


def _probe_and_pad_tts_cue(args: tuple[int, Path, dict, Path]) -> tuple[int, float, dict, Path]:
    idx, mp3_path, ln, work = args
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp3_path)],
        capture_output=True, text=True,
    )
    tts_dur = max(0.35, float(pr.stdout.strip() or 1.5))
    s_start = float(ln["start"])
    s_end = max(s_start + 0.4, float(ln["end"]))
    src_span = s_end - s_start
    rate = min(1.50, max(0.50, src_span / tts_dur))
    slot_dur = max(tts_dur + 0.08, src_span / 1.50) if (src_span / tts_dur) > 1.50 else (tts_dur + 0.08)
    padded_wav = work / f"pad_{idx:04d}.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path),
        "-af", f"apad=whole_dur={slot_dur:.3f}", "-ar", "48000", "-ac", "2", str(padded_wav),
    ], check=True)
    seg = {"srcStart": s_start, "srcEnd": s_end, "rate": round(rate, 4), "slotDur": round(slot_dur, 4)}
    return (idx, tts_dur, seg, padded_wav)


def compute_fast_blur_dims(w: int, h: int, sigma: float, min_dim: int = 8) -> tuple[int, int, float, int]:
    """Computes downscaled dimensions and scaled sigma for visually identical, ~10-16x faster CPU gblur."""
    ds = 4 if sigma >= 8.0 else (2 if sigma >= 4.0 else 1)
    if ds == 1 or min(w, h) < 24:
        return (w, h, max(0.5, sigma), 1)
    dw = max(min_dim, int(round(w / ds / 2.0) * 2))
    dh = max(min_dim, int(round(h / ds / 2.0) * 2))
    eff_ds_x = w / max(1.0, float(dw))
    eff_ds_y = h / max(1.0, float(dh))
    eff_ds = max(1.0, (eff_ds_x + eff_ds_y) * 0.5)
    return (dw, dh, max(0.8, sigma / eff_ds), ds)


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


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escapes a POSIX file/directory path for use inside an FFmpeg single-quoted filter option."""
    s = path.resolve().as_posix()
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _decode_sfnt_name_string(raw: bytes, platform_id: int, encoding_id: int) -> str:
    try:
        if platform_id == 3 or platform_id == 0:
            return raw.decode("utf-16-be", errors="ignore").strip("\x00 ").strip()
        if platform_id == 1 and encoding_id == 0:
            return raw.decode("mac_roman", errors="ignore").strip("\x00 ").strip()
        return raw.decode("latin-1", errors="ignore").strip("\x00 ").strip()
    except Exception:
        return ""


def read_sfnt_font_names(font_path: Path) -> tuple[str, str]:
    """Reads (family, subfamily) from a TTF/OTF file's binary SFNT 'name' table without external deps."""
    try:
        data = font_path.read_bytes()
        if len(data) < 12:
            return ("", "")
        sfnt_version, num_tables = struct.unpack_from(">IH", data, 0)
        if sfnt_version not in (0x00010000, 0x4F54544F, 0x74727565):  # TrueType, OTTO, 'true'
            return ("", "")
        name_offset = None
        name_len = 0
        for i in range(num_tables):
            rec_off = 12 + i * 16
            if rec_off + 16 > len(data):
                break
            tag = data[rec_off:rec_off + 4]
            if tag == b"name":
                _, tbl_off, tbl_len = struct.unpack_from(">III", data, rec_off + 4)
                name_offset, name_len = tbl_off, tbl_len
                break
        if name_offset is None or name_offset + 6 > len(data):
            return ("", "")
        _, count, string_offset = struct.unpack_from(">HHH", data, name_offset)
        storage = name_offset + string_offset
        if storage > len(data) or storage > name_offset + name_len:
            return ("", "")

        found: dict[int, str] = {}
        # Prefer Windows Unicode English (platform 3, enc 1/10, lang 0x0409), then any Unicode, then Mac Roman.
        def _rank(pid: int, eid: int, lid: int) -> int:
            if pid == 3 and eid in (1, 10) and lid == 0x0409:
                return 3
            if pid == 3 and eid in (1, 10):
                return 2
            if pid == 0:
                return 2
            if pid == 1 and eid == 0:
                return 1
            return 0

        ranks: dict[int, int] = {}
        for i in range(count):
            rec_off = name_offset + 6 + i * 12
            if rec_off + 12 > len(data):
                break
            pid, eid, lid, nid, length, offset = struct.unpack_from(">HHHHHH", data, rec_off)
            if nid not in (1, 2, 16, 17):
                continue
            r = _rank(pid, eid, lid)
            if r <= 0 or r < ranks.get(nid, 0):
                continue
            s_start = storage + offset
            s_end = s_start + length
            if s_end > len(data):
                continue
            decoded = _decode_sfnt_name_string(data[s_start:s_end], pid, eid)
            if decoded:
                found[nid] = decoded
                ranks[nid] = r

        family = found.get(16) or found.get(1) or ""
        subfamily = found.get(17) or found.get(2) or ""
        return (family, subfamily)
    except Exception:
        return ("", "")


def resolve_custom_font_for_ass(
    custom_font_cfg: dict,
    font_dirs: list[Path],
    fallback_font: str,
    requested_bold: bool,
) -> dict:
    """Finds the imported custom_font.* file, extracts its real internal family name for libass, and returns style metadata."""
    enabled = bool(custom_font_cfg.get("enabled", True))
    requested_name = str(custom_font_cfg.get("name") or "").strip().replace(",", " ")
    font_exts = (".ttf", ".otf", ".ttc", ".woff2", ".woff")

    matched_file: Path | None = None
    if enabled:
        for d in font_dirs:
            if not d or not d.exists():
                continue
            candidates = sorted(
                [p for p in d.glob("custom_font.*") if p.is_file() and p.suffix.lower() in font_exts and p.stat().st_size > 256],
                key=lambda p: (0 if p.suffix.lower() in (".ttf", ".otf") else 1, -p.stat().st_size),
            )
            if candidates:
                matched_file = candidates[0]
                break

    if matched_file is None:
        family = fallback_font
        return {
            "family": family,
            "style": "",
            "file": None,
            "fontsdir": None,
            "is_custom": False,
            "bold_flag": -1 if requested_bold else 0,
        }

    detected_family = ""
    detected_style = ""
    if shutil.which("fc-query"):
        try:
            proc = subprocess.run(
                ["fc-query", "--format=%{family[0]}\n%{style[0]}\n", str(matched_file)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines()]
                if lines and lines[0]:
                    detected_family = lines[0].split(",")[0].strip()
                if len(lines) > 1 and lines[1]:
                    detected_style = lines[1].split(",")[0].strip()
        except Exception:
            pass

    if not detected_family:
        sfnt_family, sfnt_style = read_sfnt_font_names(matched_file)
        if sfnt_family:
            detected_family = sfnt_family
        if not detected_style and sfnt_style:
            detected_style = sfnt_style

    final_family = (detected_family or requested_name or fallback_font).replace(",", " ").strip()
    style_lower = detected_style.lower()
    # Static Bold/Black/Heavy font files already carry bold glyph outlines; avoid libass faux double-bolding.
    is_static_bold = any(tok in style_lower for tok in ("bold", "black", "heavy", "extrabold", "semibold"))
    bold_flag = 0 if is_static_bold else (-1 if requested_bold else 0)

    return {
        "family": final_family,
        "style": detected_style,
        "file": matched_file,
        "fontsdir": matched_file.parent,
        "is_custom": True,
        "bold_flag": bold_flag,
    }



MYANMAR_CLAUSE_MARKERS = (
    "ပေမယ့်", "လိုက်တဲ့", "သွားတဲ့", "နေတဲ့", "ခဲ့တဲ့", "လာတဲ့",
    "ပြီး", "တဲ့", "တော့", "မှာ", "ကို", "နဲ့", "လို့", "ရင်", "တုန်း", "တွေ", "များ", "က",
)
MYANMAR_NUM_CLASSIFIER_PREFIXES = (
    "တစ်", "နှစ်", "သုံး", "လေး", "ငါး", "ခြောက်", "ခုနစ်", "ရှစ်", "ကိုး", "ဆယ်",
)
_EN_BREAK_AFTER_RE = re.compile(
    r"[,;:.!?—–-]$|^(?:and|but|so|or|when|while|after|before|because|that|who|which|until|then)$",
    re.IGNORECASE,
)


def strip_dubbing_tag_artifacts(text: str) -> str:
    """Removes leaked [#012 | ...], #012, and [00:01:02-00:01:06] artifacts while preserving numbers."""
    out = str(text or "")
    if not out:
        return ""
    out = re.sub(r"\[#?\d{1,4}\s*\|[^\]]*\]", " ", out)
    out = re.sub(r"\[#\d{1,4}\]", " ", out)
    out = re.sub(r"\(\s*#\d{1,4}\s*\)", " ", out)
    out = re.sub(
        r"\[\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:[.,]\d{1,3})?(?:\s*[-–—~]\s*\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:[.,]\d{1,3})?)?\]",
        " ",
        out,
    )
    out = re.sub(r"(^|[^\w])#\d{1,4}(?![0-9])", r"\1 ", out)
    out = re.sub(r"^\s*(?:\[\s*\d{1,4}\s*\]\s*)+", "", out)
    out = re.sub(r"^\s*[:|]+\s*", "", out)
    return re.sub(r"\s+", " ", out).strip()


def _is_myanmar_onset(ch: str) -> bool:
    return ("\u1000" <= ch <= "\u102A") or ch in ("\u103F", "\u104E")


def count_myanmar_syllables(text: str) -> int:
    """Counts spoken Myanmar syllables while skipping virama-stacked subscripts and asat codas."""
    s = str(text or "")
    count = 0
    for i, ch in enumerate(s):
        if not _is_myanmar_onset(ch):
            continue
        prev_ch = s[i - 1] if i > 0 else ""
        next_ch = s[i + 1] if i + 1 < len(s) else ""
        if prev_ch == "\u1039" or next_ch in ("\u103A", "\u1039"):
            continue
        count += 1
    return count


def compute_phrase_weights(phrases: list[str]) -> list[float]:
    if not phrases:
        return [1.0]
    raw_weights: list[float] = []
    for idx, p in enumerate(phrases):
        txt = (p or "").strip()
        is_last = idx == len(phrases) - 1
        if re.search(r"[\u1000-\u109F]", txt):
            mm_syl = count_myanmar_syllables(txt)
            pause_bonus = 1.5 if (not is_last and re.search(r"[၊။,;]", txt)) else 0.0
            raw_weights.append(max(2.0, mm_syl + pause_bonus))
        else:
            words = [w for w in txt.split() if w]
            syl = 0
            for w in words:
                clean_w = re.sub(r"[^a-z]", "", w.lower())
                trimmed = re.sub(r"(?:[^laeiouy]es|ed|e)$", "", clean_w)
                vowels = re.findall(r"[aeiouy]{1,2}", trimmed)
                syl += max(1, len(vowels))
            pause_bonus = 1.4 if (not is_last and re.search(r"[,;:]", txt)) else 0.0
            raw_weights.append(max(2.0, syl + pause_bonus))
    total = max(1.0, sum(raw_weights))
    return [w / total for w in raw_weights]


def split_myanmar_sentences_clean(raw: str) -> list[str]:
    clean = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not clean:
        return []
    sentences: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        buf.append(ch)
        if ch in ("။", "!", "?"):
            while i + 1 < n and clean[i + 1] in ("။", "!", "?", '"', "”"):
                i += 1
                buf.append(clean[i])
            trimmed = "".join(buf).strip()
            if trimmed:
                sentences.append(trimmed)
            buf = []
        i += 1
    rest = "".join(buf).strip()
    if rest:
        sentences.append(rest)
    return sentences


def split_myanmar_sentence_balanced(sentence: str, is_portrait: bool = False) -> list[str]:
    clean = re.sub(r"\s+", " ", str(sentence or "")).strip()
    if not clean:
        return []
    max_single_syl = 12 if is_portrait else 18
    min_chunk_syl = 4 if is_portrait else 5
    total_syl = count_myanmar_syllables(clean)
    if total_syl <= max_single_syl:
        return [clean]

    target_parts = min(10, max(2, (total_syl + max_single_syl - 1) // max_single_syl))
    syl_before = [0] * (len(clean) + 1)
    running = 0
    for i, ch in enumerate(clean):
        syl_before[i] = running
        if _is_myanmar_onset(ch):
            prev_ch = clean[i - 1] if i > 0 else ""
            next_ch = clean[i + 1] if i + 1 < len(clean) else ""
            if prev_ch != "\u1039" and next_ch not in ("\u103A", "\u1039"):
                running += 1
    syl_before[len(clean)] = running

    def is_clean_onset_at(idx: int) -> bool:
        if idx <= 0 or idx >= len(clean):
            return False
        ch, prev_ch = clean[idx], clean[idx - 1]
        next_ch = clean[idx + 1] if idx + 1 < len(clean) else ""
        if ch == " ":
            return True
        if re.match(r"[0-9A-Za-z]", ch) and re.match(r"[0-9A-Za-z.,]", prev_ch):
            return False
        if not _is_myanmar_onset(ch):
            return False
        return prev_ch != "\u1039" and next_ch not in ("\u103A", "\u1039")

    def breaks_protected_prefix(idx: int) -> bool:
        left = clean[max(0, idx - 8):idx]
        if any(left.endswith(p) for p in MYANMAR_NUM_CLASSIFIER_PREFIXES):
            return True
        return clean[idx - 1] in ("အ", "မ")

    candidates: list[tuple[int, int, int, bool]] = []
    for i in range(2, len(clean) - 2):
        ch, prev_ch = clean[i], clean[i - 1]
        if ch == " " or prev_ch in ("၊", ",", ";"):
            candidates.append((i, syl_before[i], 0, ch == " "))
            continue
        if not is_clean_onset_at(i) or breaks_protected_prefix(i):
            continue
        matched_clause = any(i >= len(m) and clean[i - len(m):i] == m for m in MYANMAR_CLAUSE_MARKERS)
        candidates.append((i, syl_before[i], 1 if matched_clause else 2, False))

    if not candidates:
        return [clean]

    parts: list[list] = []
    last_cut_idx = 0
    last_cut_syl = 0
    for p in range(1, target_parts):
        remaining = target_parts - p
        ideal_syl = (p / target_parts) * total_syl
        min_syl = last_cut_syl + min_chunk_syl
        max_syl = total_syl - remaining * min_chunk_syl
        if min_syl > max_syl:
            break
        best = None
        best_score = float("inf")
        for idx, syl_pos, prio, spaced in candidates:
            if idx <= last_cut_idx + 1 or syl_pos < min_syl or syl_pos > max_syl:
                continue
            score = abs(syl_pos - ideal_syl) + prio * 3.5
            if score < best_score:
                best_score = score
                best = (idx, syl_pos, spaced)
        if best is None:
            break
        cut_idx, cut_syl, spaced = best
        seg = clean[last_cut_idx:cut_idx].strip()
        if seg:
            parts.append([seg, spaced])
            last_cut_idx = cut_idx
            last_cut_syl = cut_syl

    tail = clean[last_cut_idx:].strip()
    if tail:
        parts.append([tail, False])

    # Orphan-merge pass: fold tiny fragments (< min_chunk_syl) into the shorter neighbor
    guard = 0
    while len(parts) > 1 and guard < 12:
        guard += 1
        tiny_idx = next(
            (idx for idx, item in enumerate(parts) if count_myanmar_syllables(item[0]) < min_chunk_syl),
            -1,
        )
        if tiny_idx == -1:
            break
        if tiny_idx == 0:
            sep = " " if parts[0][1] else ""
            parts[1] = [f"{parts[0][0]}{sep}{parts[1][0]}".strip(), parts[1][1]]
            parts.pop(0)
        elif tiny_idx == len(parts) - 1:
            sep = " " if parts[tiny_idx - 1][1] else ""
            parts[tiny_idx - 1] = [f"{parts[tiny_idx - 1][0]}{sep}{parts[tiny_idx][0]}".strip(), parts[tiny_idx][1]]
            parts.pop(tiny_idx)
        else:
            prev_syl = count_myanmar_syllables(parts[tiny_idx - 1][0])
            next_syl = count_myanmar_syllables(parts[tiny_idx + 1][0])
            if prev_syl <= next_syl:
                sep = " " if parts[tiny_idx - 1][1] else ""
                parts[tiny_idx - 1] = [f"{parts[tiny_idx - 1][0]}{sep}{parts[tiny_idx][0]}".strip(), parts[tiny_idx][1]]
            else:
                sep = " " if parts[tiny_idx][1] else ""
                parts[tiny_idx + 1] = [f"{parts[tiny_idx][0]}{sep}{parts[tiny_idx + 1][0]}".strip(), parts[tiny_idx + 1][1]]
            parts.pop(tiny_idx)

    return [p[0] for p in parts if p[0]]


def split_phrase_into_sub_parts(phrase_text: str, is_portrait: bool = False) -> list[str]:
    clean = strip_dubbing_tag_artifacts(re.sub(r"\s+", " ", str(phrase_text or "")).strip())
    if not clean:
        return []
    if re.search(r"[\u1000-\u109F]", clean):
        out: list[str] = []
        for sent in split_myanmar_sentences_clean(clean):
            out.extend(split_myanmar_sentence_balanced(sent, is_portrait))
        return out or [clean]

    words = clean.split(" ")
    max_single_chars = 18 if is_portrait else 26
    if len(words) <= 2 or (len(words) <= 3 and len(clean) <= max_single_chars):
        return [clean]

    words_per_part = 2.5 if is_portrait else 3.5
    min_step = 1 if len(words) < 4 else 2
    max_parts_by_step = max(2, len(words) // min_step)
    target_parts = min(14, max(2, min(max_parts_by_step, round(len(words) / words_per_part))))

    parts: list[str] = []
    cursor = 0
    for p in range(target_parts - 1):
        rem_parts = target_parts - p
        rem_words = len(words) - cursor
        if rem_words <= rem_parts:
            break
        ideal_step = round(rem_words / rem_parts)
        min_end = cursor + min_step
        max_end = len(words) - (rem_parts - 1) * min_step
        if min_end > max_end:
            break
        best_end = max(min_end, min(max_end, cursor + ideal_step))
        for offset in (0, 1):
            cands = [best_end] if offset == 0 else [best_end - 1, best_end + 1]
            hit = next(
                (i for i in cands if min_end <= i <= max_end and _EN_BREAK_AFTER_RE.search(words[i - 1])),
                None,
            )
            if hit is not None:
                best_end = hit
                break
        parts.append(" ".join(words[cursor:best_end]))
        cursor = best_end

    if cursor < len(words):
        tail_words = words[cursor:]
        if parts and len(tail_words) == 1 and len(words) >= 4:
            parts[-1] = f"{parts[-1]} {tail_words[0]}"
        else:
            parts.append(" ".join(tail_words))
    return [p for p in parts if p]


def compute_rms_aligned_sub_cue_spans(
    mp3_path: Path, phrases: list[str], total_dur_sec: float
) -> list[tuple[float, float, str]]:
    """Aligns split single-line sub-cues to 15ms RMS energy valleys (±0.25s) in synthesized TTS audio."""
    dur = max(0.2, float(total_dur_sec))
    if not phrases:
        return []
    if len(phrases) == 1:
        return [(0.0, dur, phrases[0])]

    weights = compute_phrase_weights(phrases)
    split_times: list[float] = []

    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(mp3_path),
                "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "pipe:1",
            ],
            capture_output=True,
            timeout=10,
        )
        raw = proc.stdout if proc.returncode == 0 else b""
        if len(raw) >= 640:
            samples = array.array("h")
            samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
            sr = 16000
            frame_dur = 0.015
            frame_samples = max(1, int(round(sr * frame_dur)))
            frame_count = max(1, (len(samples) + frame_samples - 1) // frame_samples)
            rms: list[float] = []
            energy_sum = 0.0
            for f in range(frame_count):
                s0 = f * frame_samples
                s1 = min(len(samples), s0 + frame_samples)
                cnt = max(1, s1 - s0)
                sq = 0.0
                for v in samples[s0:s1]:
                    nf = v / 32768.0
                    sq += nf * nf
                val = (sq / cnt) ** 0.5
                rms.append(val)
                energy_sum += val
            avg_rms = energy_sum / max(1, frame_count)
            if avg_rms > 0.001:
                min_seg = min(0.35, (dur / len(phrases)) * 0.5)
                cum_w = 0.0
                radius = 0.25
                for k in range(len(phrases) - 1):
                    cum_w += weights[k]
                    prev_t = 0.0 if k == 0 else split_times[-1]
                    min_t = prev_t + min_seg
                    rem = len(phrases) - 1 - k
                    max_t = max(min_t, dur - rem * min_seg)
                    expected_t = max(min_t, min(max_t, cum_w * dur))
                    sf = max(0, int(max(min_t, expected_t - radius) / frame_dur))
                    ef = min(frame_count - 1, int(min(max_t, expected_t + radius) / frame_dur) + 1)
                    best_t, best_score = expected_t, float("inf")
                    for f in range(sf, ef + 1):
                        cand_t = (f + 0.5) * frame_dur
                        if cand_t < min_t or cand_t > max_t:
                            continue
                        norm_e = rms[f] / avg_rms
                        dist_pen = (abs(cand_t - expected_t) / radius) * 0.30
                        score = norm_e + dist_pen
                        if score < best_score:
                            best_score = score
                            best_t = cand_t
                    split_times.append(best_t)
    except Exception:
        split_times = []

    if len(split_times) != len(phrases) - 1:
        cum_w = 0.0
        split_times = []
        for k in range(len(phrases) - 1):
            cum_w += weights[k]
            split_times.append(max(0.05, min(dur - 0.05, cum_w * dur)))

    spans: list[tuple[float, float, str]] = []
    cur_t = 0.0
    for k, text in enumerate(phrases):
        end_t = dur if k == len(phrases) - 1 else max(cur_t + 0.08, split_times[k])
        spans.append((cur_t, min(dur, end_t), text))
        cur_t = end_t
    return spans


def _smoothstep01(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def write_smoothstep_alpha_mask_png(
    path: Path, width: int, height: int, feather_pct: float, is_band: bool = True
) -> Path:
    """Writes a tiny 8-bit grayscale smoothstep feather alpha mask PNG using stdlib zlib/struct."""
    w = max(2, int(width))
    h = max(2, int(height))
    f_norm = max(0.0, min(1.0, float(feather_pct) / 100.0))

    rows = bytearray()
    if is_band:
        edge_frac = 0.0 if f_norm <= 0.005 else max(0.02, min(0.42, f_norm * 0.36))
        for y in range(h):
            ny = (y + 0.5) / h
            dist_y = min(ny, 1.0 - ny)
            alpha = int(round(_smoothstep01(dist_y / edge_frac) * 255.0)) if edge_frac > 0 else 255
            rows.append(0)  # PNG filter type None
            rows.extend([alpha] * w)
    else:
        min_dim = max(8.0, float(min(w, h)))
        feather_px = 0.0 if f_norm <= 0.005 else max(1.0, f_norm * min_dim * 0.42)
        edge_x = min(w * 0.46, feather_px) if feather_px > 0 else 0.0
        edge_y = min(h * 0.46, feather_px) if feather_px > 0 else 0.0
        ax_lut = [
            _smoothstep01(min(x + 0.5, w - (x + 0.5)) / edge_x) if edge_x > 0.5 else 1.0
            for x in range(w)
        ]
        for y in range(h):
            ay = _smoothstep01(min(y + 0.5, h - (y + 0.5)) / edge_y) if edge_y > 0.5 else 1.0
            rows.append(0)
            rows.extend(int(round(ax * ay * 255.0)) for ax in ax_lut)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)  # 8-bit grayscale
    idat = zlib.compress(bytes(rows), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def compute_video_encode_params(is_1080: bool, is_portrait: bool = False, fps: int = 24) -> dict[str, str]:
    """Computes balanced H.264 target bitrate, maxrate, and bufsize matching resolution & FPS."""
    fps_mult = 1.12 if int(fps or 24) >= 30 else 1.0
    if is_1080:
        base_k = 4000 if is_portrait else 3800
    else:
        base_k = 2300 if is_portrait else 2200
    target_k = int(round((base_k * fps_mult) / 100.0) * 100)
    maxrate_k = int(round((target_k * 1.25) / 100.0) * 100)
    bufsize_k = int(round((target_k * 2.15) / 100.0) * 100)
    return {
        "bitrate": f"{target_k}k",
        "maxrate": f"{maxrate_k}k",
        "bufsize": f"{bufsize_k}k",
    }


def normalize_audio_loudness(src_wav: Path, dst_wav: Path, target_lufs: float = -16.0) -> Path:
    """Broadcast -16 LUFS loudness normalization with safe fallback for ultra-short/silent audio."""
    try:
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-af", f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11,alimiter=limit=0.95",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(dst_wav),
        ], check=True)
        if dst_wav.exists() and dst_wav.stat().st_size > 1024:
            return dst_wav
    except Exception:
        pass
    return src_wav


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

    # 2. Parallel Probe Exact TTS Durations + Pad WAVs -> 0.50x-1.50x Speed Sync
    probe_tasks = [(idx, mp3_path, lines[idx], work) for idx, mp3_path in enumerate(mp3_files)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = sorted(pool.map(_probe_and_pad_tts_cue, probe_tasks), key=lambda r: r[0])

    segments, cue_timings, cat_audio = [], [], []
    cursor = 0.0
    for idx, tts_dur, seg, padded_wav in results:
        segments.append(seg)
        cat_audio.append(f"file '{padded_wav.resolve().as_posix()}'")
        cue_timings.append((mp3_files[idx], cursor, tts_dur, lines[idx]["text"]))
        cursor += float(seg["slotDur"])

    aud_list = work / "aud_list.txt"
    aud_list.write_text("\n".join(cat_audio), encoding="utf-8")
    mixed_wav = work / "mixed_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", str(aud_list), "-c:a", "pcm_s16le", str(mixed_wav),
    ], check=True)

    # Broadcast -16 LUFS Loudness Normalization before optional RVC v2 conversion
    norm_wav = normalize_audio_loudness(mixed_wav, work / "norm_audio.wav", target_lufs=-16.0)

    # Optional Whole-Part RVC v2 Voice Conversion
    final_audio = maybe_run_rvc(norm_wav, cfg, work)

    # 3. Acquire Source Video (Zero re-encode for HF Vault uploads — read directly via fast input seek!)
    p_start = max(0.0, float(part_spec.get("partStartSec", 0)))
    p_end = float(part_spec.get("partEndSec", p_start + 600))
    dl_start = max(0.0, p_start - 2.0)
    dl_end = p_end + 5.0
    max_h = 1080 if cfg.get("resolution", "1080p") == "1080p" else 720
    src_prefix = "slice"
    src_url = str(manifest.get("sourceUrl") or "").strip()
    if src_url.startswith("vault://"):
        src_mp4 = _download_vault_source_cached(src_url, work)
        dl_start = 0.0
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

    # Probe source dimensions once for 'original' ratio & fgCoversBox optimization
    src_w, src_h = 1920, 1080
    try:
        pr_dim = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json", str(src_mp4),
            ],
            capture_output=True, text=True,
        )
        streams = (json.loads(pr_dim.stdout or "{}").get("streams") or [])
        if streams:
            src_w = max(2, int(streams[0].get("width") or 1920))
            src_h = max(2, int(streams[0].get("height") or 1080))
    except Exception:
        pass

    ratio_mode = str(cfg.get("ratio") or "16:9").lower()
    is_1080 = cfg.get("resolution", "1080p") == "1080p"
    def to_even(val: float) -> int:
        return max(2, int(round(float(val) / 2.0) * 2))

    if ratio_mode == "9:16":
        out_w, out_h = (1080, 1920) if is_1080 else (720, 1280)
    elif ratio_mode == "original":
        src_aspect = src_w / max(1.0, float(src_h))
        short_edge = 1080.0 if is_1080 else 720.0
        max_long = 1920.0 if is_1080 else 1280.0
        if src_w >= src_h:
            cand_h = short_edge
            cand_w = cand_h * src_aspect
            if cand_w > max_long:
                cand_w = max_long
                cand_h = cand_w / src_aspect
        else:
            cand_w = short_edge
            cand_h = cand_w / src_aspect
            if cand_h > max_long:
                cand_h = max_long
                cand_w = cand_h * src_aspect
        out_w, out_h = to_even(cand_w), to_even(cand_h)
    else:
        out_w, out_h = (1920, 1080) if is_1080 else (1280, 720)

    fps = int(cfg.get("fps") or cfg.get("exportFps") or 24)
    enc_params = compute_video_encode_params(is_1080=is_1080, is_portrait=(out_h > out_w * 1.05), fps=fps)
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
    if sharpen > 15.0:
        amt = min(2.0, (sharpen / 100.0) * 1.4)
        grade_filters.append(f"unsharp=3:3:{amt:.2f}:3:3:0.0")
    if vignette > 1.0:
        import math
        angle = math.pi / (6.5 - min(4.2, (vignette / 100.0) * 4.0))
        grade_filters.append(f"vignette=angle={angle:.3f}")
    if cfg.get("colorLut") == "custom-cube" and (work / "lut.cube").exists():
        grade_filters.append("lut3d=file=work/lut.cube")

    grade_chain = ",".join(grade_filters)

    # Ensure rawvideo decoder dimensions are even for yuv420p piping.
    frame_w = to_even(src_w)
    frame_h = to_even(src_h)
    need_dec_scale = (frame_w != src_w) or (frame_h != src_h)

    fc: list[str] = []
    # Single linear stream from Python frame retimer (eliminates 310-branch trim/concat filtergraph).
    v_in = "[0:v]hflip[vcat]" if flip else "[0:v]null[vcat]"
    fc.append(v_in)

    scaled_w = max(2, int(round(out_w * zoom / 2) * 2))
    scaled_h = max(2, int(round(out_h * zoom / 2) * 2))
    pan_shift_x = int(round((off_x / 100.0) * out_w * 0.35))
    pan_shift_y = int(round((off_y / 100.0) * out_h * 0.35))

    # Check whether the foreground picture already covers the entire output box
    src_aspect_f = src_w / max(1.0, float(src_h))
    out_aspect_f = out_w / max(1.0, float(out_h))
    if src_aspect_f > out_aspect_f:
        base_fw = float(out_w)
        base_fh = base_fw / src_aspect_f
    else:
        base_fh = float(out_h)
        base_fw = base_fh * src_aspect_f
    fg_w = base_fw * zoom
    fg_h = base_fh * zoom
    fg_left = (out_w / 2.0) + pan_shift_x - (fg_w / 2.0)
    fg_top = (out_h / 2.0) + pan_shift_y - (fg_h / 2.0)
    fg_covers_box = (
        fg_left <= 0.5
        and fg_top <= 0.5
        and (fg_left + fg_w) >= (out_w - 0.5)
        and (fg_top + fg_h) >= (out_h - 0.5)
    )

    if fit_mode == "fill":
        fw = max(out_w, scaled_w)
        fh = max(out_h, scaled_h)
        cx = max(0, min(fw - out_w, int(round(((fw - out_w) / 2.0) * (1.0 - off_x / 100.0)))))
        cy = max(0, min(fh - out_h, int(round(((fh - out_h) / 2.0) * (1.0 - off_y / 100.0)))))
        fc.append(
            f"[vcat]scale={fw}:{fh}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}:{cx}:{cy},{grade_chain}[vgraded]"
        )
    elif fg_covers_box:
        fg_w_even = max(out_w, to_even(fg_w))
        fg_h_even = max(out_h, to_even(fg_h))
        crop_x = max(0, min(fg_w_even - out_w, int(round((fg_w_even - out_w) / 2.0 - pan_shift_x))))
        crop_y = max(0, min(fg_h_even - out_h, int(round((fg_h_even - out_h) / 2.0 - pan_shift_y))))
        fc.append(
            f"[vcat]scale={fg_w_even}:{fg_h_even}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}:{crop_x}:{crop_y},{grade_chain}[vgraded]"
        )
    else:
        if canvas_bg_mode == "blur":
            # 1/8-res Gaussian Blur BG (~100x fewer pixels on CPU, smoother optical blur).
            bg_w = max(64, to_even(out_w / 8.0))
            bg_h = max(64, to_even(out_h / 8.0))
            fc.append("[vcat]split=2[vf_src][vb_src]")
            fc.append(
                f"[vb_src]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
                f"crop={bg_w}:{bg_h},gblur=sigma=3,eq=brightness=-0.08,"
                f"scale={out_w}:{out_h}:flags=bilinear[vbg]"
            )
            fc.append(
                f"[vf_src]scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=decrease[vfg]"
            )
        else:
            fc.append(
                f"[vcat]scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=decrease[vfg]"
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

    extra_inputs: list[str] = []
    next_input_idx = 2  # 0 = src_mp4, 1 = final_audio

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
            # Downscale 4x before gblur (~16x fewer pixels on CPU) then bilinear upscale.
            bdw, bdh, bsig, bds = compute_fast_blur_dims(bw, bh, float(sigma))
            if bds > 1:
                fx_core = (
                    f"scale={bdw}:{bdh}:flags=bilinear,"
                    f"gblur=sigma={bsig:.2f}:steps=2,"
                    f"scale={bw}:{bh}:flags=bilinear"
                )
            else:
                fx_core = f"gblur=sigma={bsig:.2f}:steps=2"

        nxt = f"[vb{b_idx}]"
        if feather_pct > 2.0:
            # Decode PNG mask ONCE and loop cached gray frame (avoids 24x/sec PNG re-decode).
            mask_path = work / f"blur_mask_{b_idx}.png"
            write_smoothstep_alpha_mask_png(mask_path, bw, bh, feather_pct, is_band=bool(box["is_band"]))
            mask_idx = next_input_idx
            next_input_idx += 1
            extra_inputs.extend(["-i", str(mask_path)])
            fc.append(
                f"{cur}split=2[b{b_idx}][t{b_idx}];"
                f"[t{b_idx}]crop={bw}:{bh}:{bx}:{by},{fx_core},format=yuva420p[fg{b_idx}];"
                f"[{mask_idx}:v]format=gray,loop=loop=-1:size=1:start=0,setpts=N/({fps}*TB)[mk{b_idx}];"
                f"[fg{b_idx}][mk{b_idx}]alphamerge[bl{b_idx}];"
                f"[b{b_idx}][bl{b_idx}]overlay={bx}:{by}:shortest=1{nxt}"
            )
        else:
            fc.append(
                f"{cur}split=2[b{b_idx}][t{b_idx}];"
                f"[t{b_idx}]crop={bw}:{bh}:{bx}:{by},{fx_core}[bl{b_idx}];"
                f"[b{b_idx}][bl{b_idx}]overlay={bx}:{by}{nxt}"
            )
        cur = nxt

    # Custom Font-First ASS Subtitles (loads imported custom_font.* directly via fontsdir & real SFNT family name)
    sub_cfg = cfg.get("subtitle", {})
    custom_font = cfg.get("customFont") or {}
    fallback_font = "Inter" if target_lang == "en" else "Noto Sans Myanmar"
    sub_preset = str(cfg.get("subtitlePreset") or sub_cfg.get("preset") or "classic-white")
    sub_size = float(cfg.get("subtitleFontSize", sub_cfg.get("fontSize", 16)))
    is_portrait = out_h > out_w * 1.05
    portrait_scale_boost = 1.32 if is_portrait else 1.0
    font_px = max(24, int(round(sub_size * (out_w / 640.0) * portrait_scale_boost * 1.30)))
    primary_col = hex_to_ass_color(str(cfg.get("subtitleColor") or sub_cfg.get("color", "#ffffff")))
    bold_on = bool(cfg["subtitleBold"]) if "subtitleBold" in cfg else bool(sub_cfg.get("bold", True))
    resolved_font = resolve_custom_font_for_ass(
        custom_font,
        [work / "fonts", Path.home() / ".local" / "share" / "fonts", work],
        fallback_font,
        bold_on,
    )
    font_name = resolved_font["family"]
    bold_flag = resolved_font["bold_flag"]
    if resolved_font["is_custom"]:
        print(
            f"[font] Using imported custom font: family='{font_name}' style='{resolved_font['style']}' file='{resolved_font['file']}'",
            flush=True,
        )
    else:
        print(f"[font] No custom font asset found; using fallback '{font_name}'", flush=True)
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
    band_y_pct = float(bb.get("y", 82))
    band_h_pct = min(float(bb.get("height", 13)), max(1.0, 100.0 - band_y_pct))
    if lock_blur:
        line_h_factor = 1.24 if target_lang == "en" else 1.38
        max_sub_h = max(int(round(font_px * 0.9)), int(round((band_h_pct / 100.0) * out_h * 0.96)))
        while font_px > 20 and int(round(font_px * line_h_factor)) > max_sub_h:
            font_px -= 1
    manual_y = float(cfg.get("subtitleManualY", sub_cfg.get("yOffsetPct", 91)))
    effective_manual_y = 74.0 if (is_portrait and manual_y >= 85.0) else manual_y
    center_y_pct = (band_y_pct + band_h_pct / 2.0) if lock_blur else effective_manual_y
    margin_v = max(16, int(round(((100.0 - center_y_pct) / 100.0) * out_h - (font_px * 0.5))))

    # Generate Myanmar-aware balanced single-line ASS events with 15ms RMS breath-valley alignment
    sub_offset_sec = float(cfg.get("globalOffsetSec", sub_cfg.get("globalOffsetSec", 0.0)) or 0.0)
    ass_events: list[str] = []
    for mp3_path, cue_cursor, tts_dur, raw_text in cue_timings:
        cleaned_text = strip_dubbing_tag_artifacts(raw_text).replace("\n", " ").replace("{", "(").replace("}", ")")
        chunks = split_phrase_into_sub_parts(cleaned_text, is_portrait=is_portrait)
        spans = compute_rms_aligned_sub_cue_spans(mp3_path, chunks, tts_dur)
        for rel_start, rel_end, chunk_txt in spans:
            t0 = max(0.0, cue_cursor + rel_start + sub_offset_sec)
            t1 = max(t0 + 0.08, cue_cursor + rel_end + sub_offset_sec)
            ass_events.append(f"Dialogue: 0,{fmt_ass_time(t0)},{fmt_ass_time(t1)},Default,,0,0,0,,{chunk_txt}")

    ass_path = work / "subs.ass"
    ass_text = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {out_w}\nPlayResY: {out_h}\nWrapStyle: 2\n"
        f"[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,{font_name},{font_px},{primary_col},{outline_col},{back_col},{bold_flag},0,0,0,100,100,{spacing:.1f},0,{border_style},{eff_outline},{eff_shadow},2,40,40,{margin_v},1\n"
        f"[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
        + "\n".join(ass_events)
    )
    ass_path.write_text(ass_text, encoding="utf-8")
    if resolved_font["fontsdir"] is not None:
        esc_fontsdir = escape_ffmpeg_filter_path(resolved_font["fontsdir"])
        esc_ass = escape_ffmpeg_filter_path(ass_path)
        fc.append(f"{cur}ass='{esc_ass}':fontsdir='{esc_fontsdir}'[vsub]")
    else:
        esc_ass = escape_ffmpeg_filter_path(ass_path)
        fc.append(f"{cur}ass='{esc_ass}'[vsub]")
    cur = "[vsub]"

    # Upper-Right Static PNG Logo Overlay (Never Mirrored)
    logo_path = work / "logo.png"
    logo_cfg = cfg.get("logo", {})
    if logo_path.exists() and logo_cfg.get("enabled", True):
        logo_idx = next_input_idx
        next_input_idx += 1
        extra_inputs.extend(["-i", str(logo_path)])
        lg_w = max(24, int(round((float(logo_cfg.get("sizePct", 8)) / 100.0) * out_w)))
        lg_alpha = max(0.1, min(1.0, float(logo_cfg.get("opacityPct", 85)) / 100.0))
        mx = int(round((float(logo_cfg.get("marginRightPct", 3)) / 100.0) * out_w))
        my = int(round((float(logo_cfg.get("marginTopPct", 3)) / 100.0) * out_h))
        fc.append(f"[{logo_idx}:v]scale={lg_w}:-1,format=rgba,colorchannelmixer=aa={lg_alpha:.2f}[lg];{cur}[lg]overlay=W-w-{mx}:{my}[vout]")
    else:
        fc.append(f"{cur}null[vout]")

    out_mp4 = work / f"out_part_{part_num}.mp4"
    cmd_ff = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "4",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{frame_w}x{frame_h}", "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(final_audio),
        *extra_inputs,
        "-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "superfast", "-g", str(fps * 2),
        "-b:v", enc_params["bitrate"], "-maxrate", enc_params["maxrate"], "-bufsize", enc_params["bufsize"],
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    print(
        f"[render] Streaming {len(segments)} segment(s) -> {out_w}x{out_h}@{fps}fps "
        f"(src {src_w}x{src_h}, blur_boxes={len(blur_boxes)}, custom_font={resolved_font['is_custom']})",
        flush=True,
    )
    enc_proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert enc_proc.stdin is not None
    frames_written = 0
    try:
        frames_written = stream_retimed_segments_to_stdin(
            src_mp4=src_mp4,
            frame_w=frame_w,
            frame_h=frame_h,
            need_scale=need_dec_scale,
            fps=fps,
            segments=segments,
            dl_start=dl_start,
            enc_stdin=enc_proc.stdin,
        )
    finally:
        try:
            enc_proc.stdin.close()
        except Exception:
            pass
    enc_err = b""
    if enc_proc.stderr is not None:
        try:
            enc_err = enc_proc.stderr.read()
        finally:
            try:
                enc_proc.stderr.close()
            except Exception:
                pass
    enc_proc.wait()
    if enc_proc.returncode != 0:
        err_tail = (enc_err or b"").decode("utf-8", errors="ignore").strip()[-400:]
        raise RuntimeError(f"FFmpeg encode failed (exit {enc_proc.returncode}): {err_tail}")
    print(f"[render] Done: {frames_written} frames encoded -> {out_mp4.name}", flush=True)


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
