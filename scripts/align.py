#!/usr/bin/env python3
"""
Align Arabic poetry verses (verses.txt) with an audio recitation using faster-whisper
and monotonic character-level Levenshtein alignment.

Outputs:
  - timings.json : structured per-verse timestamps, confidence scores, and background map
  - verses.srt   : standard UTF-8 SubRip subtitle file
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


# Arabic diacritics, tatweel, Quranic marks
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_ARABIC_LETTERS_RE = re.compile(r"[^\u0621-\u064A]")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for fuzzy phonetic/orthographic matching ONLY."""
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    return NON_ARABIC_LETTERS_RE.sub("", text)


@dataclass
class Verse:
    index: int
    hemistich1: str
    hemistich2: str
    bg: int

    @property
    def full_text(self) -> str:
        if self.hemistich2:
            return f"{self.hemistich1} {self.hemistich2}"
        return self.hemistich1

    @property
    def norm(self) -> str:
        return normalize_arabic(self.full_text)


def bg_for_verse(index: int, sections: List[dict]) -> int:
    for sec_idx, sec in enumerate(sections, 1):
        if int(sec["from"]) <= index <= int(sec["to"]):
            return sec_idx
    return len(sections) if sections else 1


def parse_verses(path: Path, sections: Optional[List[dict]] = None) -> List[Verse]:
    sections = sections or [{"from": 1, "to": 9999}]
    verses: List[Verse] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m_pair = re.match(r"^(\d+)\.\s*(.+?)\s*\|\s*(.+)$", line)
        if m_pair:
            idx = int(m_pair.group(1))
            h1 = m_pair.group(2).strip()
            h2 = m_pair.group(3).strip()
        else:
            m_single = re.match(r"^(\d+)\.\s*(.+)$", line)
            if not m_single:
                raise ValueError(f"Malformed verse line {line_no}: {line!r}")
            idx = int(m_single.group(1))
            h1 = m_single.group(2).strip()
            h2 = ""
        verses.append(Verse(index=idx, hemistich1=h1, hemistich2=h2, bg=bg_for_verse(idx, sections)))
    if not verses:
        raise ValueError(f"No verses found in {path}")
    return verses


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000):
    import numpy as np

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def transcribe_words(
    audio_path: Path,
    model_size: str,
    cpu_threads: int,
    initial_prompt: str,
) -> List[Tuple[str, float, float]]:
    from faster_whisper import WhisperModel

    print(f"[align] Loading faster-whisper model={model_size} (int8, threads={cpu_threads})...", flush=True)
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=cpu_threads)

    print(f"[align] Decoding {audio_path} to 16kHz mono float32 via FFmpeg...", flush=True)
    audio_np = decode_audio_ffmpeg(audio_path, sample_rate=16000)

    print(f"[align] Transcribing {len(audio_np) / 16000:.2f}s of audio with word timestamps...", flush=True)
    segments, info = model.transcribe(
        audio_np,
        language="ar",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=True,
        initial_prompt=initial_prompt,
    )
    print(f"[align] Detected language={info.language} (prob={info.language_probability:.2f})", flush=True)

    words: List[Tuple[str, float, float]] = []
    seg_count = 0
    for seg in segments:
        seg_count += 1
        if seg.words:
            for w in seg.words:
                norm = normalize_arabic(w.word)
                if norm:
                    words.append((norm, float(w.start), float(w.end)))
        else:
            norm = normalize_arabic(seg.text)
            if norm:
                words.append((norm, float(seg.start), float(seg.end)))
        if seg_count % 20 == 0:
            print(f"[align] Processed {seg_count} segments (up to {seg.end:.1f}s)...", flush=True)

    print(f"[align] Transcription done: {seg_count} segments, {len(words)} normalized words.", flush=True)
    return words


def compute_opcodes(ref_str: str, asr_str: str) -> List[Tuple[str, int, int, int, int]]:
    try:
        from rapidfuzz.distance import Levenshtein

        ops = Levenshtein.opcodes(ref_str, asr_str)
        return [(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end) for op in ops]
    except ImportError:
        import difflib

        sm = difflib.SequenceMatcher(None, ref_str, asr_str, autojunk=False)
        return sm.get_opcodes()


def align_verses_to_words(
    verses: List[Verse],
    asr_words: List[Tuple[str, float, float]],
    duration: float,
) -> List[dict]:
    # Build reference character stream and map each char to its verse index (0-based)
    ref_chars: List[str] = []
    ref_verse_of_char: List[int] = []
    verse_char_ranges: List[Tuple[int, int]] = []

    for v_idx, v in enumerate(verses):
        start_c = len(ref_chars)
        norm = v.norm
        ref_chars.extend(norm)
        ref_verse_of_char.extend([v_idx] * len(norm))
        end_c = len(ref_chars)
        verse_char_ranges.append((start_c, end_c))

    ref_str = "".join(ref_chars)

    # Build ASR character stream with linearly interpolated (start, end) timestamps per char
    asr_chars: List[str] = []
    asr_char_times: List[Tuple[float, float]] = []
    for norm, w_start, w_end in asr_words:
        n = len(norm)
        w_dur = max(0.01, w_end - w_start)
        for k, ch in enumerate(norm):
            c_start = w_start + (k / n) * w_dur
            c_end = w_start + ((k + 1) / n) * w_dur
            asr_chars.append(ch)
            asr_char_times.append((c_start, c_end))

    asr_str = "".join(asr_chars)
    print(f"[align] Running monotonic character alignment (ref={len(ref_str)} chars, asr={len(asr_str)} chars)...", flush=True)

    if not asr_str:
        # Fallback: uniform proportional timing if ASR produced nothing
        return fallback_uniform(verses, duration)

    opcodes = compute_opcodes(ref_str, asr_str)

    # Collect matched timestamps per verse
    per_verse_matches: List[List[Tuple[int, float, float]]] = [[] for _ in verses]
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                r_pos = i1 + offset
                a_pos = j1 + offset
                v_idx = ref_verse_of_char[r_pos]
                t_start, t_end = asr_char_times[a_pos]
                per_verse_matches[v_idx].append((r_pos, t_start, t_end))

    # First pass: estimate raw start/end and confidence for each verse
    raw_starts: List[Optional[float]] = [None] * len(verses)
    raw_ends: List[Optional[float]] = [None] * len(verses)
    confidences: List[float] = [0.0] * len(verses)

    for v_idx, v in enumerate(verses):
        c_start, c_end = verse_char_ranges[v_idx]
        v_len = max(1, c_end - c_start)
        matches = per_verse_matches[v_idx]
        conf = len(matches) / v_len
        confidences[v_idx] = round(min(1.0, conf), 3)

        if len(matches) >= 3 and conf >= 0.20:
            # Extrapolate slightly to cover unmatched leading/trailing chars of this verse
            first_r, first_ts, _ = matches[0]
            last_r, _, last_te = matches[-1]
            matched_span_chars = max(1, last_r - first_r + 1)
            matched_span_sec = max(0.2, last_te - first_ts)
            sec_per_char = min(0.35, max(0.05, matched_span_sec / matched_span_chars))

            lead_unmatched = first_r - c_start
            tail_unmatched = (c_end - 1) - last_r

            est_start = max(0.0, first_ts - min(1.5, lead_unmatched * sec_per_char))
            est_end = min(duration, last_te + min(1.5, tail_unmatched * sec_per_char))
            if est_end > est_start + 0.5:
                raw_starts[v_idx] = est_start
                raw_ends[v_idx] = est_end

    # Fill missing / low-confidence verses by proportional interpolation between anchored neighbors
    speech_start = asr_words[0][1] if asr_words else 0.0
    speech_end = min(duration, asr_words[-1][2]) if asr_words else duration

    # Ensure strictly monotonic anchors before interpolating
    anchored = [i for i in range(len(verses)) if raw_starts[i] is not None]
    if not anchored:
        return fallback_uniform(verses, duration)

    # Interpolate gaps before first anchor, between anchors, and after last anchor
    starts = [0.0] * len(verses)
    ends = [0.0] * len(verses)

    for i in anchored:
        starts[i] = raw_starts[i]  # type: ignore[assignment]
        ends[i] = raw_ends[i]  # type: ignore[assignment]

    def fill_range(lo: int, hi: int, t_lo: float, t_hi: float) -> None:
        if lo > hi:
            return
        weights = [max(1, len(verses[k].norm)) for k in range(lo, hi + 1)]
        total_w = sum(weights)
        span = max(0.5 * (hi - lo + 1), t_hi - t_lo)
        cur = t_lo
        for k, w in zip(range(lo, hi + 1), weights):
            seg = span * (w / total_w)
            starts[k] = cur
            ends[k] = cur + seg
            cur += seg

    first_a = anchored[0]
    if first_a > 0:
        fill_range(0, first_a - 1, max(0.0, speech_start), starts[first_a])

    for a_pos in range(len(anchored) - 1):
        left = anchored[a_pos]
        right = anchored[a_pos + 1]
        if right > left + 1:
            fill_range(left + 1, right - 1, ends[left], starts[right])

    last_a = anchored[-1]
    if last_a < len(verses) - 1:
        fill_range(last_a + 1, len(verses) - 1, ends[last_a], max(ends[last_a] + 1.0, speech_end))

    # Enforce clean monotonicity, subtle lead-in, and prevent overlaps
    LEAD_IN = 0.08
    BRIDGE_GAP = 0.55

    for i in range(len(verses)):
        starts[i] = max(0.0, starts[i] - LEAD_IN)
        ends[i] = min(duration, max(starts[i] + 1.0, ends[i]))

    for i in range(len(verses) - 1):
        if ends[i] > starts[i + 1]:
            mid = (ends[i] + starts[i + 1]) / 2.0
            ends[i] = mid
            starts[i + 1] = mid
        elif starts[i + 1] - ends[i] <= BRIDGE_GAP:
            # Keep flow seamless across tiny breathing gaps
            ends[i] = starts[i + 1]

    # Final clamp on last verse
    ends[-1] = min(duration, max(starts[-1] + 1.0, ends[-1]))

    results = []
    for i, v in enumerate(verses):
        results.append(
            {
                "index": v.index,
                "hemistich1": v.hemistich1,
                "hemistich2": v.hemistich2,
                "start": round(starts[i], 3),
                "end": round(ends[i], 3),
                "confidence": confidences[i],
                "bg": v.bg,
            }
        )
    return results


def fallback_uniform(verses: List[Verse], duration: float) -> List[dict]:
    weights = [max(1, len(v.norm)) for v in verses]
    total = sum(weights)
    cur = 0.0
    results = []
    for v, w in zip(verses, weights):
        seg = duration * (w / total)
        results.append(
            {
                "index": v.index,
                "hemistich1": v.hemistich1,
                "hemistich2": v.hemistich2,
                "start": round(cur, 3),
                "end": round(cur + seg, 3),
                "confidence": 0.0,
                "bg": v.bg,
            }
        )
        cur += seg
    return results


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_mmss(seconds: float) -> str:
    s_total = max(0, int(round(seconds)))
    return f"{s_total // 60:02d}:{s_total % 60:02d}"


def write_srt(timings: List[dict], path: Path) -> None:
    blocks = []
    for item in timings:
        lines = [
            str(item["index"]),
            f"{format_srt_time(item['start'])} --> {format_srt_time(item['end'])}",
            item["hemistich1"],
        ]
        if item.get("hemistich2"):
            lines.append(item["hemistich2"])
        blocks.append("\n".join(lines) + "\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def _extract_asr_window(
    asr_words: List[Tuple[str, float, float]],
    t_start: float,
    t_end: float,
    pad: float = 0.25,
) -> str:
    picked = [w for w, ws, we in asr_words if we >= t_start - pad and ws <= t_end + pad]
    return " ".join(picked)


def _find_best_global_match(
    verse_norm: str,
    asr_words: List[Tuple[str, float, float]],
) -> Tuple[float, float, str]:
    """Search full ASR stream for best fuzzy match of a verse (detects out-of-order / transposed reading)."""
    if not verse_norm or not asr_words:
        return 0.0, 0.0, ""
    try:
        from rapidfuzz import fuzz
        score_fn = lambda a, b: fuzz.ratio(a, b) / 100.0
    except ImportError:
        import difflib
        score_fn = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()

    target_len = len(verse_norm)
    best_score = 0.0
    best_time = 0.0
    best_text = ""

    n_words = len(asr_words)
    for i in range(n_words):
        buf = []
        char_len = 0
        for j in range(i, min(n_words, i + 10)):
            buf.append(asr_words[j][0])
            char_len += len(asr_words[j][0])
            if char_len >= target_len * 0.65:
                cand = "".join(buf)
                sc = score_fn(verse_norm, cand)
                if sc > best_score:
                    best_score = sc
                    best_time = asr_words[i][1]
                    best_text = " ".join(buf)
            if char_len >= target_len * 1.45:
                break
    return best_score, best_time, best_text


def write_audit_report(
    manifest: dict,
    aligned: List[dict],
    asr_words: List[Tuple[str, float, float]],
    duration: float,
    model_size: str,
    out_path: Path,
) -> None:
    """Generate a comprehensive Arabic Markdown audit report comparing verses.txt with ASR transcription."""
    total = len(aligned)
    avg_conf = sum(v["confidence"] for v in aligned) / max(1, total)
    high_cnt = sum(1 for v in aligned if v["confidence"] >= 0.60)
    mid_cnt = sum(1 for v in aligned if 0.35 <= v["confidence"] < 0.60)
    low_cnt = sum(1 for v in aligned if v["confidence"] < 0.35)

    possibly_skipped = []
    possibly_reordered = []
    low_or_divergent = []

    for v in aligned:
        text = v["hemistich1"] + (f" | {v['hemistich2']}" if v.get("hemistich2") else "")
        norm = normalize_arabic(text)
        heard = _extract_asr_window(asr_words, v["start"], v["end"])
        v["asr_heard"] = heard
        conf = float(v["confidence"])

        if conf < 0.50:
            # Check if this verse appears elsewhere in the audio (reordering / transposition)
            g_score, g_time, g_text = _find_best_global_match(norm, asr_words)
            time_diff = abs(g_time - v["start"])
            if g_score >= 0.68 and time_diff > 12.0:
                possibly_reordered.append((v, text, heard, g_score, g_time, g_text))
            elif conf < 0.25:
                possibly_skipped.append((v, text, heard, g_score, g_time))
            else:
                low_or_divergent.append((v, text, heard))

    lines = [
        f"# تقرير مطابقة المنطوق للمكتوب — {manifest.get('title', '')}",
        "",
        f"- **الشاعر:** {manifest.get('poet', '')}",
        f"- **المدة الصوتية:** `{format_mmss(duration)}` ({duration:.1f} ثانية)",
        f"- **نموذج التفريغ والمحاذاة:** `faster-whisper ({model_size})`",
        f"- **عدد الأشطر/الأبيات في `verses.txt`:** {total}",
        f"- **عدد الكلمات المفرّغة من الصوت (ASR):** {len(asr_words)}",
        f"- **متوسط ثقة المحاذاة:** **{avg_conf * 100:.1f}%**",
        f"- **التوزيع:** ثقة عالية (≥60%): **{high_cnt}** · متوسطة (35%–59%): **{mid_cnt}** · منخفضة (<35%): **{low_cnt}**",
        "",
        "---",
        "",
        "## 1. أبيات/أشطر يُحتمل أن الملقي لم يقرأها (ثقة < 25%)",
        "",
    ]

    if possibly_skipped:
        lines.append("| # | الطابع الزمني | الثقة | النص في `verses.txt` | ما سُمع في الموضع (ASR) |")
        lines.append("| :---: | :---: | :---: | :--- | :--- |")
        for v, text, heard, _gs, _gt in possibly_skipped:
            lines.append(
                f"| {v['index']} | `{format_mmss(v['start'])}–{format_mmss(v['end'])}` | {v['confidence']*100:.0f}% | {text} | {heard or '*(صمت / غير متطابق)*'} |"
            )
    else:
        lines.append("لا توجد أبيات محذوفة بوضوح (جميع الأبيات تجاوزت عتبة 25% أو ظهرت في مواضع أخرى).")

    lines.extend([
        "",
        "---",
        "",
        "## 2. مواضع يُحتمل فيها تقديم أو تأخير في الترتيب",
        "",
    ])

    if possibly_reordered:
        lines.append("| # | الموضع المتوقع | الموضع المقترح في الصوت | تشابه الموضع الآخر | النص في `verses.txt` | ما سُمع هناك |")
        lines.append("| :---: | :---: | :---: | :---: | :--- | :--- |")
        for v, text, _heard, g_score, g_time, g_text in possibly_reordered:
            lines.append(
                f"| {v['index']} | `{format_mmss(v['start'])}` | **`{format_mmss(g_time)}`** | {g_score*100:.0f}% | {text} | {g_text} |"
            )
    else:
        lines.append("لم يُرصد تقديم أو تأخير ظاهر في ترتيب الأبيات.")

    lines.extend([
        "",
        "---",
        "",
        "## 3. مواضع ذات ثقة منخفضة أو اختلاف لفظي ظاهر (25%–49%)",
        "",
    ])

    if low_or_divergent:
        lines.append("| # | الطابع الزمني | الثقة | النص في `verses.txt` | ما سُمع في الصوت (ASR) |")
        lines.append("| :---: | :---: | :---: | :--- | :--- |")
        for v, text, heard in low_or_divergent:
            lines.append(
                f"| {v['index']} | `{format_mmss(v['start'])}–{format_mmss(v['end'])}` | {v['confidence']*100:.0f}% | {text} | {heard or '*(غير واضح)*'} |"
            )
    else:
        lines.append("لا توجد مواضع في النطاق 25%–49%.")

    lines.extend([
        "",
        "---",
        "",
        "<details>",
        "<summary>الجدول الكامل لجميع الأبيات ومواقيتها (اضغط للفتح)</summary>",
        "",
        "| # | البداية | النهاية | الثقة | النص |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ])
    for v in aligned:
        text = v["hemistich1"] + (f" | {v['hemistich2']}" if v.get("hemistich2") else "")
        lines.append(
            f"| {v['index']} | `{format_mmss(v['start'])}` | `{format_mmss(v['end'])}` | {v['confidence']*100:.0f}% | {text} |"
        )
    lines.extend(["", "</details>", ""])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align Arabic poetry verses with audio recitation.")
    parser.add_argument("--poem", type=str, default="labid", help="Poem slug under poems/<slug>/")
    parser.add_argument("--poems-dir", type=Path, default=Path("poems"))
    parser.add_argument("--verses", type=Path, default=None)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-srt", type=Path, default=None)
    parser.add_argument("--out-audit", type=Path, default=None, help="Optional path to write audit.md")
    parser.add_argument("--model", type=str, default="medium", help="faster-whisper model (small, medium, large-v3)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    poem_dir = args.poems_dir / args.poem
    manifest_path = poem_dir / "poem.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Poem manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    verses_path = args.verses or (poem_dir / manifest.get("verses", "verses.txt"))
    audio_path = args.audio or (poem_dir / manifest.get("audio", "audio.opus"))
    out_dir = Path("out") / args.poem
    out_json = args.out_json or (out_dir / "timings.json")
    out_srt = args.out_srt or (out_dir / "verses.srt")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_srt.parent.mkdir(parents=True, exist_ok=True)

    sections = manifest.get("sections", [])
    verses = parse_verses(verses_path, sections=sections)
    duration = get_audio_duration(audio_path)
    print(f"[align:{args.poem}] Loaded {len(verses)} verses; audio duration = {duration:.2f}s", flush=True)

    initial_prompt = " ".join(v.full_text for v in verses[:6])
    asr_words = transcribe_words(audio_path, args.model, args.threads, initial_prompt)
    aligned = align_verses_to_words(verses, asr_words, duration)

    if args.out_audit:
        write_audit_report(manifest, aligned, asr_words, duration, args.model, args.out_audit)
        print(f"[align:{args.poem}] Saved audit report to {args.out_audit}", flush=True)

    payload = {
        "slug": manifest.get("slug", args.poem),
        "title": manifest.get("title", args.poem),
        "poet": manifest.get("poet", ""),
        "narration": manifest.get("narration", ""),
        "audio": str(audio_path),
        "duration": round(duration, 3),
        "model": args.model,
        "verse_count": len(aligned),
        "verses": aligned,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_srt(aligned, out_srt)

    avg_conf = sum(v["confidence"] for v in aligned) / len(aligned)
    low_conf = [v["index"] for v in aligned if v["confidence"] < 0.35]
    print(f"[align:{args.poem}] Saved {out_json} and {out_srt}", flush=True)
    print(f"[align:{args.poem}] Average confidence: {avg_conf:.2f}; low-confidence verses (<0.35): {low_conf}", flush=True)


if __name__ == "__main__":
    main()
