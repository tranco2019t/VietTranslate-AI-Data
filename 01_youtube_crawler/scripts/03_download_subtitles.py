#!/usr/bin/env python3
"""Chặng 2 - Bước 3: Tải subtitle thủ công và lưu metadata
Đọc data/subtitle_check.jsonl, chỉ tải các video đạt chuẩn (eligible == True).
Tải file VTT gốc lưu vào data/raw/ và ghi metadata vào data/raw/video_metadata.jsonl.

Cách dùng:
    python scripts/03_download_subtitles.py
"""
import html
import json
import logging
import re
from pathlib import Path
from tqdm import tqdm
import yt_dlp

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "subtitle_check.jsonl"
RAW_DIR = BASE_DIR / "data" / "raw"
METADATA_FILE = RAW_DIR / "video_metadata.jsonl"
SUBTITLES_JSONL = RAW_DIR / "subtitles.jsonl"
LOG_FILE = BASE_DIR / "logs" / "crawler.log"

RAW_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def parse_vtt_time(time_str):
    parts = time_str.strip().split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return 0.0


def extract_cues_from_vtt(file_path):
    content = Path(file_path).read_text(encoding="utf-8")
    lines = content.splitlines()
    cues = []
    time_pattern = re.compile(r"(\d{1,2}:)?\d{2}:\d{2}\.\d{3}\s+-->\s+(\d{1,2}:)?\d{2}:\d{2}\.\d{3}")
    credit_pattern = re.compile(r"^(Translator|Reviewer|Translated by|Subtitles by|Phụ đề|Biên dịch)\s*:", re.IGNORECASE)

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if time_pattern.search(line):
            times = line.split("-->")
            start = parse_vtt_time(times[0])
            end = parse_vtt_time(times[1].split()[0])
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                raw_line = html.unescape(lines[i].strip())
                if credit_pattern.match(raw_line):
                    i += 1
                    continue
                clean_line = re.sub(r"<[^>]+>|\[[^\]]*\]|\([^\)]*\)|♪", " ", raw_line)
                clean_line = " ".join(clean_line.split())
                if clean_line:
                    text_lines.append(clean_line)
                i += 1
            full_text = " ".join(text_lines).strip()
            if full_text:
                cues.append({"start": round(start, 3), "end": round(end, 3), "text": full_text})
        else:
            i += 1
    return cues


def download_video_subtitles(item):
    vid = item["video_id"]
    en_tracks = item.get("manual_en_tracks", ["en"])
    vi_tracks = item.get("manual_vi_tracks", ["vi"])

    # Chọn track cụ thể
    en_lang = en_tracks[0] if en_tracks else "en"
    vi_lang = vi_tracks[0] if vi_tracks else "vi"

    url = f"https://www.youtube.com/watch?v={vid}"

    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": False,
        "subtitleslangs": [en_lang, vi_lang],
        "subtitlesformat": "vtt/best",
        "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Kiểm tra xem 2 file VTT đã tải thành công chưa
    en_files = list(RAW_DIR.glob(f"{vid}.{en_lang}*.vtt")) or list(RAW_DIR.glob(f"{vid}.en*.vtt"))
    vi_files = list(RAW_DIR.glob(f"{vid}.{vi_lang}*.vtt")) or list(RAW_DIR.glob(f"{vid}.vi*.vtt"))

    success = len(en_files) > 0 and len(vi_files) > 0
    return {
        "video_id": vid,
        "title": item.get("title", ""),
        "topic": item.get("topic", "general"),
        "channel": item.get("channel", "unknown"),
        "en_file": str(en_files[0].relative_to(BASE_DIR)) if en_files else None,
        "vi_file": str(vi_files[0].relative_to(BASE_DIR)) if vi_files else None,
        "success": success,
    }


def main():
    if not INPUT_FILE.exists():
        print(f"❌ Không tìm thấy {INPUT_FILE}. Vui lòng chạy scripts/02_check_subtitles.py trước.")
        return

    eligible_videos = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                if data.get("eligible", False):
                    eligible_videos.append(data)

    print(f"\n================ BẮT ĐẦU TẢI SUBTITLE THỦ CÔNG ================")
    print(f"Số lượng video đủ điều kiện: {len(eligible_videos)}")

    if not eligible_videos:
        print("⚠️ Không có video nào đủ điều kiện để tải.")
        return

    # Checkpoint: Đọc metadata đã tải trước đó
    downloaded_ids = set()
    if METADATA_FILE.exists():
        with open(METADATA_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    downloaded_ids.add(json.loads(line).get("video_id"))

    download_results = []
    pbar = tqdm(eligible_videos, desc="Downloading subtitles")

    for v in pbar:
        vid = v["video_id"]
        if vid in downloaded_ids:
            pbar.set_postfix({"Status": "Skipped (Already downloaded)"})
            continue

        try:
            res = download_video_subtitles(v)
            if res["success"]:
                download_results.append(res)
                # Ghi nối tiếp vào video_metadata.jsonl
                with open(METADATA_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                downloaded_ids.add(vid)
                pbar.set_postfix({"Downloaded": len(downloaded_ids)})
            else:
                pbar.set_postfix({"Status": f"Failed {vid}"})
        except Exception as e:
            logging.error(f"Lỗi tải {vid}: {e}")
            pbar.set_postfix({"Error": str(e)[:30]})

    # Parse toàn bộ file VTT sang data/raw/subtitles.jsonl để dễ quan sát và làm đầu vào bước 4
    total_en_cues = 0
    total_vi_cues = 0
    if METADATA_FILE.exists():
        with open(METADATA_FILE, encoding="utf-8") as mf, open(SUBTITLES_JSONL, "w", encoding="utf-8") as sf:
            for line in mf:
                if not line.strip():
                    continue
                meta = json.loads(line)
                en_p = BASE_DIR / meta["en_file"]
                vi_p = BASE_DIR / meta["vi_file"]
                if en_p.exists() and vi_p.exists():
                    en_cues = extract_cues_from_vtt(en_p)
                    vi_cues = extract_cues_from_vtt(vi_p)
                    total_en_cues += len(en_cues)
                    total_vi_cues += len(vi_cues)
                    record = {
                        "video_id": meta["video_id"],
                        "title": meta["title"],
                        "topic": meta["topic"],
                        "channel": meta["channel"],
                        "en_cues_count": len(en_cues),
                        "vi_cues_count": len(vi_cues),
                        "en_cues": en_cues,
                        "vi_cues": vi_cues,
                    }
                    sf.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n================📊 DOWNLOAD REPORT ================")
    print(f"Tổng video tải thành công: {len(downloaded_ids)}")
    print(f"Tổng segments thô EN:      {total_en_cues}")
    print(f"Tổng segments thô VI:      {total_vi_cues}")
    print(f"💾 File VTT lưu tại:       {RAW_DIR}")
    print(f"💾 File Metadata lưu tại:  {METADATA_FILE}")
    print(f"💾 File Raw JSONL lưu tại: {SUBTITLES_JSONL}")
    print(f"👉 Tiếp theo hãy chạy: python scripts/04_align_subtitles.py")


if __name__ == "__main__":
    main()

