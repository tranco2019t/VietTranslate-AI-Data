#!/usr/bin/env python3
"""Chặng 1 - Bước 1: Video Discovery
Quét danh sách video từ các kênh trong config/channels.json (hoặc URL người dùng nhập)
và tạo file config/videos.csv chứa metadata ban đầu.

Cách dùng:
    python scripts/01_discover_videos.py --limit 15
    python scripts/01_discover_videos.py --channel "TED" --limit 20
    python scripts/01_discover_videos.py --url "https://www.youtube.com/@TEDEd/videos" --topic "education" --channel "TED-Ed"
"""
import argparse
import csv
import json
import logging
from pathlib import Path
from tqdm import tqdm
import yt_dlp

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
LOGS_DIR = BASE_DIR / "logs"
CHANNELS_FILE = CONFIG_DIR / "channels.json"
OUTPUT_CSV = CONFIG_DIR / "videos.csv"

logging.basicConfig(
    filename=LOGS_DIR / "crawler.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def load_existing_video_ids(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return {row["video_id"] for row in reader if "video_id" in row and row["video_id"]}


def discover_videos_from_url(url, limit=20):
    """Lấy danh sách video ID và tiêu đề phẳng từ kênh hoặc playlist bằng yt-dlp."""
    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "skip_download": True,
        "playlistend": limit,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
            entries = info.get("entries", [])
            results = []
            for e in entries:
                if e and e.get("id"):
                    results.append({
                        "video_id": e.get("id"),
                        "title": e.get("title", ""),
                    })
            return results
        except Exception as e:
            logging.error(f"Lỗi quét {url}: {e}")
            print(f"❌ Lỗi quét {url}: {e}")
            return []


def main():
    parser = argparse.ArgumentParser(description="Khám phá video từ kênh YouTube")
    parser.add_argument("--limit", type=int, default=15, help="Số video lấy từ mỗi kênh (mặc định 15)")
    parser.add_argument("--channel", type=str, default=None, help="Lọc theo tên kênh cụ thể (ví dụ: 'TED', 'Easy English')")
    parser.add_argument("--url", type=str, default=None, help="Quét trực tiếp từ 1 URL kênh hoặc playlist cụ thể")
    parser.add_argument("--topic", type=str, default="general", help="Chủ đề nếu nhập URL trực tiếp")
    args = parser.parse_args()

    existing_ids = load_existing_video_ids(OUTPUT_CSV)
    new_rows = []

    if args.url:
        targets = [{"name": args.channel or "CustomChannel", "topic": args.topic, "url": args.url}]
    else:
        if not CHANNELS_FILE.exists():
            print(f"❌ Không tìm thấy file cấu hình: {CHANNELS_FILE}")
            return
        targets = json.loads(CHANNELS_FILE.read_text(encoding="utf-8"))
        if args.channel:
            targets = [c for c in targets if args.channel.lower() in c["name"].lower()]

    print(f"\n📡 BẮT ĐẦU CHẶNG 1.1: KHÁM PHÁ VIDEO")
    print(f"Mục tiêu: Quét {len(targets)} kênh, tối đa {args.limit} video/kênh...")

    for ch in targets:
        print(f"\n🔍 Đang quét kênh: {ch['name']} ({ch['topic']}) -> {ch['url']}")
        vids = discover_videos_from_url(ch["url"], limit=args.limit)
        added = 0
        for v in vids:
            if v["video_id"] not in existing_ids:
                existing_ids.add(v["video_id"])
                new_rows.append({
                    "video_id": v["video_id"],
                    "title": v["title"],
                    "topic": ch["topic"],
                    "channel": ch["name"],
                    "url": f"https://www.youtube.com/watch?v={v['video_id']}"
                })
                added += 1
        print(f"   -> Thu được {len(vids)} video (Thêm mới: {added} video)")

    # Ghi vào config/videos.csv
    file_exists = OUTPUT_CSV.exists()
    with open(OUTPUT_CSV, mode="a" if file_exists else "w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["video_id", "title", "topic", "channel", "url"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(new_rows)

    print(f"\n================ SUMMARY: VIDEO DISCOVERY ================")
    print(f"Số video mới thêm vào danh sách: {len(new_rows)}")
    print(f"Tổng số video trong {OUTPUT_CSV.name}: {len(existing_ids)}")
    print(f"💾 File lưu tại: {OUTPUT_CSV}")
    print(f"👉 Tiếp theo hãy chạy: python scripts/02_check_subtitles.py")


if __name__ == "__main__":
    main()

