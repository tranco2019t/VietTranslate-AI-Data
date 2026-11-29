#!/usr/bin/env python3
"""Chặng 1 - Bước 2: Kiểm tra phụ đề song ngữ thủ công (Manual EN & VI)
Đọc config/videos.csv, kiểm tra từng video:
  - Phân biệt rõ ràng phụ đề thủ công (manual) vs phụ đề tự động (automatic captions).
  - Xuất ra data/subtitle_check.jsonl (toàn bộ kết quả).
  - Xuất ra data/rejected/rejected_videos.jsonl (các video bị loại kèm lý do chi tiết).
  - In bảng báo cáo trực quan kèm tiến độ tqdm.

Cách dùng:
    python scripts/02_check_subtitles.py
"""
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import yt_dlp

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "config" / "videos.csv"
OUTPUT_FILE = BASE_DIR / "data" / "subtitle_check.jsonl"
REJECTED_FILE = BASE_DIR / "data" / "rejected" / "rejected_videos.jsonl"
LOG_FILE = BASE_DIR / "logs" / "check_errors.log"

(BASE_DIR / "data" / "rejected").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def check_video_subtitles(video_id):
    """Kiểm tra video bằng yt-dlp qua Python API trực tiếp để có cấu trúc dữ liệu JSON chính xác nhất."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as e:
            return {
                "video_id": video_id,
                "has_manual_en": False,
                "has_manual_vi": False,
                "has_auto_en": False,
                "has_auto_vi": False,
                "eligible": False,
                "reason": f"error: {str(e)[:100]}",
                "checked_at": datetime.now().isoformat(),
            }

    manual_subs = info.get("subtitles") or {}
    auto_subs = info.get("automatic_captions") or {}

    en_manual = [k for k in manual_subs if k == "en" or k.startswith("en-")]
    vi_manual = [k for k in manual_subs if k == "vi" or k.startswith("vi-")]
    en_auto = [k for k in auto_subs if k == "en" or k.startswith("en-")]
    vi_auto = [k for k in auto_subs if k == "vi" or k.startswith("vi-")]

    has_en = len(en_manual) > 0
    has_vi = len(vi_manual) > 0

    reason = "eligible"
    if not has_en and not has_vi:
        reason = "missing_both_manual_subs"
    elif not has_en:
        reason = "missing_manual_en"
    elif not has_vi:
        reason = "missing_manual_vi"

    return {
        "video_id": video_id,
        "title": info.get("title", ""),
        "duration": info.get("duration", 0),
        "has_manual_en": has_en,
        "has_manual_vi": has_vi,
        "manual_en_tracks": en_manual,
        "manual_vi_tracks": vi_manual,
        "has_auto_en": len(en_auto) > 0,
        "has_auto_vi": len(vi_auto) > 0,
        "eligible": has_en and has_vi,
        "reason": reason,
        "checked_at": datetime.now().isoformat(),
    }


def main():
    if not INPUT_FILE.exists():
        print(f"❌ Không tìm thấy {INPUT_FILE}. Vui lòng chạy scripts/01_discover_videos.py trước.")
        return

    with open(INPUT_FILE, mode="r", encoding="utf-8-sig") as f:
        videos = list(csv.DictReader(f))

    if not videos:
        print(f"⚠️ {INPUT_FILE} đang trống. Hãy thêm video vào trước.")
        return

    print(f"\n================ BẮT ĐẦU KIỂM TRA PHỤ ĐỀ (SUBTITLE INSPECTION) ================")
    print(f"Tổng số video cần kiểm tra: {len(videos)}")

    # Đọc kết quả đã kiểm tra trước đó (Checkpointing để không chạy lại từ đầu nếu bị ngắt)
    checked_ids = {}
    if OUTPUT_FILE.exists():
        for line in OUTPUT_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                checked_ids[item["video_id"]] = item

    results = []
    rejected_list = []

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f_out:
        pbar = tqdm(videos, desc="Checking subtitles")
        for video in pbar:
            vid = video["video_id"]
            if vid in checked_ids:
                res = checked_ids[vid]
            else:
                res = check_video_subtitles(vid)
                res["topic"] = video.get("topic", "unknown")
                res["channel"] = video.get("channel", "unknown")
                checked_ids[vid] = res
                f_out.write(json.dumps(res, ensure_ascii=False) + "\n")
                f_out.flush()

            results.append(res)
            if not res.get("eligible", False):
                rejected_list.append(res)

            pbar.set_postfix({"Eligible": sum(1 for x in results if x.get("eligible", False))})

    # Ghi lại danh sách đầy đủ (đảm bảo sạch trùng nếu có) và rejected_videos.jsonl
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Lưu các video bị loại vào rejected_videos.jsonl để phục vụ báo cáo hội đồng
    with open(REJECTED_FILE, "w", encoding="utf-8") as f:
        for item in rejected_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Thống kê chi tiết
    total = len(results)
    eligible = sum(1 for x in results if x.get("eligible", False))
    missing_vi = sum(1 for x in results if x.get("reason") == "missing_manual_vi")
    missing_en = sum(1 for x in results if x.get("reason") == "missing_manual_en")
    missing_both = sum(1 for x in results if x.get("reason") == "missing_both_manual_subs")
    errors = sum(1 for x in results if "error" in x.get("reason", ""))

    print(f"\n================📊 CRAWL CHECK REPORT ================")
    print(f"1. Tổng video đã kiểm tra:         {total}")
    print(f"2. ✅ Đạt điều kiện (Đủ EN-VI):      {eligible} ({eligible/total*100:.1f}%)" if total else "0")
    print(f"3. ❌ Video bị loại:                 {len(rejected_list)}")
    print(f"   - Thiếu phụ đề tiếng Việt:        {missing_vi}")
    print(f"   - Thiếu phụ đề tiếng Anh:         {missing_en}")
    print(f"   - Thiếu cả hai:                   {missing_both}")
    print(f"   - Lỗi kết nối / video unavailable:{errors}")
    print(f"------------------------------------------------------")
    print(f"💾 File kết quả kiểm tra:            {OUTPUT_FILE}")
    print(f"💾 Danh sách video bị loại:         {REJECTED_FILE}")
    print(f"👉 Tiếp theo hãy chạy: python scripts/03_download_subtitles.py")


if __name__ == "__main__":
    main()

