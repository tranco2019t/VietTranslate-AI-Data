#!/usr/bin/env python3
"""Chặng 5 - Bước 6: Báo cáo thống kê chất lượng và Xuất Dataset thống nhất
Đọc toàn bộ logs, video_metadata, subtitle_check và cleaned.jsonl để:
  - Xuất bảng CSV báo cáo chi tiết: logs/crawl_report.csv
  - Xuất tập dữ liệu cuối cùng (không tự ý chia train/test):
      + data/processed/youtube_custom.jsonl
      + data/processed/youtube_custom.tsv
      + data/processed/youtube_custom.en & youtube_custom.vi
  - Hiển thị Crawl Quality Dashboard trực quan.

Cách dùng:
    python scripts/06_generate_report.py
"""
import csv
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config" / "videos.csv"
CHECK_FILE = BASE_DIR / "data" / "subtitle_check.jsonl"
METADATA_FILE = BASE_DIR / "data" / "raw" / "video_metadata.jsonl"
CLEANED_FILE = BASE_DIR / "data" / "processed" / "cleaned.jsonl"
REPORT_CSV = BASE_DIR / "logs" / "crawl_report.csv"
DATA_DIR = BASE_DIR / "data" / "processed"


def main():
    print(f"\n================📊 CRAWL QUALITY DASHBOARD ================\n")

    # 1. Thống kê cấp Video
    total_discovered = 0
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, encoding="utf-8-sig") as f:
            total_discovered = sum(1 for _ in csv.DictReader(f))

    check_records = []
    if CHECK_FILE.exists():
        with open(CHECK_FILE, encoding="utf-8") as f:
            check_records = [json.loads(l) for l in f if l.strip()]

    total_checked = len(check_records)
    eligible = sum(1 for r in check_records if r.get("eligible", False))
    rejected = total_checked - eligible

    downloaded = 0
    if METADATA_FILE.exists():
        with open(METADATA_FILE, encoding="utf-8") as f:
            downloaded = sum(1 for l in f if l.strip())

    # 2. Thống kê cấp Cặp câu (Pairs)
    cleaned_records = []
    if CLEANED_FILE.exists():
        with open(CLEANED_FILE, encoding="utf-8") as f:
            cleaned_records = [json.loads(l) for l in f if l.strip()]

    df = pd.DataFrame(cleaned_records) if cleaned_records else pd.DataFrame()

    total_pairs = len(df)
    avg_score = df["quality_score"].mean() if not df.empty else 0.0

    # In Dashboard
    print(f"┌────────────────────────────────────────────────────────┐")
    print(f"│                 VIDEO LEVEL METRICS                    │")
    print(f"├────────────────────────────────────────┬───────────────┤")
    print(f"│ 1. Video đã khám phá (Discovery):      │ {total_discovered:<13} │")
    print(f"│ 2. Video đã kiểm tra phụ đề:           │ {total_checked:<13} │")
    print(f"│ 3. Video đạt chuẩn (Đủ Manual EN-VI):  │ {eligible:<13} │")
    print(f"│ 4. Video bị loại (Bỏ qua):             │ {rejected:<13} │")
    print(f"│ 5. Video đã tải hoàn chỉnh:            │ {downloaded:<13} │")
    print(f"├────────────────────────────────────────┴───────────────┤")
    print(f"│                SENTENCE PAIR METRICS                   │")
    print(f"├────────────────────────────────────────┬───────────────┤")
    print(f"│ 6. Tổng cặp câu sạch giữ lại:          │ {total_pairs:<13} │")
    print(f"│ 7. Điểm tương đồng trung bình:         │ {avg_score:<13.4f} │")
    print(f"└────────────────────────────────────────┴───────────────┘")

    # Phân bố theo phương pháp ghép (1-1, 1-2, 2-1)
    if not df.empty and "alignment_method" in df.columns:
        print("\n🔗 Phân bố phương pháp căn chỉnh (Alignment Method):")
        for m, cnt in df["alignment_method"].value_counts().items():
            print(f"   - {m:<15}: {cnt:>6} cặp ({cnt/total_pairs*100:.1f}%)")

    # Phân bố theo Domain
    if not df.empty and "domain" in df.columns:
        print("\n📚 Phân bố dữ liệu theo chủ đề (Domain Distribution):")
        for dom, cnt in df["domain"].value_counts().items():
            print(f"   - {dom:<15}: {cnt:>6} cặp ({cnt/total_pairs*100:.1f}%)")

    # 3. Xuất file crawl_report.csv
    report_rows = []
    for r in check_records:
        report_rows.append({
            "video_id": r.get("video_id"),
            "title": r.get("title", ""),
            "topic": r.get("topic", ""),
            "channel": r.get("channel", ""),
            "eligible": r.get("eligible", False),
            "reason": r.get("reason", ""),
            "checked_at": r.get("checked_at", "")
        })

    if report_rows:
        keys = report_rows[0].keys()
        with open(REPORT_CSV, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"\n💾 Đã lưu báo cáo chi tiết từng video: {REPORT_CSV}")

    # 4. Xuất file dataset thống nhất (KHÔNG chia train/val/test)
    if not df.empty:
        # JSONL chuẩn (bản xuất cuối cùng)
        out_jsonl = DATA_DIR / "youtube_custom.jsonl"
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in cleaned_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # CSV (2 cột en, vi chuẩn cho Excel/Pandas), TSV & Parallel text (.en / .vi)
        csv_path = DATA_DIR / "youtube_custom.csv"
        df[["en", "vi"]].to_csv(csv_path, index=False, encoding="utf-8-sig")

        csv_meta_path = DATA_DIR / "youtube_custom_metadata.csv"
        df.to_csv(csv_meta_path, index=False, encoding="utf-8-sig")

        tsv_path = DATA_DIR / "youtube_custom.tsv"
        df[["en", "vi"]].to_csv(tsv_path, sep="\t", index=False)

        en_path = DATA_DIR / "youtube_custom.en"
        vi_path = DATA_DIR / "youtube_custom.vi"
        en_path.write_text("\n".join(df["en"].astype(str)) + "\n", encoding="utf-8")
        vi_path.write_text("\n".join(df["vi"].astype(str)) + "\n", encoding="utf-8")

        print(f"💾 Đã xuất dataset thống nhất tại {DATA_DIR}:")
        print(f"   - youtube_custom.csv ({total_pairs} dòng, chỉ 2 cột en, vi)")
        print(f"   - youtube_custom_metadata.csv ({total_pairs} dòng, đầy đủ metadata)")
        print(f"   - youtube_custom.jsonl ({total_pairs} cặp)")
        print(f"   - youtube_custom.tsv")
        print(f"   - youtube_custom.en & youtube_custom.vi")

    print("\n🎉 Báo cáo hoàn tất!")


if __name__ == "__main__":
    main()
