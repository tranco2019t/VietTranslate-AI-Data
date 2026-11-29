#!/usr/bin/env python3
"""Main Entrypoint: Quản lý toàn bộ 6 bước của YouTube Custom Data Pipeline

Cách dùng:
    python main.py             # Chạy tuần tự từ bước 1 đến bước 6
    python main.py --step 1    # Chỉ chạy bước 1 (Discover)
    python main.py --step 2    # Chỉ chạy bước 2 (Check Subtitles)
    python main.py --step 3    # Chỉ chạy bước 3 (Download VTT)
    python main.py --step 4    # Chỉ chạy bước 4 (Alignment)
    python main.py --step 5    # Chỉ chạy bước 5 (Cleaning & Deduplication)
    python main.py --step 6    # Chỉ chạy bước 6 (Báo cáo & Xuất dữ liệu)
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = BASE_DIR / "scripts"
PYTHON = sys.executable

STEPS = [
    ("01_discover_videos.py", "1. Video Discovery (Khám phá video từ kênh/playlist)"),
    ("02_check_subtitles.py", "2. Subtitle Inspection (Kiểm tra phụ đề thủ công EN-VI)"),
    ("03_download_subtitles.py", "3. Subtitle Crawling (Tải file VTT gốc và metadata)"),
    ("04_align_subtitles.py", "4. Timestamp & Semantic Alignment (Ghép câu và lọc ngữ nghĩa)"),
    ("05_clean_data.py", "5. Data Cleaning & Deduplication (Lọc nhiễu, khử trùng 2 tầng)"),
    ("06_generate_report.py", "6. Quality Evaluation & Export (Tạo báo cáo CSV và xuất dataset)"),
]


def run_script(script_name, description):
    script_path = SCRIPTS_DIR / script_name
    print(f"\n{'='*70}")
    print(f"▶️ ĐANG CHẠY: {description}")
    print(f"{'='*70}\n")
    res = subprocess.run([PYTHON, str(script_path)], cwd=BASE_DIR)
    if res.returncode != 0:
        print(f"\n❌ Lỗi xảy ra tại bước: {script_name} (Mã lỗi: {res.returncode})")
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="Chạy YouTube Custom Data Pipeline")
    parser.add_argument("--step", type=int, choices=[1, 2, 3, 4, 5, 6], default=None, help="Chạy riêng 1 bước cụ thể")
    args = parser.parse_args()

    if args.step:
        script, desc = STEPS[args.step - 1]
        run_script(script, desc)
    else:
        print("\n🚀 BẮT ĐẦU CHẠY TOÀN BỘ DATA PIPELINE (TỪ BƯỚC 1 ĐẾN 6)...")
        for script, desc in STEPS:
            run_script(script, desc)
        print("\n🎉 TOÀN BỘ PIPELINE ĐÃ HOÀN THÀNH XUẤT SẮC!")


if __name__ == "__main__":
    main()

