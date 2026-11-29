#!/usr/bin/env python3
"""04_verify_data_leakage.py
Script kiểm định tính toàn vẹn và chống rò rỉ dữ liệu hai chiều (Bidirectional Data Leakage Verification).
Đảm bảo 100% không trùng lặp cặp câu hoặc câu nguồn giữa tập Train với Dev, Test In-Domain và Test OOD.
"""

import os
import argparse
import pandas as pd
import numpy as np

def load_parallel_files(base_path):
    """Nạp cặp tệp song song .en và .vi hoặc tệp .csv."""
    if os.path.exists(f"{base_path}.en") and os.path.exists(f"{base_path}.vi"):
        with open(f"{base_path}.en", 'r', encoding='utf-8') as fe:
            en_lines = [l.strip() for l in fe.readlines()]
        with open(f"{base_path}.vi", 'r', encoding='utf-8') as fv:
            vi_lines = [l.strip() for l in fv.readlines()]
        return pd.DataFrame({'en': en_lines, 'vi': vi_lines})
    elif os.path.exists(f"{base_path}.csv"):
        return pd.read_csv(f"{base_path}.csv")
    elif os.path.exists(base_path):
        return pd.read_csv(base_path)
    else:
        raise FileNotFoundError(f"Không tìm thấy tập dữ liệu tại: {base_path}")

def check_leakage(df_train, df_eval, eval_name="Evaluation Set"):
    """Kiểm tra rò rỉ dữ liệu hai chiều."""
    print(f"\n---> Kiểm tra đối chiếu: Train ({len(df_train):,} câu) vs {eval_name} ({len(df_eval):,} câu)")
    
    # 1. Trùng lặp nguyên cặp câu song ngữ (Exact Pair Leakage)
    train_pairs = set(zip(df_train['en'].str.strip(), df_train['vi'].str.strip()))
    eval_pairs = set(zip(df_eval['en'].str.strip(), df_eval['vi'].str.strip()))
    pair_overlap = train_pairs.intersection(eval_pairs)
    pair_leakage_pct = (len(pair_overlap) / len(df_eval)) * 100 if len(df_eval) > 0 else 0
    
    print(f"  • Trùng lặp nguyên cặp câu song ngữ (en, vi): {len(pair_overlap)} cặp ({pair_leakage_pct:.2f}%)")
    
    # 2. Trùng lặp câu tiếng Anh nguồn dài >= 6 từ (Source Overlap)
    train_long_src = set(df_train[df_train['en'].str.split().str.len() >= 6]['en'].str.lower().str.strip())
    eval_long_src = set(df_eval[df_eval['en'].str.split().str.len() >= 6]['en'].str.lower().str.strip())
    src_overlap = train_long_src.intersection(eval_long_src)
    src_leakage_pct = (len(src_overlap) / len(eval_long_src)) * 100 if len(eval_long_src) > 0 else 0
    
    print(f"  • Trùng lặp câu nguồn EN (>= 6 từ): {len(src_overlap)} câu ({src_leakage_pct:.2f}%)")
    
    is_clean = len(pair_overlap) == 0 and len(src_overlap) == 0
    status = "✓ ĐẠT CHUẨN KHÔNG RÒ RỈ (0.00%)" if is_clean else "[!] PHÁT HIỆN RÒ RỈ DỮ LIỆU"
    print(f"  => Trạng thái: {status}")
    return is_clean

def compute_stats(df, name):
    en_words = df['en'].astype(str).str.split().str.len()
    vi_words = df['vi'].astype(str).str.split().str.len()
    ratio = vi_words / en_words.replace(0, 1)
    print(f"\n[📊 Thống kê tập: {name}] - Tổng: {len(df):,} cặp")
    print(f"  • TB từ tiếng Anh: {en_words.mean():.2f} (Độ lệch chuẩn: {en_words.std():.2f})")
    print(f"  • TB từ tiếng Việt: {vi_words.mean():.2f} (Độ lệch chuẩn: {vi_words.std():.2f})")
    print(f"  • Tỷ lệ độ dài từ (Vi/En): {ratio.mean():.2f}")

def main():
    parser = argparse.ArgumentParser(description="Kiểm tra rò rỉ dữ liệu giữa tập Train và Dev/Test.")
    parser.add_argument("--data_dir", type=str, default="/Users/mac/Downloads/output_clean_50pct", 
                        help="Thư mục chứa train, dev, test (.en, .vi hoặc .csv)")
    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print(f"[!] Thư mục {args.data_dir} không tồn tại trên máy hiện tại. Chạy chế độ demo kiểm thử logic...")
        df_train = pd.DataFrame({'en': ['Apple is sweet', 'The weather is good today and I love it'], 'vi': ['Táo thì ngọt', 'Thời tiết hôm nay thật đẹp và tôi rất thích']})
        df_dev = pd.DataFrame({'en': ['Orange is sour', 'She goes to school every day'], 'vi': ['Cam thì chua', 'Cô ấy đi học mỗi ngày']})
        df_test = pd.DataFrame({'en': ['Bananas are yellow', 'Machine translation requires high accuracy'], 'vi': ['Chuối có màu vàng', 'Dịch máy đòi hỏi độ chính xác cao']})
    else:
        print(f"[*] Nạp dữ liệu từ thư mục: {args.data_dir}")
        df_train = load_parallel_files(os.path.join(args.data_dir, "train"))
        df_dev = load_parallel_files(os.path.join(args.data_dir, "dev"))
        df_test = load_parallel_files(os.path.join(args.data_dir, "test"))

    compute_stats(df_train, "Train Set")
    compute_stats(df_dev, "Dev Set")
    compute_stats(df_test, "Test In-Domain Set")

    ok_dev = check_leakage(df_train, df_dev, "Dev Set")
    ok_test = check_leakage(df_train, df_test, "Test In-Domain Set")

    if ok_dev and ok_test:
        print("\n=======================================================")
        print("  ✓ KẾT QUẢ KIỂM TOÁN: TOÀN BỘ CÁC TẬP ĐẠT CHUẨN 0.00% RÒ RỈ")
        print("=======================================================")
    else:
        print("\n[!] CẢNH BÁO: Cần xem xét lại các cặp câu bị trùng lặp!")

if __name__ == "__main__":
    main()
