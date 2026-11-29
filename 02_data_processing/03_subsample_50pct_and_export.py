#!/usr/bin/env python3
"""
MA NGUON LAY MAU 50% DU LIEU HUAN LUYEN (SUBSAMPLING 50% PIPELINE)
De tai: REAL-TIME-TRANSLATE-LANGUAGE
Mon hoc: Gioi thieu ve Du lieu lon (Big Data) - IUH
Giang vien huong dan: TS. Bui Thanh Hung
Nhom thuc hien: Tran Vinh Co, Tran Quoc Huy

Du lieu Train day du theo bao cao: 2.976.296 cap cau.
Lay mau ngau nhien khong hoan lai bang pandas, frac=0.5, seed=42,
cho 1.488.148 cap cau neu dau vao co dung so dong tren.
Giu nguyen Dev, Test noi bo va IWSLT15 neu cac tep nguon ton tai.
Thong ke do dai va so buoc duoc tinh tu du lieu dau vao khi chay.
So buoc chia nguyen cho batch 64 khong phai gioi han max_steps
23.250 duoc dat rieng trong notebook huan luyen.
Kiem tra ro ri du lieu duoc thuc hien o buoc rieng.

Ma do nhom cung cap, phuc hoi dinh dang khi dan qua chat;
chua doi chieu ket qua lay mau voi tep Train da dung tren Kaggle.
"""

import os
import shutil
import argparse
import pandas as pd
import numpy as np


def create_50pct_subsample(
    input_dir="output_clean",
    output_dir="output_clean_50pct",
    sample_ratio=0.5,
    seed=42
):
    print("=" * 70)
    print("BAT DAU QUY TRINH LAY MAU 50% DU LIEU HUAN LUYEN CHUAN HOA")
    print(f"  - Thu muc nguon      : {os.path.abspath(input_dir)}")
    print(f"  - Thu muc dich       : {os.path.abspath(output_dir)}")
    print(f"  - Ty le lay mau      : {sample_ratio * 100:.1f}%")
    print(f"  - Random Seed co dinh: {seed}")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    train_en_path = os.path.join(input_dir, "train.en")
    train_vi_path = os.path.join(input_dir, "train.vi")

    if not os.path.exists(train_en_path) or not os.path.exists(train_vi_path):
        raise FileNotFoundError(f"Khong tim thay file train.en hoac train.vi trong {input_dir}")

    # Buoc 1: Doc du lieu train goc
    print("\n[Buoc 1/4] Dang nap du lieu train.en va train.vi goc...")
    with open(train_en_path, "r", encoding="utf-8") as f:
        en_lines = [line.strip() for line in f]
    with open(train_vi_path, "r", encoding="utf-8") as f:
        vi_lines = [line.strip() for line in f]

    total_orig = len(en_lines)
    assert len(en_lines) == len(vi_lines), "Loi: So dong file EN va VI khong khop nhau!"
    print(f"  [OK] Da nap thanh cong: {total_orig:,} cap cau Train goc.")

    # Buoc 2: Lay mau ngau nhien co seed co dinh
    print("\n[Buoc 2/4] Tien hanh lay mau ngau nhien (Reproducible Sampling)...")
    df_train = pd.DataFrame({"en": en_lines, "vi": vi_lines})
    df_sampled = df_train.sample(frac=sample_ratio, random_state=seed).reset_index(drop=True)
    total_sampled = len(df_sampled)
    print(f"  [OK] So cap cau sau lay mau: {total_sampled:,} cap cau.")
    print(f"  [OK] Ty le giu lai: {total_orig:,} -> {total_sampled:,} ({total_sampled / total_orig * 100:.2f}%)")

    # Buoc 3: Ghi file train.en va train.vi moi
    print("\n[Buoc 3/4] Dang ghi file train.en va train.vi da lay mau...")
    out_train_en = os.path.join(output_dir, "train.en")
    out_train_vi = os.path.join(output_dir, "train.vi")

    with open(out_train_en, "w", encoding="utf-8") as f:
        f.write("\n".join(df_sampled["en"]) + "\n")
    with open(out_train_vi, "w", encoding="utf-8") as f:
        f.write("\n".join(df_sampled["vi"]) + "\n")

    size_en = os.path.getsize(out_train_en) / (1024 * 1024)
    size_vi = os.path.getsize(out_train_vi) / (1024 * 1024)
    print(f"  [OK] Ghi xong: {out_train_en} ({size_en:.2f} MiB)")
    print(f"  [OK] Ghi xong: {out_train_vi} ({size_vi:.2f} MiB)")

    # Buoc 4: Sao chep nguyen ven cac tap Dev, Test In-Domain va Test OOD (IWSLT15)
    print("\n[Buoc 4/4] Sao chep nguyen ven cac tap Dev, Test va Test OOD...")
    eval_files = [
        "dev.en", "dev.vi",
        "test.en", "test.vi",
        "test_iwslt.en", "test_iwslt.vi"
    ]

    for fname in eval_files:
        src = os.path.join(input_dir, fname)
        dst = os.path.join(output_dir, fname)
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            lines = sum(1 for _ in open(dst, "r", encoding="utf-8"))
            print(f"  [OK] Da sao chep: {fname:15s} ({lines:,} dong)")
        else:
            print(f"  [CANH BAO] Khong tim thay {src}")

    # Buoc 5: Tinh toan thong ke phan phoi
    print("\n" + "=" * 70)
    print("THONG KE PHAN PHOI DU LIEU SAU KHI LAY MAU:")
    print("-" * 70)
    en_words = df_sampled["en"].apply(lambda x: len(str(x).split()))
    vi_words = df_sampled["vi"].apply(lambda x: len(str(x).split()))
    print(f"  - Do dai TB tieng Anh (tu) : {en_words.mean():.2f}")
    print(f"  - Do dai TB tieng Viet (tu): {vi_words.mean():.2f}")
    print(f"  - Ty le do dai (Vi / En)   : {vi_words.mean() / en_words.mean():.2f}")
    print(f"  - So batch 64 day du (chia nguyen): {total_sampled // 64:,}")
    print("=" * 70)
    print("[HOAN TAT] Da tao bo du lieu lay mau!")


def main():
    parser = argparse.ArgumentParser(description="Lay mau 50% du lieu huan luyen NMT Anh - Viet")
    parser.add_argument("--input_dir", default="output_clean", help="Thu muc chua du lieu goc day du")
    parser.add_argument("--output_dir", default="output_clean_50pct", help="Thu muc xuat du lieu 50%")
    parser.add_argument("--ratio", type=float, default=0.5, help="Ty le lay mau (mac dinh 0.5)")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngau nhien co dinh (mac dinh 42)")
    args = parser.parse_args()

    create_50pct_subsample(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        sample_ratio=args.ratio,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
