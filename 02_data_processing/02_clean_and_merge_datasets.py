#!/usr/bin/env python3
"""02_clean_and_merge_datasets.py
Script tự động hóa quy trình làm sạch dữ liệu lớn 7 bước (Big Data Cleaning Pipeline)
Gộp ngữ liệu PhoMT (báo chí), YouTube (hội thoại tự thu thập) và IWSLT15.
"""

import os
import re
import html
import unicodedata
import argparse
import pandas as pd
import numpy as np

def clean_technical_noise(text):
    """Làm sạch ký tự điều khiển, thẻ subtitle, URL, decode HTML và chuẩn hóa Unicode NFC."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)                                # Giải mã thực thể HTML (&amp;, &quot;,...)
    t = re.sub(r'\{[^}]*\}', '', t)                        # Xóa mã định dạng phụ đề {\cH0000FF}...
    t = re.sub(r'https?://\S+|www\.\S+', '', t)            # Xóa đường dẫn URL
    t = re.sub(r'\[\s*(?:Music|Laughter|Applause|Tiếng nhạc|Tiếng cười|Vỗ tay)\s*\]', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\(\s*(?:Music|Laughter|Applause|Tiếng nhạc|Tiếng cười|Vỗ tay)\s*\)', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+', ' ', t).strip()                     # Gom khoảng trắng thừa
    t = unicodedata.normalize('NFC', t)                    # Chuẩn hóa tổ hợp ký tự tiếng Việt dạng dựng sẵn NFC
    return t

def is_noise_or_untranslated(row):
    """Kiểm tra câu rác kỹ thuật hoặc câu chưa dịch (EN giống hệt VI)."""
    en = str(row['en']).strip()
    vi = str(row['vi']).strip()
    if en.lower() == vi.lower():
        return True
    # Kiểm tra tỷ lệ ký tự chữ cái
    en_letters = sum(1 for c in en if c.isalpha())
    vi_letters = sum(1 for c in vi if c.isalpha())
    if en_letters < 2 or vi_letters < 2:
        return True
    return False

def run_7step_cleaning(df_raw, verbose=True):
    """Thực thi chuỗi 7 bước tiền xử lý và làm sạch chất lượng cao."""
    if verbose:
        print(f"[*] Tổng số cặp câu đầu vào: {len(df_raw):,}")
    
    # Bước 1: Chuẩn hóa dấu gạch dưới '_' thành khoảng trắng
    df = df_raw.copy()
    df['en'] = df['en'].astype(str).str.replace('_', ' ')
    df['vi'] = df['vi'].astype(str).str.replace('_', ' ')
    if verbose:
        print("  [1/7] Đã chuẩn hóa toàn bộ dấu gạch dưới '_' thành dấu cách.")

    # Bước 2: Loại bỏ dữ liệu rỗng và trùng lặp hoàn toàn
    before_dup = len(df)
    df = df.dropna(subset=['en', 'vi'])
    df = df[(df['en'].str.strip() != '') & (df['vi'].str.strip() != '')]
    df = df.drop_duplicates(subset=['en', 'vi']).reset_index(drop=True)
    if verbose:
        print(f"  [2/7] Loại {before_dup - len(df):,} cặp rỗng/trùng lặp -> Còn: {len(df):,}")

    # Bước 3: Làm sạch rác kỹ thuật, thẻ phụ đề, mã HTML, chuẩn hóa Unicode NFC
    df['en'] = df['en'].apply(clean_technical_noise)
    df['vi'] = df['vi'].apply(clean_technical_noise)
    df = df[(df['en'].str.strip() != '') & (df['vi'].str.strip() != '')].reset_index(drop=True)
    if verbose:
        print("  [3/7] Hoàn thành decode HTML, khử thẻ subtitle, chuẩn hóa Unicode NFC.")

    # Bước 4: Lọc độ dài câu từ vựng (2 <= length <= 100 từ)
    before_len = len(df)
    df['len_en'] = df['en'].apply(lambda x: len(x.split()))
    df['len_vi'] = df['vi'].apply(lambda x: len(x.split()))
    valid_len = (df['len_en'] >= 2) & (df['len_en'] <= 100) & (df['len_vi'] >= 2) & (df['len_vi'] <= 100)
    df = df[valid_len].reset_index(drop=True)
    if verbose:
        print(f"  [4/7] Lọc độ dài câu [2, 100 từ] (loại {before_len - len(df):,}) -> Còn: {len(df):,}")

    # Bước 5: Kiểm tra tỷ lệ độ dài câu (Length Ratio: 0.3 <= Vi/En <= 3.0)
    before_ratio = len(df)
    df['ratio'] = df['len_vi'] / df['len_en']
    df = df[(df['ratio'] >= 0.3) & (df['ratio'] <= 3.0)].reset_index(drop=True)
    if verbose:
        print(f"  [5/7] Lọc lệch gióng hàng tỷ lệ [0.3, 3.0] (loại {before_ratio - len(df):,}) -> Còn: {len(df):,}")

    # Bước 6: Loại bỏ câu chưa dịch (EN == VI) và câu lẫn tạp chất
    before_untrans = len(df)
    noise_mask = df.apply(is_noise_or_untranslated, axis=1)
    df = df[~noise_mask].reset_index(drop=True)
    if verbose:
        print(f"  [6/7] Loại bỏ câu chưa dịch/lẫn ngôn ngữ (loại {before_untrans - len(df):,}) -> Còn: {len(df):,}")

    # Bước 7: Cân bằng số lượng bản dịch cho mỗi câu tiếng Anh (tối đa 3 bản dịch/câu nguồn)
    before_cap = len(df)
    df = df.groupby('en').head(3).reset_index(drop=True)
    if verbose:
        print(f"  [7/7] Cân bằng đa bản dịch (tối đa 3 bản dịch/câu EN, loại {before_cap - len(df):,}) -> Còn: {len(df):,}")

    df_clean = df[['en', 'vi']].copy()
    if verbose:
        print(f"[✓] HOÀN TẤT: Dữ liệu sạch đầu ra đạt: {len(df_clean):,} cặp câu song ngữ chuẩn.")
    return df_clean

def main():
    parser = argparse.ArgumentParser(description="Chạy quy trình làm sạch dữ liệu lớn 7 bước cho NMT Anh - Việt.")
    parser.add_argument("--phomt", type=str, default=None, help="Đường dẫn file phomt_full.csv (nếu có)")
    parser.add_argument("--youtube", type=str, default="../03_sample_data/youtube_custom_clean.csv", help="Đường dẫn file youtube_custom_clean.csv")
    parser.add_argument("--output", type=str, default="./cleaned_dataset.csv", help="Đường dẫn lưu file CSV sau làm sạch")
    args = parser.parse_args()

    dfs = []
    if args.phomt and os.path.exists(args.phomt):
        print(f"[*] Nạp dữ liệu PhoMT từ: {args.phomt}")
        df_phomt = pd.read_csv(args.phomt)
        dfs.append(df_phomt[['en', 'vi']])
        
    if args.youtube and os.path.exists(args.youtube):
        print(f"[*] Nạp dữ liệu YouTube sạch từ: {args.youtube}")
        df_ytb = pd.read_csv(args.youtube)
        dfs.append(df_ytb[['en', 'vi']])

    if not dfs:
        print("[!] Không tìm thấy file đầu vào, tạo mẫu demo 100 câu để kiểm thử quy trình...")
        sample_data = {
            'en': ['Hello world!', 'How are you today?', 'Machine translation is great.', 'Artificial Intelligence'] * 25,
            'vi': ['Xin chào thế giới!', 'Hôm nay bạn thế nào?', 'Dịch máy rất tuyệt vời.', 'Trí tuệ nhân tạo'] * 25
        }
        df_raw = pd.DataFrame(sample_data)
    else:
        df_raw = pd.concat(dfs, ignore_index=True)

    df_cleaned = run_7step_cleaning(df_raw)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df_cleaned.to_csv(args.output, index=False, encoding='utf-8')
    print(f"[✓] Đã xuất file sạch thành công tại: {args.output}")

if __name__ == "__main__":
    main()
