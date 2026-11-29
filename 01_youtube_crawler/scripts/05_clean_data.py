#!/usr/bin/env python3
"""Chặng 4 - Bước 5: Làm sạch và Khử trùng lặp 2 tầng (Không tự ý chia Train/Test)
Đọc data/processed/aligned.jsonl:
  - Giải mã HTML entities (&amp;, &#39;...) và loại bỏ thẻ/ký hiệu rác.
  - Lọc theo tỷ lệ độ dài (tránh câu quá ngắn hoặc quá chênh lệch).
  - Khử trùng lặp Tầng 1 (Exact Deduplication + Đối chiếu corpus ngoài như PhoMT/IWSLT15/OPUS-100 nếu có).
  - Khử trùng lặp Tầng 2 (Semantic Deduplication dùng embedding cosine >= 0.96).
  - Ghi lại các câu bị loại vào data/rejected/cleaning_rejected.jsonl để theo dõi minh bạch.

Xuất ra:
  - data/processed/cleaned.jsonl (Một tập dữ liệu sạch thống nhất, giữ nguyên thứ tự tự nhiên)

Cách dùng:
    python scripts/05_clean_data.py
    python scripts/05_clean_data.py --external-dir data/external
"""
import argparse
import html
import json
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
IN_ALIGNED = BASE_DIR / "data" / "processed" / "aligned.jsonl"
OUT_CLEANED = BASE_DIR / "data" / "processed" / "cleaned.jsonl"
OUT_REJECTED = BASE_DIR / "data" / "rejected" / "cleaning_rejected.jsonl"


def clean_text(t):
    t = html.unescape(t)
    t = re.sub(r"<[^>]+>|\[[^\]]*\]|\([^\)]*\)|♪", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_for_dedup(t):
    t = t.lower()
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def is_valid_quality(en, vi):
    if len(en) < 5 or len(vi) < 5:
        return False, "too_short"
    if en.strip().lower() == vi.strip().lower():
        return False, "identical_untranslated"
    w_en = len(en.split())
    w_vi = len(vi.split())
    ratio = max(w_en, w_vi) / max(min(w_en, w_vi), 1)
    if ratio > 3.2:
        return False, f"length_ratio_mismatch ({w_en}:{w_vi})"
    return True, "ok"


def load_external_corpus(external_dir):
    """Đọc các câu EN đã chuẩn hóa từ tập ngoài (PhoMT, IWSLT15, OPUS-100) để tránh trùng lặp."""
    ext_set = set()
    ext_path = Path(external_dir)
    if not ext_path.exists():
        return ext_set
    for file in ext_path.glob("*"):
        if file.suffix in (".txt", ".en"):
            for line in file.read_text(encoding="utf-8", errors="ignore").splitlines():
                norm = normalize_for_dedup(line)
                if norm:
                    ext_set.add(norm)
        elif file.suffix == ".jsonl":
            for line in file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if "en" in obj:
                        ext_set.add(normalize_for_dedup(obj["en"]))
    return ext_set


def semantic_dedup(records, model, threshold=0.96):
    """Loại bỏ các câu gần giống nhau về ngữ nghĩa (Semantic Near-Duplicates)."""
    if len(records) <= 1:
        return records, []

    texts = [r["en"] for r in records]
    embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    keep = []
    keep_mat = np.empty_like(embs)
    keep_count = 0
    dropped = []

    for i, r in enumerate(records):
        emb = embs[i]
        is_dup = False
        if keep_count > 0:
            sims = keep_mat[:keep_count] @ emb
            max_sim = float(np.max(sims))
            if max_sim >= threshold:
                is_dup = True
                r_copy = dict(r)
                r_copy["reject_reason"] = f"semantic_duplicate (sim={max_sim:.3f})"
                dropped.append(r_copy)
        if not is_dup:
            keep.append(r)
            keep_mat[keep_count] = emb
            keep_count += 1

    return keep, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-dir", default=str(BASE_DIR / "data" / "external"), help="Thư mục chứa tập ngoài (PhoMT/IWSLT15/OPUS-100)")
    parser.add_argument("--semantic-thresh", type=float, default=0.96, help="Ngưỡng loại câu gần giống nhau")
    parser.add_argument("--max-rows", type=int, default=None, help="Giới hạn tối đa số dòng xuất ra nếu cần")
    args = parser.parse_args()

    if not IN_ALIGNED.exists():
        print(f"❌ Không tìm thấy {IN_ALIGNED}. Vui lòng chạy scripts/04_align_subtitles.py trước.")
        return

    records = []
    with open(IN_ALIGNED, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    print(f"\n================ BẮT ĐẦU CLEANING & DEDUPLICATION ================")
    print(f"Tổng cặp câu đầu vào: {len(records)}")

    rejected_records = []

    # 1. Làm sạch & Lọc chất lượng (độ dài, ký tự)
    valid_records = []
    for r in records:
        en = clean_text(r["en"])
        vi = clean_text(r["vi"])
        ok, reason = is_valid_quality(en, vi)
        if ok:
            r["en"] = en
            r["vi"] = vi
            valid_records.append(r)
        else:
            r_copy = dict(r)
            r_copy["reject_reason"] = reason
            rejected_records.append(r_copy)

    print(f"1. Sau lọc độ dài & làm sạch:    {len(valid_records)} cặp (Loại {len(records) - len(valid_records)})")

    # 2. Tầng 1: Exact Deduplication (+ External Corpus check)
    external_set = load_external_corpus(args.external_dir)
    if external_set:
        print(f"   (Đã nạp {len(external_set)} câu đối chiếu từ corpus ngoài)")

    seen = set()
    exact_unique = []
    for r in valid_records:
        norm_en = normalize_for_dedup(r["en"])
        norm_vi = normalize_for_dedup(r["vi"])
        key = (norm_en, norm_vi)

        if norm_en in external_set:
            r_copy = dict(r)
            r_copy["reject_reason"] = "duplicate_with_external_corpus"
            rejected_records.append(r_copy)
        elif key in seen:
            r_copy = dict(r)
            r_copy["reject_reason"] = "exact_duplicate"
            rejected_records.append(r_copy)
        else:
            seen.add(key)
            exact_unique.append(r)

    print(f"2. Sau Exact Deduplication:      {len(exact_unique)} cặp (Loại {len(valid_records) - len(exact_unique)})")

    # 3. Tầng 2: Semantic Deduplication
    print("⚡ Đang chạy Semantic Deduplication (lọc câu trùng ý)...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    final_data, sem_dropped = semantic_dedup(exact_unique, model, threshold=args.semantic_thresh)
    rejected_records.extend(sem_dropped)

    print(f"3. Sau Semantic Deduplication:   {len(final_data)} cặp (Loại {len(sem_dropped)} câu trùng ý)")

    if args.max_rows and len(final_data) > args.max_rows:
        final_data = final_data[:args.max_rows]
        print(f"4. Cắt đúng mục tiêu --max-rows: {len(final_data)} cặp")

    # 4. Xuất dữ liệu thống nhất (không tự ý chia train/val/test)
    with open(OUT_CLEANED, "w", encoding="utf-8") as f:
        for r in final_data:
            out_obj = {
                "en": r["en"],
                "vi": r["vi"],
                "source": f"youtube_{r.get('channel', 'custom').lower().replace(' ', '_')}",
                "domain": r.get("topic", "general"),
                "quality_score": r.get("quality_score", 1.0),
                "alignment_method": r.get("alignment_method", "semantic"),
                "video_id": r.get("video_id"),
                "start": r.get("start"),
                "end": r.get("end"),
            }
            f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    with open(OUT_REJECTED, "w", encoding="utf-8") as f:
        for r in rejected_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n================📊 CLEANING REPORT ================")
    print(f"✅ Tổng cặp câu sạch giữ lại:    {len(final_data)}")
    print(f"❌ Tổng câu bị loại (tổng hợp):  {len(rejected_records)}")
    print(f"💾 Dataset sạch lưu tại:         {OUT_CLEANED}")
    print(f"💾 Log câu bị loại lưu tại:      {OUT_REJECTED}")
    print(f"👉 Tiếp theo hãy chạy: python scripts/06_generate_report.py")


if __name__ == "__main__":
    main()
