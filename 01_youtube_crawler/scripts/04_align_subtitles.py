#!/usr/bin/env python3
"""Chặng 3 - Bước 4: Parse VTT, Gom câu và Căn chỉnh ngữ nghĩa (Alignment)
Đọc file VTT từ data/raw/, phân tách cues, gom câu hoàn chỉnh và dùng mô hình
Sentence Transformer để căn chỉnh động (1-1, 1-2, 2-1) trong cửa sổ thời gian.

Xuất ra:
  - data/processed/aligned.jsonl (cặp câu đạt độ tương đồng)
  - data/rejected/alignment_low_confidence.jsonl (các cặp câu nghi ngờ)

Cách dùng:
    python scripts/04_align_subtitles.py
"""
import argparse
import html
import json
import re
from pathlib import Path
from tqdm import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_FILE = BASE_DIR / "data" / "raw" / "video_metadata.jsonl"
OUT_ALIGNED = BASE_DIR / "data" / "processed" / "aligned.jsonl"
OUT_REJECTED = BASE_DIR / "data" / "rejected" / "alignment_low_confidence.jsonl"

(BASE_DIR / "data" / "processed").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data" / "rejected").mkdir(parents=True, exist_ok=True)


def parse_vtt_time(time_str):
    parts = time_str.strip().split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return 0.0


def parse_vtt_file(file_path):
    """Bóc tách các cue từ file WebVTT (tự động loại bỏ các dòng credit người dịch)."""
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
                cues.append({"start": start, "end": end, "text": full_text})
        else:
            i += 1

    return cues


def merge_cues_to_sentences(cues, max_pause=1.2):
    """Gom các cue rời rạc thành câu hoàn chỉnh theo dấu chấm câu hoặc pause."""
    if not cues:
        return []

    sentences = []
    curr = []
    term_punct = re.compile(r"[\.!\?…]+[\"'\)\]]?$")

    for cue in cues:
        if not curr:
            curr.append(cue)
        else:
            prev = curr[-1]
            pause = cue["start"] - prev["end"]
            is_prev_end = bool(term_punct.search(prev["text"].strip()))
            # Tránh ngắt câu nhầm nếu lỗi chấm câu của người dịch mà câu sau viết thường liên tiếp
            next_starts_lower = cue["text"] and cue["text"][0].islower()

            if (is_prev_end and not (next_starts_lower and pause < 0.35)) or pause > max_pause:
                text = " ".join(c["text"] for c in curr).strip()
                sentences.append({
                    "start": round(curr[0]["start"], 2),
                    "end": round(curr[-1]["end"], 2),
                    "text": text
                })
                curr = [cue]
            else:
                curr.append(cue)

    if curr:
        text = " ".join(c["text"] for c in curr).strip()
        sentences.append({
            "start": round(curr[0]["start"], 2),
            "end": round(curr[-1]["end"], 2),
            "text": text
        })

    return sentences


def align_video(en_sents, vi_sents, model, time_window=3.0, high_thresh=0.72):
    if not en_sents or not vi_sents:
        return [], []

    # Mã hóa hàng loạt toàn bộ ứng viên 1 câu & 2 câu liên tiếp một lần duy nhất (tăng tốc ~10x)
    en_single_texts = [e["text"] for e in en_sents]
    en_pair_texts = [f"{en_sents[k]['text']} {en_sents[k+1]['text']}" for k in range(len(en_sents) - 1)]
    vi_single_texts = [v["text"] for v in vi_sents]
    vi_pair_texts = [f"{vi_sents[k]['text']} {vi_sents[k+1]['text']}" for k in range(len(vi_sents) - 1)]

    emb_en_1 = model.encode(en_single_texts, normalize_embeddings=True, show_progress_bar=False)
    emb_en_2 = model.encode(en_pair_texts, normalize_embeddings=True, show_progress_bar=False) if en_pair_texts else None
    emb_vi_1 = model.encode(vi_single_texts, normalize_embeddings=True, show_progress_bar=False)
    emb_vi_2 = model.encode(vi_pair_texts, normalize_embeddings=True, show_progress_bar=False) if vi_pair_texts else None

    accepted, low_conf = [], []
    i = 0
    j_start = 0

    while i < len(en_sents):
        e1 = en_sents[i]
        e2 = en_sents[i + 1] if i + 1 < len(en_sents) else None

        candidates = []
        for j in range(j_start, len(vi_sents)):
            v1 = vi_sents[j]
            v2 = vi_sents[j + 1] if j + 1 < len(vi_sents) else None

            is_overlap = not (v1["end"] < e1["start"] - time_window or v1["start"] > e1["end"] + time_window)
            if not is_overlap:
                if v1["start"] > e1["end"] + time_window:
                    break
                continue

            # 1-1
            sim_1_1 = float(np.dot(emb_en_1[i], emb_vi_1[j]))
            candidates.append({
                "type": "1-1", "i_step": 1, "j_step": 1, "j_idx": j,
                "en": e1["text"], "vi": v1["text"], "score": sim_1_1,
                "start": min(e1["start"], v1["start"]), "end": max(e1["end"], v1["end"])
            })

            # 1-2
            if v2 and emb_vi_2 is not None and (v2["end"] <= e1["end"] + time_window):
                sim_1_2 = float(np.dot(emb_en_1[i], emb_vi_2[j]))
                candidates.append({
                    "type": "1-2", "i_step": 1, "j_step": 2, "j_idx": j,
                    "en": e1["text"], "vi": f"{v1['text']} {v2['text']}", "score": sim_1_2,
                    "start": min(e1["start"], v1["start"]), "end": max(e1["end"], v2["end"])
                })

            # 2-1
            if e2 and emb_en_2 is not None and (e2["end"] <= v1["end"] + time_window):
                sim_2_1 = float(np.dot(emb_en_2[i], emb_vi_1[j]))
                candidates.append({
                    "type": "2-1", "i_step": 2, "j_step": 1, "j_idx": j,
                    "en": f"{e1['text']} {e2['text']}", "vi": v1["text"], "score": sim_2_1,
                    "start": min(e1["start"], v1["start"]), "end": max(e2["end"], v1["end"])
                })

        if not candidates:
            i += 1
            continue

        best = max(candidates, key=lambda c: c["score"])
        best_score = best["score"]

        record = {
            "start": round(best["start"], 2),
            "end": round(best["end"], 2),
            "en": best["en"],
            "vi": best["vi"],
            "quality_score": round(best_score, 4),
            "alignment_method": f"semantic_{best['type']}"
        }

        if best_score >= high_thresh:
            accepted.append(record)
            i += best["i_step"]
            j_start = best["j_idx"] + best["j_step"]
        elif best_score >= 0.50:
            low_conf.append(record)
            i += 1
            if best["type"] == "1-1":
                j_start = max(j_start, best["j_idx"] + 1)
        else:
            i += 1

    return accepted, low_conf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=None, help="Dừng sớm khi đạt ngưỡng cặp câu này")
    args = parser.parse_args()

    if not METADATA_FILE.exists():
        print(f"❌ Không tìm thấy {METADATA_FILE}. Vui lòng chạy scripts/03_download_subtitles.py trước.")
        return

    videos = []
    with open(METADATA_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                videos.append(json.loads(line))

    print(f"\n================ BẮT ĐẦU ALIGNMENT PHỤ ĐỀ ================")
    print(f"Tổng số video cần căn chỉnh: {len(videos)}")
    print("⚡ Đang nạp mô hình Sentence Transformer đa ngôn ngữ...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    all_accepted = []
    all_low_conf = []

    pbar = tqdm(videos, desc="Aligning subtitles")
    for v in pbar:
        if args.max_pairs and len(all_accepted) >= args.max_pairs:
            print(f"\n🛑 Đã đạt mục tiêu {len(all_accepted)}/{args.max_pairs} cặp câu, dừng Alignment!")
            break

        en_path = BASE_DIR / v["en_file"]
        vi_path = BASE_DIR / v["vi_file"]
        if not (en_path.exists() and vi_path.exists()):
            continue

        cues_en = parse_vtt_file(en_path)
        cues_vi = parse_vtt_file(vi_path)

        sents_en = merge_cues_to_sentences(cues_en)
        sents_vi = merge_cues_to_sentences(cues_vi)

        acc, low = align_video(sents_en, sents_vi, model)

        for r in acc:
            r.update({"video_id": v["video_id"], "topic": v.get("topic", "general"), "channel": v.get("channel", "unknown")})
        for r in low:
            r.update({"video_id": v["video_id"], "topic": v.get("topic", "general"), "channel": v.get("channel", "unknown")})

        all_accepted.extend(acc)
        all_low_conf.extend(low)
        pbar.set_postfix({"Pairs": len(all_accepted)})

    with open(OUT_ALIGNED, "w", encoding="utf-8") as f:
        for item in all_accepted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(OUT_REJECTED, "w", encoding="utf-8") as f:
        for item in all_low_conf:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n================📊 ALIGNMENT REPORT ================")
    print(f"✅ Số cặp câu căn chỉnh thành công: {len(all_accepted)}")
    print(f"⚠️ Số cặp câu nghi ngờ (low-conf):  {len(all_low_conf)}")
    print(f"💾 File lưu tại:                    {OUT_ALIGNED}")
    print(f"👉 Tiếp theo hãy chạy: python scripts/05_clean_data.py")


if __name__ == "__main__":
    main()

