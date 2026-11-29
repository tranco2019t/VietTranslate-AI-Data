# VietTranslate-AI — Data pipeline

Đề tài Real-Time Language Translation | Trần Vĩnh Cơ, Trần Quốc Huy.

## Mã nguồn
- `01_youtube_crawler/`: cấu hình, mã thu thập, căn chỉnh, làm sạch và notebook kiểm tra phụ đề.
- `02_data_processing/01_eda_and_cleaning.ipynb`: notebook EDA gốc có output, dùng làm căn cứ chính cho quy trình thực nghiệm.
- `02_data_processing/02_clean_and_merge_datasets.py`: script hỗ trợ tích hợp/làm sạch; không thay thế notebook EDA gốc.
- `02_data_processing/03_subsample_50pct_and_export.py`: lấy mẫu ngẫu nhiên không hoàn lại bằng pandas (frac=0.5, seed=42); khôi phục từ code nhóm cung cấp. Chưa đối chiếu từng dòng với Train đã dùng.
- `02_data_processing/04_verify_data_leakage.py`: script hỗ trợ kiểm tra trùng nguyên cặp và câu nguồn >=6 từ trên Dev/Test; không kiểm tra toàn bộ các dạng rò rỉ, không tự kiểm tra IWSLT15.

## Dữ liệu
| Bộ dữ liệu | Số cặp | Tệp |
|---|---:|---|
| PhoMT | 3.015.869 | `Dataset/phomt_full.csv` (tải riêng) |
| YouTube đã xử lý | 9.852 | `03_sample_data/youtube_custom_clean.csv` |
| IWSLT15 | 1.261 | `Dataset/IWSLT15/` (trong ZIP Dataset riêng) |
| Train | 1.488.148 | `Dataset/output_clean_50pct/train.en` và `train.vi` (tải riêng) |
| Dev | 3.000 | `Dataset/output_clean_50pct/dev.en` và `dev.vi` |
| Test | 3.000 | `Dataset/output_clean_50pct/test.en` và `test.vi` |
| IWSLT15 | 1.261 | `Dataset/output_clean_50pct/test_iwslt.en` và `test_iwslt.vi` |

Bộ dữ liệu đầy đủ nằm trong Dataset.zip do nhóm cung cấp, không kèm trong gói GitHub này. Hai tệp IWSLT15 trong bộ chính trùng byte với bản riêng. Số dòng/bản ghi đã được đối chiếu trực tiếp. Link Kaggle được ghi trong log thực nghiệm: https://www.kaggle.com/datasets/vnhctrn/big-data-ck-new (cần kiểm tra quyền truy cập và phiên bản). Link dữ liệu đầy đủ: bổ sung link Drive/Kaggle công khai khi nộp.


## Chạy / tái lập
Cài thư viện bằng `python -m pip install -r requirements.txt`. Mở notebook EDA, cập nhật đường dẫn tới dữ liệu thật. Bước lấy mẫu cần thư mục `output_clean` đầy đủ (không nằm trong Dataset.zip), chạy từ thư mục repo:

```bash
python 02_data_processing/03_subsample_50pct_and_export.py --input_dir output_clean --output_dir output_clean_50pct --ratio 0.5 --seed 42
```

Để kiểm tra Dev/Test bằng script hỗ trợ, chỉ định đường dẫn thật:

```bash
python 02_data_processing/04_verify_data_leakage.py --data_dir Dataset/output_clean_50pct
```

