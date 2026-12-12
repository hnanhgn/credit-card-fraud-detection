# Danh mục thí nghiệm và kế hoạch tái lập

Repo đã tách mã dùng chung, cấu hình và sáu notebook trình bày. Xem [README](README.md) để chạy dự án. Tên file trong hai bảng dưới đây tính từ [notebooks/archive/](notebooks/archive/). Có thể kiểm tra nội dung 14 notebook gốc bằng [danh sách SHA-256](notebooks/archive/manifest.json).

Đã kiểm tra cục bộ trên CPU với 5.000 dòng train và 1.000 dòng test, gồm 21 cấu hình mô hình, hai ensemble và một trial Optuna cho mỗi họ. Phần còn lại là đối chiếu các lượt huấn luyện đầy đủ với file Kaggle gốc và xác nhận điểm leaderboard.

## Dữ liệu và cách đọc kết quả

[Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/overview/about-the-tabular-playground-series) chấm ROC-AUC trên xác suất `is_fraud` của từng `id`. Theo dõi thêm Average Precision (AP) vì chỉ 11.689 trong 699.960 giao dịch train là gian lận, tương đương 1,67%.

Đã kiểm tra trực tiếp ba CSV trong `playground-series-s6e11/`. Có 24 đặc trưng gồm 13 cột số, 5 cột phân loại và 6 cờ boolean. Train và test có ID duy nhất, không giao nhau. Cả 299.984 ID test khớp thứ tự file mẫu. Không phát hiện ô rỗng.

Các điểm dưới đây lấy từ output đã lưu, chưa được tái lập bằng lần chạy mới. Holdout dùng một lần chia 80/20 có phân tầng. OOF là điểm tính trên toàn bộ dự đoán ngoài fold của 5 fold, khác với trung bình điểm từng fold. Tách riêng hai bảng và dành cột riêng cho public/private leaderboard khi có thông tin từ nhóm.

### Thử nghiệm holdout

| Notebook gốc | ROC-AUC | Kết quả cần giữ |
|---|---:|---|
| `xgboost/xg-baseline.ipynb` | 0.944963 | One-hot, dừng sớm ở 724 cây, huấn luyện lại trên toàn bộ train. |
| `xgboost/xg-baseline-fe.ipynb` | 0.944963 | Baseline vẫn đứng đầu. Thử riêng auth, amount và risk đều giảm điểm. Hai cell cuối đã bị comment dù còn output cũ. |
| `lightgbm/lgbm_fe.ipynb` | 0.945472 | Nhóm time đứng đầu. Cell xuất submission chọn cố định signals + cvv + merchant_risk, đạt 0.944969 khi validation. |
| `lightgbm/lgbm_fe_v2.ipynb` | 0.945472 | Time + CVV đạt 0.944942. Chọn và chạy lại time. Ba điểm trước đó được nhập sẵn. |
| `lightgbm/lgbm_optuna_oldfe.ipynb` | 0.946055 | Tối ưu time qua 30 trial. Trial 27, 3.210 cây, cung cấp tham số cho nhánh Digit TE. |

### Thử nghiệm 5-fold

| Notebook gốc | ROC-AUC OOF | Kết quả cần giữ |
|---|---:|---|
| `catboost/catboost default.ipynb` | 0.9446 | CatBoost xử lý trực tiếp các cột phân loại. |
| `catboost/catboost optuna.ipynb` | 0.9463 | Tối ưu 10 trial trên holdout rồi dùng 829 cây mỗi fold. |
| `catboost/catboost frequence encode.ipynb` | 0.9470 | Tái dùng tham số trên, đếm tần suất trên cả train và test. |
| `catboost/catboost te.ipynb` | 0.9501 | Target encoding (TE) phần nguyên, thập phân và giá trị chính xác. Tối ưu 20 trial, chạy GPU, dùng 6.075 cây sau khi giảm learning rate. |
| `xgboost/te-xgboost (2).ipynb` | Chưa có output | Toàn bộ 10 cell trùng phần đầu của bản Optuna. |
| `xgboost/te-xgboost-optuna (1).ipynb` | 0.950158 | Raw 0.947559 → thêm TE phần số 0.949610 → thêm exact TE 0.950121 → Optuna trên 2 fold rồi đánh giá 5 fold. Thứ tự thực thi hai cell cuối bị đảo, cần chạy lại từ đầu. |
| `lightgbm/lgbm_te_5fold.ipynb` | 0.95013415 | 24 cột gốc + 6 cột cents + 60 cột TE. Lưu dự đoán trung bình theo xác suất và theo thứ hạng. |
| `lightgbm/lgbm_te_optuna.ipynb` | 0.95047583 | Sàng lọc trên 3 fold, đánh giá lại 5 fold. Trộn 20% bản cũ và 80% bản mới đạt 0.95049881. |

Mức tăng của blend LightGBM chỉ khoảng 0.000023. Nhóm đã chọn trọng số trên chính bộ OOF dùng để báo điểm. Ghi đây là kết quả thăm dò và giữ riêng cấu hình từng mô hình.

### Ensemble ba họ mô hình

Đã lưu bản sao nguyên vẹn của [ensemble/ensemble.ipynb](notebooks/archive/ensemble/ensemble.ipynb). Notebook tự chạy lại LightGBM Digit TE với tham số cố định, rồi đọc thêm dự đoán XGBoost và CatBoost từ Kaggle Input. Kết quả trong notebook cho thấy đã nạp đủ ba mô hình.

| Mô hình | File OOF và test | Cột dự đoán | OOF AUC | AUC trung bình 5 fold |
|---|---|---|---:|---:|
| XGBoost Optuna | `xgb_opt_oof.csv`, `xgb_opt_test.csv` | `pred` dạng log-odds | 0.950161 | 0.950212 |
| LightGBM Digit TE v2 | `lgb_oof_v2.csv`, `lgb_test_v2.csv` | `lgb_pred` dạng xác suất | 0.950476 | 0.950568 |
| CatBoost TE | `oof_catboost_te.csv`, `submission.csv` của CatBoost | `oof`, `is_fraud` dạng xác suất | 0.950113 | 0.950152 |

Notebook ghép theo ID, đưa các dự đoán về log-odds rồi tính thêm thứ hạng chuẩn hóa riêng trên OOF và test. Với mỗi lượt đánh giá, tầng ensemble học trọng số trên bốn fold và chấm fold còn lại. Các dự đoán OOF của mô hình gốc được tái sử dụng nên đây là kiểm định chéo ở tầng ensemble. Notebook không huấn luyện lại toàn bộ các mô hình gốc bên trong từng lượt đánh giá đó.

| Phương pháp | AUC trung bình trên log-odds | AUC trung bình trên thứ hạng |
|---|---:|---:|
| Trung bình đều | 0.950781 | **0.950781** |
| Hill climbing | **0.950805** | 0.950799 |
| Nelder–Mead | 0.950781 | 0.950781 |
| Hồi quy logistic | 0.950784 | 0.950781 |

- **Điểm cao nhất** thuộc về `hill_logit`. Khi học trên toàn bộ OOF, trọng số XGBoost, LightGBM và CatBoost lần lượt là 25%, 50% và 25%. Điểm tính lại trên chính OOF này là 0.950742.
- **File chính** là `submission_ens_equal_rank.csv`, được sao chép thành `submission.csv`. Chênh lệch khoảng 0.000024 so với phương án đứng đầu nhỏ hơn ngưỡng `TIE_TOL = 0.00003`, nên notebook ưu tiên trung bình đều. Cả 5 fold đều cao hơn LightGBM đơn, trung bình tăng 0.000213. AUC trên toàn bộ OOF là 0.950727. File xuất là thứ hạng chuẩn hóa của trung bình ba thứ hạng với trọng số mỗi mô hình bằng 1/3.
- **Các file khác** gồm `submission_ens_hill_logit.csv` và `submission_ens_nm_logit.csv`. Chưa có thông tin xác nhận file nhóm đã chọn trên Kaggle.

#### Điều kiện chạy lại

1. Đối chiếu bản XGBoost gốc. Notebook Optuna hiện có chỉ xuất xác suất test. Hai biến `tuned_oof` và `tuned_test_margin` có thể dùng để xuất lại CSV log-odds. OOF AUC của bản đó là 0.950158, trong ensemble là 0.950161. Riêng fold 3 lần lượt đạt 0.955082 và 0.954849. Cần phân biệt hai lần chạy khi ghi kết quả.
2. Đọc mỗi cặp OOF/test từ cùng một lần chạy. Mã cũ ưu tiên file test trong thư mục đầu ra, nên lần chạy sau có thể đọc nhầm `submission.csv` của ensemble làm đầu vào CatBoost. Dùng đường dẫn tường minh theo mô hình, yêu cầu đủ ba cặp khi tái lập và kiểm tra ID, fold, thang đo.
3. Tách bước huấn luyện LightGBM khỏi bước blend để tái sử dụng dự đoán. Kiểm tra cả tám phương án, thứ tự xếp hạng trước khi làm tròn và quy tắc chọn khi điểm gần nhau. So sánh hàm `fast_auc` với `roc_auc_score` trên mẫu có điểm bằng nhau vì hàm cũ chưa tính nửa điểm cho cặp đồng hạng.

## Cấu trúc repo

Theo lựa chọn của nhóm, notebook trình bày cách làm và kết quả, mã Python dùng chung xử lý dữ liệu và huấn luyện trên cả máy local lẫn Kaggle. Giữ một notebook EDA, một notebook cho mỗi họ mô hình, một notebook ensemble và một notebook so sánh kết quả. Giữ nguyên các bản gốc để đối chiếu.

```text
ml/
├── README.md
├── PLAN.md
├── pyproject.toml
├── .gitignore
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_catboost.ipynb
│   ├── 03_lightgbm.ipynb
│   ├── 04_xgboost.ipynb
│   ├── 05_ensemble.ipynb
│   ├── 06_results.ipynb
│   └── archive/                  # 13 notebook mô hình và 1 notebook ensemble
├── configs/                      # catboost/, lightgbm/, xgboost/, ensembles/
├── src/fraud/
│   ├── data.py
│   ├── validation.py
│   ├── features/                 # thủ công, tần suất, khóa số, TE
│   ├── models/                   # mã riêng cho từng thư viện
│   ├── train.py
│   ├── tune.py
│   ├── ensemble/                 # ghép dự đoán theo ID và các cách kết hợp
│   └── outputs.py
├── scripts/                      # đóng gói src/ và configs/ cho Kaggle
├── tests/
├── reports/                      # bảng kết quả, biểu đồ, nguồn tham khảo
├── playground-series-s6e11/      # giữ CSV tại chỗ, bỏ qua trong Git
└── outputs/{quick,full}/<run_id>/  # kết quả riêng mỗi lần chạy, bỏ qua trong Git
```

### Chạy cùng một notebook ở hai môi trường

- **Local** — Cài package từ repo vào môi trường ảo, mặc định đọc CSV ở thư mục hiện tại của bộ dữ liệu và ghi vào `outputs/quick/` hoặc `outputs/full/`.
- **Kaggle** — Đóng gói mã, cấu hình và báo cáo bằng `scripts/package_kaggle.py`. Gắn gói đã giải nén vào Kaggle Input cùng dữ liệu cuộc thi. Cell đầu thiết lập đường dẫn import và chọn cấu hình. Ghi vào `/kaggle/working/outputs/`. Cần kiểm tra thêm trên môi trường Kaggle thực tế.
- **Cả hai** — Mỗi notebook mô hình chạy độc lập từ kernel sạch. Notebook ensemble và báo cáo đọc file từ các lần chạy đã chọn, không yêu cầu huấn luyện lại trong cùng phiên. Ghi rõ các đầu vào còn thiếu nếu chưa đủ file.

## Thứ tự triển khai và tiêu chí kiểm tra

1. **Lập danh mục phiên bản.** Gắn mỗi thử nghiệm với file gốc, nhóm đặc trưng, cách chia, seed, tham số, thiết bị, điểm và tên submission. Phân biệt số nhập sẵn, output cũ và kết quả đã chạy lại. Lưu dấu kiểm tra SHA-256 của 14 bản gốc trước khi chuyển vào archive. Đối chiếu lại sau khi chuyển.
2. **Chuẩn hóa môi trường và dữ liệu.** Thiết lập Git, cấu hình thư viện và đường dẫn local/Kaggle. Cho phép chỉ định thư mục dữ liệu. Kiểm tra đủ file, schema, nhãn và ID. Đọc được cả dạng số và dạng chuỗi để giữ các chữ số thập phân. Chạy thử baseline XGBoost với mẫu nhỏ từ đầu đến file submission trước khi chuyển các nhánh còn lại.
3. **Gom EDA và chuẩn hóa đánh giá.** Năm notebook LightGBM trùng 36 cell đầu. Giữ phân tích phân bố, tỷ lệ gian lận, tương tác, tương quan và chênh lệch train/test. Bổ sung kiểm tra trùng theo đặc trưng từ XGBoost. Giữ holdout để tái lập bản cũ và dùng chung StratifiedKFold 5 fold, shuffle, seed 42 cho bảng so sánh OOF. Lưu fold theo ID.
4. **Chuyển từng nhánh mô hình.** Tách phần tạo đặc trưng và huấn luyện. Lưu tham số đã tìm được để có thể chạy thẳng, cho phép chạy lại Optuna riêng. Kiểm tra lần lượt baseline, đặc trưng thủ công, tần suất và TE. Giữ cách tính gốc của mỗi biến thể theo bảng bên dưới.
5. **Chuẩn hóa đầu ra và tích hợp ensemble.** Mỗi lần chạy ghi cấu hình thực tế, phiên bản thư viện, điểm, dự đoán và submission vào thư mục riêng. Với CV, xuất `oof.csv` gồm `id,fold,is_fraud,pred` và `test.csv` gồm `id,pred`. Ghi thang dự đoán trong cấu hình. Tái lập blend LightGBM 20/80 rồi đối chiếu tám phương án kết hợp ba họ theo mục ensemble. Bản chỉ có dự đoán test được ghi riêng vì không thể tính điểm OOF từ file đó.
6. **Kiểm thử và viết README.** Chạy notebook từ kernel sạch, thử nhanh cả ba mô hình trên mẫu nhỏ, sau đó đối chiếu các cấu hình chính trên dữ liệu đầy đủ. Ghi chênh lệch và môi trường chạy. Kiểm tra submission đủ 299.984 dòng, đúng thứ tự ID, hai cột `id,is_fraud`, xác suất hữu hạn trong [0, 1]. README hướng dẫn tải dữ liệu, cài đặt, chạy nhanh, tái lập kết quả và dẫn nguồn.

### Những khác biệt cần bảo toàn

| Thành phần | Cách xử lý |
|---|---|
| TE | XGBoost và CatBoost tách chuỗi thập phân, dùng log-odds và có cách chia fold bên trong khác nhau. LightGBM tạo thêm khóa số và dùng tỷ lệ đã làm mượt. Kiểm thử khóa `08` và `8`, giá trị chưa gặp và việc thay nhãn validation không làm đổi TE khi cố định fold. |
| Tần suất | Ghi rõ CatBoost đếm trên train + test. Nếu thử đếm riêng trên tập huấn luyện của từng fold, đặt tên phiên bản mới. |
| Dự đoán | XGBoost TE lấy trung bình margin rồi đổi sang xác suất. CatBoost lấy trung bình xác suất, có thêm file NPY dạng log-odds. LightGBM có cả xác suất và rank. Giữ riêng các thang đo khi xuất và khi blend. |
| Tái lập | CatBoost TE đang chỉ định GPU. Cấu hình khi tắt tuning trong notebook này dùng tham số cũ. Cần lấy tham số thực tế từ output. Ghi riêng kết quả chạy CPU nếu dùng. |

## Thông tin còn thiếu để đối chiếu kết quả

- Tên file hoặc cấu hình đã chọn cho lần nộp cuối, điểm public/private và thứ hạng nếu muốn ghi vào README. Ghi chú trong CatBoost có nhắc LB 0.94707 cho bản Optuna CPU, chưa đủ để xác nhận kết quả cuối.
- Ưu tiên bốn file từ Kaggle Input `ate111/result` nếu còn lưu. Hai file XGBoost nằm ở thư mục gốc, hai file CatBoost nằm trong `out catboost te/`. Có thể cung cấp cả thư mục để giữ nguyên các cặp file. LightGBM tự sinh hai file còn lại. Nếu thiếu file gốc, chạy lại và ghi nhận đây là lần chạy mới.
- Nếu còn lưu, bổ sung notebook LightGBM baseline có điểm 0.945060. Có thể dựng lại baseline và sinh lại dự đoán nếu thiếu, đồng thời ghi rõ nguồn kết quả.
- Giữ phần ghi nguồn [notebook TE của Masaya Kawamata](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504/notebook) đã có trong XGBoost. Bổ sung nguồn khác và tên thành viên nếu nhóm muốn ghi công.
