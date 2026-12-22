# Dự đoán góc lái từ ảnh Udacity

Một ảnh RGB vào mạng, một góc lái chuẩn hóa trong đoạn `[-1, 1]` đi ra. Đây là bài toán hồi quy trên ảnh của trình mô phỏng. Cả ba CNN đều khởi tạo ngẫu nhiên. Mỗi lệnh chạy huấn luyện lại từ đầu, chỉ nạp lại checkpoint tốt nhất của chính lần chạy đó để đánh giá.

## 1. Chạy trên Windows

Giải nén project, đặt `dt.zip` cạnh `main.py` rồi mở **Command Prompt** trong thư mục đó. Khuyến nghị Python 3.11 hoặc 3.12 bản 64 bit. Các lệnh dưới đây dành cho máy dùng CPU.

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m zipfile -e dt.zip data/raw
python main.py --help
```

Chỉ giải nén dữ liệu một lần. Khi mở lại Command Prompt, chạy lại dòng kích hoạt môi trường. Trong PowerShell dùng `.\.venv\Scripts\Activate.ps1`. Thư viện pytorch-grad-cam được cài bằng tên [grad-cam](https://pypi.org/project/grad-cam/) và import bằng `pytorch_grad_cam`.

Muốn thử nhanh trước khi chạy đủ 30 epoch, dùng lệnh dưới đây. Đây là lần kiểm tra kỹ thuật. Khi lập bảng báo cáo, lọc theo cột `epochs = 30` để loại lần này.

```bash
python main.py --model pilotnet_bn --epochs 1 --num_workers 0
```

## 2. Chạy trên Google Colab

Chọn GPU T4 nếu có. Đưa hai tệp ZIP vào `/content` rồi chạy ô sau. Giữ bản PyTorch hỗ trợ CUDA có sẵn trong Colab.

```python
!unzip -qo /content/behavioral_cloning.zip -d /content
%cd /content/behavioral_cloning
%pip install -q -r requirements.txt
!unzip -qo /content/dt.zip -d data/raw
!python -c "import torch; print(torch.cuda.is_available())"
```

Thêm `!` trước mỗi lệnh `python main.py` ở mục 5. Có thể thêm `--amp` vào cuối **tất cả** các lệnh trên T4. Mạng chạy forward bằng autocast khi train, sau đó chuyển dự đoán về float32 để tính MSE. Nếu không có CUDA, chương trình dùng CPU float32. Sao lưu `outputs/` và `checkpoints/` trước khi kết thúc phiên Colab.

## 3. Dữ liệu và cách chia

Thư mục chứa hai cung đường mặc định là `data/raw/`. Nếu đã giải nén ở chỗ khác, truyền `--data_dir "D:\Udacity\data"` trỏ đến thư mục cha chung.

```text
data/raw/
    self_driving_car_dataset_make/
        driving_log.csv
        IMG/
    self_driving_car_dataset_jungle/
        driving_log.csv
        IMG/
```

Bốn cột đầu của log lần lượt là center, left, right, steering. Chương trình giữ dòng dữ liệu đầu tiên của log không tiêu đề, bỏ đường dẫn cũ, kiểm tra ba ảnh mỗi dòng và bỏ dòng lỗi. Việc kiểm tra ảnh đầu lần chạy có thể mất một lúc. Chỉ đường dẫn và nhãn được lưu lâu trong RAM.

Mỗi đường được chia riêng theo thứ tự dòng hợp lệ. Mỗi khối có 150 frame, giữ cả khối cuối ngắn hơn. Seed 42 xáo trộn **mã khối**. Số khối Train được làm tròn từ 70%, phần còn lại chia gần đều cho Val và Test. Sau khi gán tập, xét các ranh giới theo thời gian gốc. Nếu hai bên khác tập, bỏ 15 frame cuối bên trái và 15 frame đầu bên phải. Vì vậy tỷ lệ theo frame sau cắt chỉ xấp xỉ 70/15/15. Chỉ xáo thứ tự mẫu Train trong DataLoader sau khi đã chia xong.

Với `dt.zip` đã cung cấp và seed 42, kịch bản `main` cho các số lượng sau, trước khi mở rộng camera.

| Đường | Frame hợp lệ | Khối Train / Val / Test | Train | Val | Test | Bỏ do GAP |
|---|---:|---:|---:|---:|---:|---:|
| lake | 3.930 | 19 / 4 / 4 | 2.580 | 480 | 480 | 390 |
| jungle | 3.404 | 16 / 3 / 4 | 2.204 | 360 | 480 | 360 |

- **main** gộp Train và Val tương ứng của hai đường, đánh giá từng đường riêng. Các khối và vùng đệm giảm rò rỉ giữa frame gần nhau. Cảnh tương tự vẫn có thể xuất hiện khi xe chạy nhiều vòng.
- **zeroshot** chỉ dùng Train và Val của lake. Bỏ riêng phần Test của lake, đánh giá toàn bộ 3.404 frame jungle hợp lệ. Không dùng jungle để chọn epoch hay tính trung bình Train.
- **Chỉ Train** dùng ba camera với bù góc 0, +0,2 và −0,2, rồi giới hạn về [-1, 1]. Chia 25 bin và lấy không hoàn lại tối đa `ceil(k * N / 25)` mẫu mỗi bin. N là số mẫu sau mở rộng, k bằng 3,0 với `mild` và 1,4 với `strong`. Chọn `none` để giữ toàn bộ.
- **Mọi tập** đều cắt 60 dòng trên và 25 dòng dưới, resize về rộng 200, cao 66. Train có thể lật ngang kèm đảo dấu, đổi sáng HSV và dịch ngang kèm bù góc. Cuối cùng chuyển BGR sang RGB, đưa kênh lên trước và chuẩn hóa từng kênh theo `(pixel / 255 - 0.5) / 0.5`. Val và Test luôn dùng ảnh giữa, không tăng cường hay cân bằng.

## 4. Đọc mã theo thứ tự nào?

| Tệp | Nên theo dõi |
|---|---|
| `main.py` | Đọc tham số, chọn thiết bị và mô hình, điều phối một lần chạy, nối kết quả vào CSV. |
| `src/dataset.py` | Từ một dòng CSV đến một cặp ảnh và nhãn. Tách khối trước khi tạo mẫu camera. |
| `src/models.py` | Ba CNN và kích thước qua từng lớp. Hai bản PilotNet dùng cùng công thức tạo phần FC, mỗi mạng có trọng số riêng. |
| `src/train.py` | Đặt seed, tạo DataLoader, tính loss, lan truyền ngược, giảm LR, dừng sớm và khôi phục checkpoint. |
| `src/evaluate.py` | Tính chỉ số hồi quy, vẽ biểu đồ, xem ảnh sai nhiều nhất và Grad-CAM. |
| `requirements.txt` | Các thư viện cần cài. |

Với kernel K, bước S, padding P và dilation 1, mỗi chiều đầu ra bằng `(D + 2*P - K) // S + 1`. B là số ảnh trong batch.

| Mạng | Kích thước C × H × W sau từng Pool hoặc Conv | Đầu vào FC | Số tham số học |
|---|---|---:|---:|
| baseline | 16×33×100 → 32×16×50 → 64×8×25 | 12.800 | 36.385 |
| pilotnet | 24×31×98 → 36×14×47 → 48×5×22 → 64×3×20 → 64×1×18 | 1.152 | 252.219 |
| pilotnet_bn | Như PilotNet, có BatchNorm sau từng Conv | 1.152 | 252.691 |

Nhãn và dự đoán cùng shape `(B, 1)`. Điều này tránh lỗi broadcasting khiến MSE so sánh mỗi dự đoán với nhiều nhãn. Tanh giới hạn đầu ra. Với PilotNet, sau Flatten là Dropout rồi FC 1152 → 100 → 50 → 10 → 1.

## 5. Bộ lệnh thí nghiệm

Chạy từng dòng từ thư mục có `main.py`. Dùng `pilotnet_bn` làm mô hình chính để khảo sát, chưa giả định đây là mô hình tốt nhất. **Nếu có ít thời gian, chạy 7 lệnh** gồm 1–6 và 10. **Muốn đủ cả ba mức cho mỗi tham số, chạy 10 lệnh** gồm 3 mô hình gốc, 6 thay đổi đơn lẻ và 1 zero-shot. Lệnh 3 đồng thời là mốc ELU, LR 0.001 và Dropout 0.3 cho cả ba nhóm so sánh.

| Lệnh | Mục đích | Đối chiếu |
|---|---|---|
| 1–3 | So sánh ba cấu hình mặc định | 1, 2, 3 |
| 4 và 7 | Thay activation | 3, 4, 7 |
| 5 và 8 | Thay learning rate | 3, 5, 8 |
| 6 và 9 | Thay Dropout | 3, 6, 9 |
| 10 | Kiểm tra chuyển từ lake sang jungle | Báo cáo riêng |

```bash
python main.py --model baseline
python main.py --model pilotnet
python main.py --model pilotnet_bn --activation elu --lr 1e-3 --dropout 0.3
python main.py --model pilotnet_bn --activation relu
python main.py --model pilotnet_bn --lr 5e-4
python main.py --model pilotnet_bn --dropout 0.0
python main.py --model pilotnet_bn --activation leaky_relu
python main.py --model pilotnet_bn --lr 1e-4
python main.py --model pilotnet_bn --dropout 0.5
python main.py --model pilotnet_bn --scenario zeroshot
```

Mặc định dùng `--data_dir data/raw --scenario main --balance mild --epochs 30 --batch_size 32 --num_workers 2 --seed 42`. Với dữ liệu đã kiểm tra, `main` có 14.352 mẫu từ ba camera trước cân bằng, còn **9.872 mẫu Train** sau `mild`, cùng 840 mẫu Val và 480 mẫu Test mỗi đường.

- `--use_aug` và `--no_aug` bật hoặc tắt biến đổi ngẫu nhiên. Mặc định baseline tắt, hai PilotNet bật. Cả ba đều dùng mở rộng camera và cân bằng Train. Nếu DataLoader báo lỗi tiến trình hoặc máy thiếu RAM, thêm `--num_workers 0` vào mọi lệnh. Có thể giảm `--batch_size 16` đồng nhất cho cả đợt.
- Adam dùng weight decay 0 với baseline và 0,00001 với hai PilotNet. Baseline không có Dropout. Vì vậy lệnh 1–3 so sánh ba cấu hình tổng thể. Riêng lệnh 2 và 3 cô lập tác động của BatchNorm.
- Mỗi lần chạy cố định seed cho Python, NumPy, PyTorch, CUDA và các worker. Giữ nguyên phần cứng, phiên bản thư viện, số worker và AMP để so sánh. Khác môi trường có thể cho sai khác số học.
- Scheduler theo dõi Val MSE, nhân LR với 0,5 khi vượt quá patience 3. Dừng sớm sau 6 epoch liên tiếp không giảm Val MSE. Mỗi lần có mức thấp mới, lưu lại checkpoint. Sau vòng lặp, nạp lại mức tốt nhất để chạy Test.

## 6. Đọc kết quả

Mỗi lần chạy có một `run_id` riêng. Thư mục kết quả được tạo tự động.

| Đường dẫn | Cách dùng |
|---|---|
| `checkpoints/<run_id>.pt` | Trọng số tại Val MSE nhỏ nhất, epoch, Val MSE và cấu hình. |
| `outputs/summary.csv` | Nối thêm 2 dòng cho main hoặc 1 dòng cho zeroshot. Cả 10 lệnh tạo 19 dòng dữ liệu. |
| `outputs/<run_id>/history.csv` | Train/Val MSE, Train/Val MAE và LR thực dùng mỗi epoch. |
| `outputs/<run_id>/learning_curves.png` | So sánh hai đường học. Train giảm trong khi Val tăng kéo dài là dấu hiệu quá khớp. |
| `outputs/<run_id>/test_lake/` hoặc `test_jungle/` | Dự đoán từng frame và các hình phân tích bên dưới. |

Trong thư mục Test, `predictions.csv` lưu số frame, đường dẫn, nhãn, dự đoán và sai số. Trên `scatter.png`, điểm càng gần đường chéo càng tốt. `time_series.png` lấy tối đa 300 frame từ một đoạn liên tục, giúp phát hiện độ trễ hoặc dự đoán quá phẳng. `error_histogram.png` cho biết xu hướng lệch dấu. `worst_errors.png` hiển thị 9 ảnh có sai số tuyệt đối lớn nhất.

Hai bản PilotNet có thêm `gradcam.png`. Mỗi hàng có ảnh gốc sau cắt, vùng góp phần tăng góc và vùng góp phần giảm góc. Hai target là `ŷ` và `-ŷ`, mỗi target là một tensor vô hướng còn gradient. Conv thứ ba có lưới 5×22 nên giữ được thông tin theo chiều dọc tốt hơn lớp cuối 1×18. Đây là gợi ý để phân tích vùng ảnh, chưa đủ để kết luận quan hệ nhân quả.

| Chỉ số | Cách giải thích khi vấn đáp |
|---|---|
| MSE, RMSE, MAE | MSE phạt mạnh lỗi lớn. RMSE là căn MSE. MAE là sai số tuyệt đối trung bình. RMSE và MAE cùng thang với nhãn chuẩn hóa. Càng nhỏ càng tốt. |
| Skill score | `1 - MSE / min(MSE_zero, MSE_mean)`. Mốc thứ nhất đoán 0, mốc thứ hai đoán trung bình nhãn Train sau cân bằng, trước augmentation. Dương nghĩa là tốt hơn cả hai mốc. |
| mae_straight, mae_turn | MAE khi độ lớn góc thật ≤ 0,05 và > 0,15. Hai nhóm này không bao phủ các góc trung gian. |
| sign_acc | Tỷ lệ cùng dấu trên các mẫu có độ lớn góc thật > 0,05. Giá trị 0,8 tương đương 80%. |
| corr | Pearson gần 1 thể hiện đồng biến tuyến tính mạnh. Dự đoán vẫn có thể lệch biên độ, nên xem cùng MAE. |

`NaN` chỉ một phép đo không xác định, chẳng hạn nhóm rỗng, mẫu số bằng 0 hoặc chuỗi hằng khi tính tương quan.

## 7. Ba câu vấn đáp

- **Chứng minh kết quả tốt nhất thế nào?** Chốt trước cách chia và tiêu chí Val MSE. Trong bảng `main`, chọn cấu hình có `best_val_loss` nhỏ nhất theo từng `run_id`. Chỉ sau đó đọc Test riêng hai đường, đối chiếu RMSE, MAE khi rẽ, skill score, đường học và ảnh lỗi. Dù chương trình lưu Test mỗi lần, không dùng Test để chỉnh tham số. Chỉ kết luận trong phạm vi cấu hình đã thử ở seed 42. Zero-shot dùng tập Test khác nên báo cáo riêng.
- **Thiếu một lớp thì sao?** Bỏ Conv cuối của PilotNet sẽ để lại 64×3×20 = 3.840 đặc trưng. FC đầu đòi 1.152 nên phép nhân ma trận lỗi. Bỏ một activation có thể vẫn chạy vì kích thước giữ nguyên, nhưng làm giảm số phép biến đổi phi tuyến. Bỏ BatchNorm có thể thay đổi độ ổn định khi học.
- **Ba cách ngắt kết nối lớp trong PyTorch là gì?** (1) Bỏ qua lời gọi lớp trong `forward`. (2) Thay lớp bằng `nn.Identity()`. Cả hai cần bảo đảm kích thước phù hợp với lớp kế tiếp. (3) Dùng `x = x.detach()` tại ranh giới để giữ giá trị truyền xuôi và chặn gradient về phần trước trên nhánh đó. Đặt `requires_grad_(False)` cho tham số chỉ đóng băng trọng số, gradient với đầu vào vẫn có thể đi qua.
