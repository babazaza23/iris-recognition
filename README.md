# Iris Recognition Demo

Demo nhận dạng mống mắt bằng Python và OpenCV.

Chương trình nhận một ảnh mắt đầu vào, phát hiện đồng tử và vùng mống mắt, chuẩn hóa iris, trích xuất Iris Code bằng Gabor filters, sau đó so khớp với database người dùng được cấp quyền.

## 1. Cách chạy

Chạy lệnh:

```bash
python iris_recognition_demo.py data/004/L/S5004L03.jpg
```

## 2. Chương trình sẽ thực hiện

1. Đọc ảnh mắt đầu vào.
2. Phát hiện đồng tử và biên ngoài mống mắt.
3. Chuẩn hóa vùng iris bằng rubber-sheet model.
4. Trích xuất Iris Code bằng Gabor filter bank.
5. So khớp Iris Code với database user được phép bằng Hamming distance.
6. In kết quả trên terminal.
7. Tự động lưu ảnh chứng minh vào thư mục `output/`.

## 3. Cấu trúc dữ liệu

Dataset được đặt trong thư mục `data/`.

Ví dụ:

```text
data/
└── 004/
    ├── L/
    │   ├── S5004L01.jpg
    │   ├── S5004L02.jpg
    │   └── S5004L03.jpg
    └── R/
        ├── S5004R01.jpg
        ├── S5004R02.jpg
        └── S5004R03.jpg
```

Trong đó:

```text
004 = mã người dùng
L   = mắt trái
R   = mắt phải
```

## 4. File output

Sau khi chạy, chương trình tạo thư mục `output/` và lưu các ảnh sau:

```text
output/
├── 01_segmentation_overlay.jpg
├── 02_normalized_iris.jpg
└── 03_iris_code.png
```

Ý nghĩa:

```text
01_segmentation_overlay.jpg = ảnh gốc có vẽ vòng đồng tử và biên iris
02_normalized_iris.jpg      = vùng iris sau khi chuẩn hóa
03_iris_code.png            = ảnh biểu diễn Iris Code nhị phân
```

Nếu chương trình có lưu thêm mask thì file này dùng để xem vùng iris hợp lệ:

```text
04_valid_mask.png           = mask vùng iris hợp lệ, loại mí mắt/chói sáng
```

## 5. Tham số chính

```python
NORM_ROWS = 20
NORM_COLS = 240
MAX_SHIFT = 8
OUTER_RATIO_MIN = 1.60
OUTER_RATIO_MAX = 2.90
```

Gabor Bank gồm:

```text
2 tần số × 4 hướng × 2 pha = 16 filters
```

Trong đó:

```text
frequency = 0.08, 0.12
theta     = 0°, 45°, 90°, 135°
phase     = cosine và sine
```

## 6. Ghi chú về ảnh khó

Một số ảnh có thể bị mí mắt che, lông mi, kính hoặc phản xạ sáng. Chương trình có xử lý ROI, reflection mask, eyelid mask và quality gate. Nếu ảnh quá ít vùng iris hợp lệ, chương trình có thể reject ảnh để tránh tạo Iris Code sai.

Demo chạy bằng terminal, không yêu cầu GUI.

## 7. Requirements

Cài các thư viện cần thiết:

```bash
pip install opencv-python numpy
```

## 8. References

- John Daugman, *How Iris Recognition Works*  
  https://www.cl.cam.ac.uk/~jgd1000/irisrecog.pdf

- Libor Masek, *Recognition of Human Iris Patterns for Biometric Identification*  
  https://www.peterkovesi.com/studentprojects/libor/LiborMasekThesis.pdf

- OpenCV Documentation  
  https://docs.opencv.org/

- CASIA Iris Image Database  
  https://hycasia.github.io/dataset/casia-irisv4/
