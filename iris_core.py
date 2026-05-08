

from pathlib import Path

import cv2
import numpy as np


NORM_ROWS = 32
NORM_COLS = 360
MAX_SHIFT = 15

OUTER_RATIO_MIN = 1.60
OUTER_RATIO_MAX = 2.90

GABOR_BANK = [
    (0.08, 0.00),
    (0.08, 0.78),
    (0.08, 1.57),
    (0.08, 2.35),
    (0.12, 0.00),
    (0.12, 0.78),
    (0.12, 1.57),
    (0.12, 2.35),
]



# Hàm đọc ảnh dưới dạng grayscale
def read_gray_image(image_path):
    image_path_str = str(image_path)
    
    image = cv2.imread(image_path_str, cv2.IMREAD_GRAYSCALE)
    
    return image


# Hàm tính độ mạnh biên bằng Sobel gradient
def gradient_magnitude(gray_image):

    # Làm mờ ảnh để giảm nhiễu
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 1.2)

    # Tính đạo hàm riêng theo trục X và Y
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

    # Tính độ lớn gradient từ các thành phần X và Y
    magnitude = cv2.magnitude(grad_x, grad_y)
    
    return magnitude

def find_pupil_by_threshold(gray_image: np.ndarray) -> tuple[float, float, float] | None:

    height, width = gray_image.shape
    blurred = cv2.GaussianBlur(gray_image, (7, 7), 1.5)

    # Lấy ngưỡng dựa trên phần tối của ảnh.
    threshold_value = np.percentile(blurred, 5) + 8
    dark_region = (blurred < threshold_value).astype(np.uint8) * 255

    # Chỉ xét vùng trung tâm để tránh bắt nhầm lông mày/mép ảnh.
    roi = np.zeros_like(dark_region)
    roi[int(0.12 * height): int(0.75 * height), int(0.12 * width): int(0.90 * width)] = 255
    dark_region = cv2.bitwise_and(dark_region, roi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_region = cv2.morphologyEx(dark_region, cv2.MORPH_CLOSE, kernel, iterations=2)
    dark_region = cv2.morphologyEx(dark_region, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dark_region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    min_radius = max(10, int(min(height, width) * 0.035))
    max_radius = max(25, int(min(height, width) * 0.17))

    best_circle = None
    best_score = -1.0

    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)

        if radius < min_radius or radius > max_radius:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)
        center_score = 1.0 - min(abs(x - width * 0.5) / (width * 0.5), 1.0)

        # Đồng tử tốt là vùng khá tròn và gần vùng giữa mắt.
        score = circularity + 0.5 * center_score

        if score > best_score:
            best_score = score
            best_circle = (float(x), float(y), float(radius))

    return best_circle


def find_pupil_by_hough(gray_image: np.ndarray) -> tuple[float, float, float] | None:

    height, width = gray_image.shape

    enhanced = cv2.equalizeHist(gray_image)
    blurred = cv2.medianBlur(enhanced, 5)

    min_radius = max(10, int(min(height, width) * 0.035))
    max_radius = max(25, int(min(height, width) * 0.17))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=80,
        param2=18,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    best_circle = None
    best_distance = 1e9

    for x, y, radius in circles[0]:
        if x < width * 0.10 or x > width * 0.92:
            continue

        if y < height * 0.10 or y > height * 0.78:
            continue

        distance = abs(x - width * 0.5) + abs(y - height * 0.45)

        if distance < best_distance:
            best_distance = distance
            best_circle = (float(x), float(y), float(radius))

    return best_circle


def detect_pupil(gray_image: np.ndarray) -> tuple[float, float, float] | None:
    pupil = find_pupil_by_threshold(gray_image)

    if pupil is not None:
        return pupil

    return find_pupil_by_hough(gray_image)

def sample_circle(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    angles: np.ndarray,
) -> np.ndarray:
    """Lấy pixel trên một cung tròn."""

    height, width = image.shape

    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)

    x = np.clip(np.round(x).astype(int), 0, width - 1)
    y = np.clip(np.round(y).astype(int), 0, height - 1)

    return image[y, x]


def estimate_outer_iris_radius(
    gray_image: np.ndarray,
    pupil_x: float,
    pupil_y: float,
    pupil_radius: float,
) -> float:


    height, width = gray_image.shape
    grad = gradient_magnitude(gray_image)

    min_radius = int(max(pupil_radius * OUTER_RATIO_MIN, pupil_radius + 18))
    max_radius = int(
        min(
            pupil_radius * OUTER_RATIO_MAX,
            min(pupil_x, width - pupil_x, pupil_y, height - pupil_y) * 0.98,
            min(height, width) * 0.43,
        )
    )

    if max_radius <= min_radius:
        return float(pupil_radius * 2.3)

    # Chỉ lấy các cung nhìn thấy rõ: trái, phải và một phần dưới.
    angle_degrees = np.concatenate([
        np.linspace(-30, 30, 31),
        np.linspace(150, 210, 31),
        np.linspace(65, 115, 21),
    ])

    angles = np.deg2rad(angle_degrees)

    best_radius = float(min_radius)
    best_score = -1.0

    for radius in range(min_radius, max_radius + 1):
        edge_values = sample_circle(grad, pupil_x, pupil_y, radius, angles)
        edge_score = float(np.mean(edge_values))

        inner_values = sample_circle(gray_image, pupil_x, pupil_y, radius - 5, angles)
        outer_values = sample_circle(gray_image, pupil_x, pupil_y, radius + 5, angles)

        # Iris -> sclera thường sáng lên, nên outer_mean - inner_mean càng lớn càng tốt.
        contrast_score = max(0.0, float(np.mean(outer_values)) - float(np.mean(inner_values)))

        total_score = edge_score + 1.8 * contrast_score

        if total_score > best_score:
            best_score = total_score
            best_radius = float(radius)

    best_radius = float(
        np.clip(
            best_radius,
            pupil_radius * OUTER_RATIO_MIN,
            pupil_radius * OUTER_RATIO_MAX,
        )
    )

    return best_radius


# ==========================================================
# 5. Chuẩn hóa iris
# ==========================================================

def normalize_iris(
    gray_image: np.ndarray,
    pupil_x: float,
    pupil_y: float,
    pupil_radius: float,
    iris_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa vùng iris từ vành khăn sang ảnh chữ nhật.

    Đây là ý tưởng Daugman Rubber Sheet Model:
    - chiều ngang là góc theta;
    - chiều dọc là bán kính từ pupil ra outer iris.
    """

    height, width = gray_image.shape

    theta = np.linspace(0, 2 * np.pi, NORM_COLS, endpoint=False)
    radius_ratio = np.linspace(0.12, 0.92, NORM_ROWS)

    theta_grid, ratio_grid = np.meshgrid(theta, radius_ratio)

    sample_radius = pupil_radius + ratio_grid * (iris_radius - pupil_radius)

    x_map = (pupil_x + sample_radius * np.cos(theta_grid)).astype(np.float32)
    y_map = (pupil_y + sample_radius * np.sin(theta_grid)).astype(np.float32)

    normalized = cv2.remap(
        gray_image,
        x_map,
        y_map,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    in_image = (x_map >= 0) & (x_map < width) & (y_map >= 0) & (y_map < height)

    # Bỏ vùng quá tối/quá sáng vì thường là pupil sót, phản xạ hoặc lòng trắng.
    valid_pixel = (normalized > 15) & (normalized < 240)

    mask = in_image & valid_pixel

    return normalized, mask


# ==========================================================
# 6. Trích xuất Iris Code bằng Gabor
# ==========================================================

def build_gabor_kernel(frequency: float, theta: float) -> np.ndarray:
    """Tạo kernel Gabor đơn giản."""

    kernel_size = 21
    sigma = 4.0
    half = kernel_size // 2

    y, x = np.mgrid[-half:half + 1, -half:half + 1]

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    gaussian = np.exp(-(x_theta ** 2 + y_theta ** 2) / (2 * sigma ** 2))
    wave = np.cos(2 * np.pi * frequency * x_theta)

    return (gaussian * wave).astype(np.float32)


def extract_code(normalized_iris: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trích xuất Iris Code nhị phân từ ảnh iris đã chuẩn hóa."""

    normalized_float = normalized_iris.astype(np.float32)

    all_bits = []

    for frequency, theta in GABOR_BANK:
        kernel = build_gabor_kernel(frequency, theta)
        response = cv2.filter2D(normalized_float, cv2.CV_32F, kernel)

        bits = (response > 0).astype(np.uint8)

        # Vùng mask không hợp lệ thì đưa về 0.
        bits = np.where(mask, bits, 0)
        all_bits.append(bits)

    iris_code = np.stack(all_bits, axis=0).reshape(-1)

    return iris_code


# ==========================================================
# 7. So khớp bằng Hamming distance
# ==========================================================

def hamming(code_a: np.ndarray, code_b: np.ndarray) -> float:
    """Tính khoảng cách Hamming có bù xoay ngang.

    Việc bù xoay giúp giảm lỗi khi mắt hơi xoay hoặc ảnh bị lệch góc nhỏ.
    """

    if len(code_a) != len(code_b):
        raise ValueError("Hai Iris Code phai co cung do dai")

    code_a = code_a.reshape(len(GABOR_BANK), NORM_ROWS, NORM_COLS)
    code_b = code_b.reshape(len(GABOR_BANK), NORM_ROWS, NORM_COLS)

    best_distance = 1.0

    for shift in range(-MAX_SHIFT, MAX_SHIFT + 1):
        shifted_b = np.roll(code_b, shift=shift, axis=2)
        difference = code_a != shifted_b
        distance = float(np.mean(difference))

        if distance < best_distance:
            best_distance = distance

    return best_distance


# ==========================================================
# 8. Hàm chính cho một ảnh
# ==========================================================

def process(image_path: str | Path):
    """Xử lý một ảnh mắt và trả về Iris Code cùng thông tin trung gian.

    Returns:
        None nếu xử lý thất bại.

        Hoặc tuple:
        (
            iris_code,
            original_gray_image,
            normalized_iris,
            pupil_info,
            iris_info,
        )
    """

    gray_image = read_gray_image(image_path)

    if gray_image is None:
        return None

    pupil = detect_pupil(gray_image)

    if pupil is None:
        return None

    pupil_x, pupil_y, pupil_radius = pupil

    iris_radius = estimate_outer_iris_radius(
        gray_image=gray_image,
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        pupil_radius=pupil_radius,
    )

    normalized_iris, mask = normalize_iris(
        gray_image=gray_image,
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        pupil_radius=pupil_radius,
        iris_radius=iris_radius,
    )

    iris_code = extract_code(normalized_iris, mask)

    pupil_info = (
        int(round(pupil_x)),
        int(round(pupil_y)),
        int(round(pupil_radius)),
    )

    iris_info = (
        int(round(pupil_x)),
        int(round(pupil_y)),
        int(round(iris_radius)),
    )

    return iris_code, gray_image, normalized_iris, pupil_info, iris_info
