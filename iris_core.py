from pathlib import Path

import cv2
import numpy as np


# Tham số chuẩn hóa iris theo hướng Masek & Kovesi:
NORM_ROWS = 20
NORM_COLS = 240

# Dịch Iris Code trái/phải khi so khớp để bù xoay mắt nhẹ.
MAX_SHIFT = 8

# Heuristic giới hạn bán kính iris ngoài so với bán kính đồng tử.
OUTER_RATIO_MIN = 1.60
OUTER_RATIO_MAX = 2.90

# Daugman dùng cặp quadrature Gabor/wavelet: cosine + sine.
# Mỗi tuple có dạng: (frequency, theta, use_sin) 
GABOR_BANK = [
    (0.08, 0.000, False),
    (0.08, 0.000, True),
    (0.08, 0.785, False),
    (0.08, 0.785, True),
    (0.08, 1.571, False),
    (0.08, 1.571, True),
    (0.08, 2.356, False),
    (0.08, 2.356, True),

    (0.12, 0.000, False),
    (0.12, 0.000, True),
    (0.12, 0.785, False),
    (0.12, 0.785, True),
    (0.12, 1.571, False),
    (0.12, 1.571, True),
    (0.12, 2.356, False),
    (0.12, 2.356, True),
]

# Ngưỡng chất lượng tối thiểu.
MIN_VALID_MASK_RATIO = 0.28


def read_gray_image(image_path):
    image_path_str = str(image_path)
    image = cv2.imread(image_path_str, cv2.IMREAD_GRAYSCALE)
    return image


def gradient_magnitude(gray_image):
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 1.2)

    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(grad_x, grad_y)

    return magnitude


def ROI(gray_image):
    # dùng để tạo ROI cho xác dimh pupil, tránh bắt nhầm vùng ngoài quá nhiều
    height, width = gray_image.shape

    roi = np.zeros_like(gray_image, dtype=np.uint8)
    top = int(0.10 * height)
    bottom = int(0.86 * height)
    left = int(0.06 * width)
    right = int(0.94 * width)

    # Các pixel trong vùng mắt được đặt là 255, ngoài vùng này giữ là 0.
    roi[top:bottom, left:right] = 255

    return roi


def inpaint_reflections(gray_image):
    roi = ROI(gray_image)

    mask = np.zeros_like(gray_image, dtype=np.uint8)

    height, width = gray_image.shape

    for y in range(height):
        for x in range(width):
            pixel = gray_image[y, x]
            pixel_eyes = roi[y, x] > 0

            if pixel > 190 and pixel_eyes:
                mask[y, x] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.dilate(mask, kernel, iterations=1)

    inpainted = cv2.inpaint(gray_image, mask, 5, cv2.INPAINT_TELEA) # lấp vùng phản xạ bằng pixel xung quanh

    return inpainted, mask

def score_pupil_candidate(gray_image, circle):
    invalid = -1000.0
    if circle is None:
        return invalid
    
    height, width = gray_image.shape
    min_size = min(height, width)
    x, y, r = circle
    min_r = max(8, int(min_size * 0.030))
    max_r = min_size * 0.230

    if r < min_r or r > max_r:
        return invalid
    
    # giới hạn vị trí tâm đồng tử( với ảnh 640 *480) x từ 51 -> 589. y từ 48 -> 394
    left_limit = int(0.08 * width)
    right_limit = int(0.92 * width)
    top_limit = int(0.10 * height)
    bottom_limit = int(0.82 * height)

    if x < left_limit or x > right_limit or y < top_limit or y > bottom_limit:
        return invalid
    
    mask = np.zeros_like(gray_image, dtype=np.uint8)
    center = (int(round(x)), int(round(y)))
    radius = int(round(r))

    cv2.circle(mask, center, radius, 255, thickness=-1)

    inner = gray_image[mask > 0]

    inner_mean = float(np.mean(inner))
    inner_median = float(np.median(inner))

    if inner_median > 80.0:
        return invalid
    
    circle_mask = np.zeros_like(gray_image, dtype=np.uint8)

    outer_circle_r = int(round(r * 1.25))
    cv2.circle(circle_mask, center, outer_circle_r, 255, -1)

    inner_circle_r = int(round(r * 1.03))
    cv2.circle(circle_mask, center, inner_circle_r, 0, -1)

    circle_values = gray_image[circle_mask > 0]
    if len(circle_values) < 20:
        ring_mean = inner_mean
    else:
        ring_mean = float(np.mean(circle_values))

    # đồng tử càng tối thì điểm càng cao.
    darkness_score = max(0.0, 1.0 - inner_median / 80.0)

    # vùng quanh đồng tử càng sáng thì điểm càng cao
    contrast_score = max(0.0, (ring_mean - inner_mean) / 255.0)

    expected_x = width * 0.52
    expected_y = height * 0.45

    center_x = 1.0 - min(abs(x - expected_x) / expected_x, 1.0)
    center_y = 1.0 - min(abs(y - expected_y) / expected_y, 1.0)

    expected_r = min_size * 0.11
    r_score = 1.0 - min(abs(r - expected_r) / expected_r, 1.0)
    score = 3.0 * darkness_score + 2.0 * contrast_score + 0.35 * center_x + 0.35 * center_y + 0.25 * r_score

    return score


def find_pupil_by_threshold(gray_image):
    height, width = gray_image.shape
    min_size = min(height, width)

    inpainted, _ = inpaint_reflections(gray_image)
    blurred = cv2.GaussianBlur(inpainted, (7, 7), 1.5)

    min_radius = max(8, int(min_size * 0.030))
    max_radius = max(32, int(min_size * 0.220))

    roi = ROI(gray_image)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    best_circle = None
    best_score = -1000.0

    # Percentile thấp để lấy vùng đồng tử thật; vùng iris/mi không được ăn quá rộng.
    percent_values = [2, 3, 4, 5, 6, 8, 10, 12]

    for percent in percent_values:
        threshold_value = min(float(np.percentile(blurred[roi > 0], percent)) + 8.0, 88.0)

        dark_region = (blurred < threshold_value).astype(np.uint8) * 255
        dark_region = cv2.bitwise_and(dark_region, roi)

        # Đóng lỗ do highlight rồi loại nhiễu nhỏ.
        dark_region = cv2.morphologyEx(dark_region, cv2.MORPH_CLOSE, kernel_medium, iterations=1)
        dark_region = cv2.morphologyEx(dark_region, cv2.MORPH_OPEN, kernel_small, iterations=1)

        contours, _ = cv2.findContours(dark_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter == 0:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]

            x, y, box_width, box_height = cv2.boundingRect(contour)

            if box_width <= 0 or box_height <= 0:
                continue

            aspect_ratio = box_width / float(box_height)

            # Cho phép pupil bị che nhẹ, nhưng loại dải mi quá dài.
            if aspect_ratio < 0.48 or aspect_ratio > 2.10:
                continue

            area_radius = float(np.sqrt(area / np.pi))
            box_radius = 0.25 * float(box_width + box_height)
            enclosing_radius = cv2.minEnclosingCircle(contour)[1]

            # Không dùng hoàn toàn enclosing circle vì mi có thể làm phóng radius.
            radius = 0.50 * area_radius + 0.35 * box_radius + 0.15 * enclosing_radius

            if radius < min_radius or radius > max_radius:
                continue

            fill_ratio = area / float(box_width * box_height + 1e-6)
            circularity = 4 * np.pi * area / float(perimeter * perimeter + 1e-6)

            if fill_ratio < 0.35 or circularity < 0.28:
                continue

            candidate = (float(center_x), float(center_y), float(radius))
            score = score_pupil_candidate(inpainted, candidate)

            # Ưu tiên candidate có hình học tốt hơn.
            score = score + 0.35 * fill_ratio + 0.25 * circularity

            if score > best_score:
                best_score = score
                best_circle = candidate

    return best_circle


def find_pupil_by_hough(gray_image):
    height, width = gray_image.shape
    min_size = min(height, width)

    inpainted, _ = inpaint_reflections(gray_image)

    blurred = cv2.GaussianBlur(inpainted, (5, 5), 1.2)
    enhanced = cv2.equalizeHist(blurred)
    enhanced = cv2.medianBlur(enhanced, 5)

    min_radius = max(10, int(min_size * 0.035))
    max_radius = max(30, int(min_size * 0.210))

    circles = cv2.HoughCircles(enhanced, cv2.HOUGH_GRADIENT, dp=1.2, minDist=35, param1=80, param2=18, minRadius=min_radius, maxRadius=max_radius)

    best_circle = None
    best_score = -1.0

    for x, y, radius in circles[0]:
        candidate = (float(x), float(y), float(radius))
        score = score_pupil_candidate(inpainted, candidate)

        if score > best_score:
            best_score = score
            best_circle = candidate

    return best_circle


def detect_pupil(gray_image):
    threshold_pupil = find_pupil_by_threshold(gray_image)
    hough_pupil = find_pupil_by_hough(gray_image)

    threshold_score = score_pupil_candidate(gray_image, threshold_pupil)
    hough_score = score_pupil_candidate(gray_image, hough_pupil)

    if threshold_pupil is None:
        return hough_pupil

    if hough_pupil is None:
        return threshold_pupil

    tx, ty, tr = threshold_pupil
    hx, hy, hr = hough_pupil

    # Nếu Hough phóng to/lệch tâm rõ rệt, thường là bắt nhầm biên iris hoặc mí.
    if hr > tr * 1.25 and abs(hy - ty) > tr * 0.25:
        return threshold_pupil

    # Nếu threshold bắt được vùng tối đủ tốt, ưu tiên threshold vì nó bám vào đồng tử thật.
    if threshold_score >= hough_score - 0.25:
        return threshold_pupil

    return hough_pupil


def sample_circle(image, center_x, center_y, radius, angles):
    height, width = image.shape

    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)

    x = np.round(x).astype(int)
    y = np.round(y).astype(int)

    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)

    pixel_values = image[y, x]

    return pixel_values



def adaptive_outer_search_limits(pupil_radius, min_size):
    #tìm biên ngoài mống mắt
    pupil_size_ratio = pupil_radius / float(min_size)

    if pupil_size_ratio >= 0.135:
        expected_ratio = 1.55
        margin_low = 0.25
        margin_high = 0.32
    elif pupil_size_ratio >= 0.105:
        expected_ratio = 1.75
        margin_low = 0.30
        margin_high = 0.35
    elif pupil_size_ratio >= 0.080:
        expected_ratio = 2.00
        margin_low = 0.35
        margin_high = 0.38
    else:
        expected_ratio = 2.25
        margin_low = 0.38
        margin_high = 0.38

    min_ratio = max(1.25, expected_ratio - margin_low)

    max_ratio = min(OUTER_RATIO_MAX, 2.65, expected_ratio + margin_high)
    
    return min_ratio, max_ratio, expected_ratio



def score_outer_circle(gray_image, grad, center_x, center_y, radius, pupil_radius, expected_radius):
    INVALID_SCORE = -1000.0

    height, width = gray_image.shape

    # Dùng cung trái/phải vì ít bị mí mắt che.
    side_angle_degrees = np.concatenate([
        np.linspace(-38, 38, 65),
        np.linspace(142, 218, 65),
    ])

    # Cung dưới chỉ dùng làm tín hiệu phụ.
    lower_angle_degrees = np.linspace(62, 118, 35)

    def evaluate_angles(angle_degrees, is_lower_arc=False):
        angles = np.deg2rad(angle_degrees)

        x = center_x + radius * np.cos(angles)
        y = center_y + radius * np.sin(angles)

        # Loại điểm nằm ngoài ảnh hoặc quá sát mép.
        in_image = (x >= 5) & (x < width - 5) & (y >= 5) & (y < height - 5)

        if np.mean(in_image) < 0.70:
            return None

        angles = angles[in_image]

        inner_values = sample_circle(gray_image, center_x, center_y, radius - 5, angles).astype(np.float32)
        outer_values = sample_circle(gray_image, center_x, center_y, radius + 5, angles).astype(np.float32)
        edge_values = sample_circle(grad, center_x, center_y, radius, angles).astype(np.float32)

        # Biên iris đúng thường có phía ngoài sáng hơn phía trong.
        contrast = outer_values - inner_values

        valid = (contrast > 3.0) & (outer_values > 45)

        # Nếu ảnh tối, nới điều kiện để tránh bỏ sót biên.
        if np.mean(valid) < 0.22:
            valid = (contrast > 1.2) & (outer_values > 35)

        min_valid_points = max(12, 0.16 * len(angles))

        if np.sum(valid) < min_valid_points:
            return None

        contrast_score = float(np.median(contrast[valid]))
        edge_score = float(np.median(edge_values[valid]))
        sclera_score = float(np.median(outer_values[valid])) / 255.0
        valid_ratio = float(np.mean(valid))

        # Cung dưới dễ nhiễu nên giảm trọng số.
        if is_lower_arc:
            arc_weight = 0.38
        else:
            arc_weight = 1.0

        score = arc_weight * (2.5 * contrast_score + 0.55 * edge_score + 4.0 * sclera_score + 7.0 * valid_ratio)

        return score, valid_ratio

    side_result = evaluate_angles(side_angle_degrees, is_lower_arc=False)

    if side_result is None:
        return INVALID_SCORE, 0.0

    side_score, side_valid_ratio = side_result

    lower_result = evaluate_angles(lower_angle_degrees, is_lower_arc=True)

    if lower_result is None:
        lower_score = 0.0
        lower_valid_ratio = 0.0
    else:
        lower_score, lower_valid_ratio = lower_result

    # Phạt nếu radius lệch xa giá trị kỳ vọng.
    expected_penalty = 0.11 * abs(radius - expected_radius)

    # Radius quá lớn dễ bắt nhầm mí/kính/da.
    large_radius_penalty = 0.035 * max(0.0, radius - expected_radius)

    score = side_score + lower_score - expected_penalty - large_radius_penalty

    # Cung trái/phải quan trọng hơn cung dưới.
    valid_ratio = 0.75 * side_valid_ratio + 0.25 * lower_valid_ratio

    return score, valid_ratio


def estimate_outer_iris_circle(gray_image, pupil_x, pupil_y, pupil_radius):
    height, width = gray_image.shape
    min_size = min(height, width)

    inpainted, _ = inpaint_reflections(gray_image)
    grad = gradient_magnitude(inpainted)

    min_ratio, max_ratio, expected_ratio = adaptive_outer_search_limits(
        pupil_radius,
        min_size,
    )

    min_radius = int(max(pupil_radius * min_ratio, pupil_radius + 14))
    max_radius = int(
        min(
            pupil_radius * max_ratio,
            min_size * 0.40,
            min(pupil_x, width - pupil_x, pupil_y, height - pupil_y) * 0.98,
        )
    )

    expected_radius = float(np.clip(pupil_radius * expected_ratio, min_radius, max_radius))

    if max_radius <= min_radius:
        return float(pupil_x), float(pupil_y), expected_radius

    # Tâm iris ngoài có thể lệch nhẹ so với tâm đồng tử.
    # Giới hạn tìm tâm vừa đủ; nếu cho rộng quá, vòng vàng dễ chạy theo cạnh kính/mí.
    dx_values = np.linspace(-0.16 * pupil_radius, 0.16 * pupil_radius, 7)
    dy_values = np.linspace(-0.12 * pupil_radius, 0.14 * pupil_radius, 7)

    radius_values = np.arange(min_radius, max_radius + 1, 1)

    best = None
    best_score = -1000.0

    for dx in dx_values:
        for dy in dy_values:
            center_x = float(pupil_x + dx)
            center_y = float(pupil_y + dy)

            if center_x < 5 or center_x >= width - 5 or center_y < 5 or center_y >= height - 5:
                continue

            # Phạt tâm lệch khỏi pupil, nhưng vẫn cho phép lệch nhẹ.
            center_offset_penalty = 0.06 * np.hypot(dx, dy)

            for radius in radius_values:
                score, valid_ratio = score_outer_circle(
                    inpainted,
                    grad,
                    center_x,
                    center_y,
                    float(radius),
                    pupil_radius,
                    expected_radius,
                )

                score = score + 6.0 * valid_ratio - center_offset_penalty

                if score > best_score:
                    best_score = score
                    best = (center_x, center_y, float(radius), valid_ratio)

    if best is None:
        return float(pupil_x), float(pupil_y), expected_radius

    iris_x, iris_y, iris_radius, valid_ratio = best

    if valid_ratio < 0.18:
        return float(pupil_x), float(pupil_y), expected_radius

    # Chống case chọn sát max_radius do cạnh kính/mí: kéo nhẹ về expected nếu quá xa.
    max_reasonable_radius = expected_radius * 1.14

    if iris_radius > max_reasonable_radius:
        iris_radius = 0.55 * iris_radius + 0.45 * max_reasonable_radius

    iris_radius = float(np.clip(iris_radius, min_radius, max_radius))

    return float(iris_x), float(iris_y), float(iris_radius)

def normalize_iris(gray_image, pupil_x, pupil_y, pupil_radius, iris_radius, iris_x=None, iris_y=None):
    height, width = gray_image.shape

    if iris_x is None:
        iris_x = pupil_x

    if iris_y is None:
        iris_y = pupil_y

    theta = np.linspace(0, 2 * np.pi, NORM_COLS, endpoint=False)
    radius_ratio = np.linspace(0.12, 0.92, NORM_ROWS)

    theta_grid, ratio_grid = np.meshgrid(theta, radius_ratio)

    # Rubber-sheet: nội suy từ biên đồng tử tới biên iris.
    # Cho phép pupil và iris không đồng tâm.
    pupil_boundary_x = pupil_x + pupil_radius * np.cos(theta_grid)
    pupil_boundary_y = pupil_y + pupil_radius * np.sin(theta_grid)

    iris_boundary_x = iris_x + iris_radius * np.cos(theta_grid)
    iris_boundary_y = iris_y + iris_radius * np.sin(theta_grid)

    x_map = ((1.0 - ratio_grid) * pupil_boundary_x + ratio_grid * iris_boundary_x).astype(np.float32)
    y_map = ((1.0 - ratio_grid) * pupil_boundary_y + ratio_grid * iris_boundary_y).astype(np.float32)

    normalized = cv2.remap(
        gray_image,
        x_map,
        y_map,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    in_image = (x_map >= 0) & (x_map < width) & (y_map >= 0) & (y_map < height)

    # Loại vùng quá tối/quá sáng: pupil sót, lông mi, highlight, specular reflection.
    valid_pixel = (normalized > 15) & (normalized < 240)

    mask = in_image & valid_pixel

    sin_theta = np.sin(theta_grid)

    upper_eyelid_zone = (sin_theta < -0.22) & (ratio_grid > 0.30)
    lower_eyelid_zone = (sin_theta > 0.78) & (ratio_grid > 0.72)

    mask = mask & (~upper_eyelid_zone) & (~lower_eyelid_zone)

    return normalized, mask


def build_gabor_kernel(frequency, theta, use_sin=False):
    kernel_size = 21
    sigma = 4.0
    half = kernel_size // 2

    y, x = np.mgrid[-half:half + 1, -half:half + 1]

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    gaussian = np.exp(-(x_theta ** 2 + y_theta ** 2) / (2 * sigma ** 2))

    if use_sin:
        wave = np.sin(2 * np.pi * frequency * x_theta)
    else:
        wave = np.cos(2 * np.pi * frequency * x_theta)

    kernel = gaussian * wave

    # Loại DC component để response tập trung vào texture hơn nền sáng/tối.
    kernel = kernel - np.mean(kernel)

    norm = np.sqrt(np.sum(kernel ** 2))

    if norm > 1e-6:
        kernel = kernel / norm

    return kernel.astype(np.float32)


def extract_code(normalized_iris, mask, return_mask=False):
    normalized_float = normalized_iris.astype(np.float32)
    all_bits = []
    all_masks = []

    for frequency, theta, use_sin in GABOR_BANK:
        kernel = build_gabor_kernel(frequency, theta, use_sin)
        response = cv2.filter2D(normalized_float, cv2.CV_32F, kernel)

        bits = (response > 0).astype(np.uint8)
        bits = np.where(mask, bits, 0)

        all_bits.append(bits)
        all_masks.append(mask.astype(bool))

    iris_code = np.stack(all_bits, axis=0).reshape(-1)
    iris_mask = np.stack(all_masks, axis=0).reshape(-1)

    if return_mask:
        return iris_code, iris_mask

    return iris_code


def hamming(code_a, code_b, mask_a=None, mask_b=None):
    if len(code_a) != len(code_b):
        raise ValueError("Hai Iris Code phai co cung do dai")

    n_filters = len(GABOR_BANK)

    code_a = code_a.reshape(n_filters, NORM_ROWS, NORM_COLS)
    code_b = code_b.reshape(n_filters, NORM_ROWS, NORM_COLS)

    if mask_a is None:
        mask_a = np.ones_like(code_a, dtype=bool)
    else:
        mask_a = mask_a.reshape(n_filters, NORM_ROWS, NORM_COLS).astype(bool)

    if mask_b is None:
        mask_b = np.ones_like(code_b, dtype=bool)
    else:
        mask_b = mask_b.reshape(n_filters, NORM_ROWS, NORM_COLS).astype(bool)

    best_distance = 1.0

    for shift in range(-MAX_SHIFT, MAX_SHIFT + 1):
        shifted_b = np.roll(code_b, shift=shift, axis=2)
        shifted_mask_b = np.roll(mask_b, shift=shift, axis=2)

        valid = mask_a & shifted_mask_b
        valid_count = int(np.sum(valid))

        if valid_count < 0.25 * valid.size:
            continue

        difference = code_a != shifted_b
        distance = float(np.mean(difference[valid]))

        if distance < best_distance:
            best_distance = distance

    return best_distance


def process(image_path, return_mask=False):
    gray_image = read_gray_image(image_path)

    if gray_image is None:
        return None

    pupil = detect_pupil(gray_image)

    if pupil is None:
        return None

    pupil_x, pupil_y, pupil_radius = pupil

    iris_x, iris_y, iris_radius = estimate_outer_iris_circle(gray_image=gray_image, pupil_x=pupil_x, pupil_y=pupil_y, pupil_radius=pupil_radius)

    normalized_iris, norm_mask = normalize_iris(gray_image=gray_image, pupil_x=pupil_x, pupil_y=pupil_y, pupil_radius=pupil_radius, iris_radius=iris_radius, iris_x=iris_x, iris_y=iris_y)

    iris_code, iris_mask = extract_code(normalized_iris, norm_mask, return_mask=True)

    pupil_info = (int(round(pupil_x)), int(round(pupil_y)),int(round(pupil_radius)))

    iris_info = (int(round(iris_x)), int(round(iris_y)), int(round(iris_radius)))

    if return_mask:
        return iris_code, iris_mask, gray_image, normalized_iris, norm_mask, pupil_info, iris_info

    return iris_code, gray_image, normalized_iris, pupil_info, iris_info