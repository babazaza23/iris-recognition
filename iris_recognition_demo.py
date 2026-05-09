import argparse
from pathlib import Path

import cv2
import numpy as np

from iris_core import NORM_COLS, process
from iris_db import IrisDB


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

MAX_AUTHORIZED_USERS = 20
SAMPLES_PER_EYE = 6
HAMMING_THRESHOLD = 0.21 #nếu bé hơn ngường này thì AUTHORIZED, ngược lại UNAUTHORIZED
TOP_K = 3 # Lấy 3 cái cao nhất 

OUTPUT_ROOT = PROJECT_DIR / "output"


def get_authorized_users(data_dir):
    users = []

    if not data_dir.exists():
        return users

    for item in data_dir.iterdir():
        if item.is_dir() and item.name.isdigit():
            users.append(item.name)

    users.sort()
    limited_users = users[:MAX_AUTHORIZED_USERS]
    return limited_users


def draw_segmentation_result(image, pupil_info, iris_info):
    result_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    pupil_x, pupil_y, pupil_radius = pupil_info
    iris_x, iris_y, iris_radius = iris_info

    cv2.circle(result_image, (iris_x, iris_y), iris_radius, (0, 255, 255), 3)
    cv2.circle(result_image, (pupil_x, pupil_y), pupil_radius, (0, 255, 0), 3)
    cv2.circle(result_image, (pupil_x, pupil_y), 4, (0, 0, 255), -1)

    return result_image


def convert_normalized_iris_to_image(normalized_iris):
    image = cv2.normalize(normalized_iris, None, 0, 255, cv2.NORM_MINMAX)
    image = image.astype(np.uint8)
    return image


def convert_iris_code_to_image(iris_code):
    code_width = NORM_COLS
    code_rows = len(iris_code) // code_width
    number_of_valid_bits = code_rows * code_width
    valid_code = iris_code[0:number_of_valid_bits]
    code_image = valid_code.reshape(code_rows, code_width)
    result = (code_image * 255).astype(np.uint8) #chuyển dữ liệu thành kiểu chuẩn của OpenCV
    return result


def save_output_images(output_dir, original_image, normalized_iris, iris_code, pupil_info, iris_info):
    output_dir.mkdir(parents=True, exist_ok=True)

    segmentation_image = draw_segmentation_result(image=original_image, pupil_info=pupil_info, iris_info=iris_info)

    normalized_iris_image = convert_normalized_iris_to_image(normalized_iris)
    iris_code_image = convert_iris_code_to_image(iris_code)

    segmentation_path = str(output_dir / "01_segmentation_overlay.jpg")
    cv2.imwrite(segmentation_path, segmentation_image)
    
    normalized_path = str(output_dir / "02_normalized_iris.jpg")
    cv2.imwrite(normalized_path, normalized_iris_image)
    
    code_path = str(output_dir / "03_iris_code.png")
    cv2.imwrite(code_path, iris_code_image)

def print_system_info(input_image, authorized_users):
    print("========== DEMO NHẬN DẠNG MỐNG MẮT ==========")
    print(f"Ảnh đầu vào           : {input_image}")
    print(f"Thư mục dữ liệu       : {DATA_DIR}")
    
    users_list = ', '.join(authorized_users)
    print(f"Người dùng được phép  : {users_list}")

    user_count = len(authorized_users)
    print(f"Số lượng người dùng   : {user_count}")
    
    print(f"Mẫu trên mắt          : {SAMPLES_PER_EYE}")
    print(f"Ngưỡng Hamming        : {HAMMING_THRESHOLD:.3f}")

def print_processing_info(normalized_iris, iris_code, pupil_info, iris_info):

    pupil_x = pupil_info[0]
    pupil_y = pupil_info[1]
    pupil_radius = pupil_info[2]

    iris_x = iris_info[0]
    iris_y = iris_info[1]
    iris_radius = iris_info[2]

    print("\n========== KẾT QUẢ XỬ LÝ ẢNH ==========")
    print(f"Vòng tròn học sinh    : tâm=({pupil_x}, {pupil_y}), bán kính={pupil_radius}")
    print(f"Vòng tròn mống mắt    : tâm=({iris_x}, {iris_y}), bán kính={iris_radius}")

    iris_width = normalized_iris.shape[1]
    iris_height = normalized_iris.shape[0]
    print(f"Kích thước mống mắt   : {iris_width} x {iris_height}")

    code_length = len(iris_code)
    print(f"Độ dài mã mống mắt    : {code_length} bit")

def print_top_matches(top_results):
    print("\n========== KẾT QUẢ HÀNG ĐẦU ==========")
    print(f"{'Xếp hạng':<6}{'Nhãn':<12}{'Khoảng cách':<20}")
    print("-" * 38)

    rank = 1
    for result in top_results:
        label = result[0]
        distance = result[1]

        print(f"{rank:<6}{label:<12}{distance:<20.4f}")
        
        rank = rank + 1

    print("-" * 38)

def print_final_decision(best_match):
    print("\n========== QUYẾT ĐỊNH CUỐI CÙNG ==========")

    if best_match is None:
        print("Kết quả tốt nhất      : không")
        print("Quyết định            : KHÔNG RÕ / KHÔNG ĐẠN DỰ")
        return

    label = best_match[0]
    distance = best_match[1]

    if distance < HAMMING_THRESHOLD:
        print(f"Kết quả tốt nhất      : {label}")
        print(f"Khoảng cách tốt nhất  : {distance:.4f}")
        print("Quyết định            : ĐƯỢC PHÉP")
    else:
        print("Kết quả tốt nhất      : không có người dùng được phép đáng tin cậy")
        print(f"Khoảng cách tốt nhất  : {distance:.4f}")
        print("Quyết định            : KHÔNG ĐƯỢC PHÉP")


def print_saved_files(output_dir):
    print("\n========== ẢNH ĐẦU RA ĐÃ LƯU ==========")
    print(f"Thư mục đầu ra        : {output_dir}")
    print("Đã lưu                : 01_segmentation_overlay.jpg")
    print("Đã lưu                : 02_normalized_iris.jpg")
    print("Đã lưu                : 03_iris_code.png")


def build_argument_parser():
    
    parser = argparse.ArgumentParser(description="Simple Iris Recognition demo.")

    parser.add_argument("image", help="Path to the input eye image, for example: data/004/L/S5004L03.jpg")

    return parser


def main():
    args = build_argument_parser().parse_args()
    input_image = Path(args.image)

    output_dir = OUTPUT_ROOT / input_image.stem

    if not input_image.exists():
        print(f"[LỖI] Không tìm thấy ảnh đầu vào: {input_image}")
        return

    authorized_users = get_authorized_users(DATA_DIR)

    if len(authorized_users) == 0:
        print(f"[LỖI] Không tìm thấy người dùng được phép trong: {DATA_DIR}")
        return

    print_system_info(input_image, authorized_users)

    database = IrisDB()
    database.load(base=DATA_DIR, authorized_users=authorized_users, samples_per_eye=SAMPLES_PER_EYE, verbose=True)

    result = process(input_image)

    if result is None:
        print("[LỖI] Không thể phát hiện mống mắt hoặc học sinh trong ảnh đầu vào.")
        return

    iris_code = result[0]
    original_image = result[1]
    normalized_iris = result[2]
    pupil_info = result[3]
    iris_info = result[4]

    top_results = None
    best_match = None
    match_result = database.match(input_iris_code=iris_code, top_k=TOP_K)
    top_results = match_result[0]
    best_match = match_result[1]

    print_processing_info(normalized_iris=normalized_iris, iris_code=iris_code, pupil_info=pupil_info, iris_info=iris_info)

    print_top_matches(top_results)
    
    print_final_decision(best_match)

    save_output_images(output_dir=output_dir, original_image=original_image, normalized_iris=normalized_iris, iris_code=iris_code, pupil_info=pupil_info, iris_info=iris_info)

    print_saved_files(output_dir)

if __name__ == "__main__":
    main()
