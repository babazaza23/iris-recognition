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
HAMMING_THRESHOLD = 0.21
TOP_K = 3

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
    valid_code = iris_code[: code_rows * code_width]
    code_image = valid_code.reshape(code_rows, code_width)
    result = (code_image * 255).astype(np.uint8)
    return result


def save_output_images(
    output_dir,
    original_image,
    normalized_iris,
    iris_code,
    pupil_info,
    iris_info,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    segmentation_image = draw_segmentation_result(
        image=original_image,
        pupil_info=pupil_info,
        iris_info=iris_info,
    )

    normalized_iris_image = convert_normalized_iris_to_image(normalized_iris)
    iris_code_image = convert_iris_code_to_image(iris_code)

    segmentation_path = str(output_dir / "01_segmentation_overlay.jpg")
    cv2.imwrite(segmentation_path, segmentation_image)
    
    normalized_path = str(output_dir / "02_normalized_iris.jpg")
    cv2.imwrite(normalized_path, normalized_iris_image)
    
    code_path = str(output_dir / "03_iris_code.png")
    cv2.imwrite(code_path, iris_code_image)

def print_system_info(input_image, authorized_users):
    print("========== IRIS RECOGNITION DEMO ==========")
    print(f"Input image           : {input_image}")
    print(f"Data folder           : {DATA_DIR}")
    
    users_list = ', '.join(authorized_users)
    print(f"Authorized users      : {users_list}")

    user_count = len(authorized_users)
    print(f"Number of users       : {user_count}")
    
    print(f"Samples per eye       : {SAMPLES_PER_EYE}")
    print(f"Hamming threshold     : {HAMMING_THRESHOLD:.3f}")

def print_processing_info(
    normalized_iris,
    iris_code,
    pupil_info,
    iris_info,
):

    pupil_x = pupil_info[0]
    pupil_y = pupil_info[1]
    pupil_radius = pupil_info[2]

    iris_x = iris_info[0]
    iris_y = iris_info[1]
    iris_radius = iris_info[2]

    print("\n========== IMAGE PROCESSING RESULT ==========")
    print(f"Pupil circle          : center=({pupil_x}, {pupil_y}), radius={pupil_radius}")
    print(f"Outer iris circle     : center=({iris_x}, {iris_y}), radius={iris_radius}")

    iris_width = normalized_iris.shape[1]
    iris_height = normalized_iris.shape[0]
    print(f"Normalized iris size  : {iris_width} x {iris_height}")

    code_length = len(iris_code)
    print(f"Iris Code length      : {code_length} bits")

def print_top_matches(top_results):
    print("\n========== TOP MATCHES ==========")
    print(f"{'Rank':<6}{'Label':<12}{'Hamming distance':<20}")
    print("-" * 38)

    rank = 1
    for result in top_results:
        label = result[0]
        distance = result[1]

        print(f"{rank:<6}{label:<12}{distance:<20.4f}")
        
        rank = rank + 1

    print("-" * 38)


# Hàm in quyết định cuối cùng (xác nhận/từ chối người dùng)
def print_final_decision(best_match):
    print("\n========== FINAL DECISION ==========")

    if best_match is None:
        print("Best match            : none")
        print("Decision              : AMBIGUOUS / NOT RELIABLE")
        return

    label = best_match[0]
    distance = best_match[1]

    if distance < HAMMING_THRESHOLD:
        print(f"Best match            : {label}")
        print(f"Best distance         : {distance:.4f}")
        print("Decision              : AUTHORIZED")
    else:
        print("Best match            : no reliable authorized user")
        print(f"Best distance         : {distance:.4f}")
        print("Decision              : UNAUTHORIZED")


def print_saved_files(output_dir):
    print("\n========== SAVED OUTPUT IMAGES ==========")
    print(f"Output folder         : {output_dir}")
    print("Saved                 : 01_segmentation_overlay.jpg")
    print("Saved                 : 02_normalized_iris.jpg")
    print("Saved                 : 03_iris_code.png")


def build_argument_parser():
    
    parser = argparse.ArgumentParser(
        description="Simple Iris Recognition demo."
    )

    parser.add_argument(
        "image",
        help="Path to the input eye image, for example: data/004/L/S5004L03.jpg",
    )

    return parser


def main():
    args = build_argument_parser().parse_args()
    input_image = Path(args.image)

    output_dir = OUTPUT_ROOT / input_image.stem

    if not input_image.exists():
        print(f"[ERROR] Input image not found: {input_image}")
        return

    authorized_users = get_authorized_users(DATA_DIR)

    if len(authorized_users) == 0:
        print(f"[ERROR] No authorized users found in: {DATA_DIR}")
        return

    print_system_info(input_image, authorized_users)

    database = IrisDB()
    database.load(
        base=DATA_DIR,
        authorized_users=authorized_users,
        samples_per_eye=SAMPLES_PER_EYE,
        verbose=True,
    )

    result = process(input_image)

    if result is None:
        print("[ERROR] Could not detect iris or pupil in the input image.")
        return

    iris_code = result[0]
    original_image = result[1]
    normalized_iris = result[2]
    pupil_info = result[3]
    iris_info = result[4]

    top_results = None
    best_match = None
    match_result = database.match(
        input_iris_code=iris_code,
        top_k=TOP_K,
    )
    top_results = match_result[0]
    best_match = match_result[1]

    print_processing_info(
        normalized_iris=normalized_iris,
        iris_code=iris_code,
        pupil_info=pupil_info,
        iris_info=iris_info,
    )

    print_top_matches(top_results)
    
    print_final_decision(best_match)

    save_output_images(
        output_dir=output_dir,
        original_image=original_image,
        normalized_iris=normalized_iris,
        iris_code=iris_code,
        pupil_info=pupil_info,
        iris_info=iris_info,
    )

    print_saved_files(output_dir)

if __name__ == "__main__":
    main()
