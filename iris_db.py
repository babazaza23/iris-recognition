import os
from pathlib import Path
from iris_core import process, hamming


class IrisDB:

    def __init__(self):
        self.db = {}

    @staticmethod
    def _image_files(folder, limit):
        if not folder.exists():
            return []
        all_files = os.listdir(folder)
        image_files = [f for f in all_files if f.lower().endswith((".jpg"))]
        image_files.sort()
        return image_files[:limit]

    def load(self, base="data", authorized_users=None, samples_per_eye=4, verbose=True):
        base = Path(base)
        self.db = {}

        if not base.exists():
            if verbose:
                print(f"[ERROR] Không tìm thấy thư mục database: {base}")
            return

        if authorized_users is None:
            person_folders = sorted([item.name for item in base.iterdir() if item.is_dir()])
        else:
            person_folders = [str(user).zfill(3) for user in authorized_users]

        if verbose:
            print("\n========== TẢI CƠ SỞ DỮ LIỆU MỐNG MẮT ĐƯỢC CẤP QUYỀN ==========\n")
            print(f"[THƯ MỤC DỮ LIỆU] {base}")
            print(f"[NGƯỜI DÙNG] {', '.join(person_folders)}")
            print(f"[SỐ ẢNH MỖI MẮT] {samples_per_eye}")

        for person_folder in person_folders:
            for eye in ["L", "R"]:
                label = f"{person_folder}-{eye}"
                eye_folder = base / person_folder / eye
                iris_codes = []

                if verbose:
                     print(f"[ĐANG XỬ LÝ] Người dùng {person_folder} - {eye}")

                image_filenames = self._image_files(eye_folder, samples_per_eye)

                for image_filename in image_filenames:
                    image_path = eye_folder / image_filename
                    result = process(image_path)

                    if result is None:
                        if verbose:
                            print(f"   LỖI  {image_filename} - không xử lý được ảnh")
                        continue

                    iris_code = result[0]
                    iris_codes.append(iris_code)

                    if verbose:
                        print(f"   OK  {image_filename}")

                if iris_codes:
                    self.db[label] = iris_codes
                    if verbose:
                        print(f"   -> Đã lưu {len(iris_codes)} mẫu cho nhãn {label}\n")
                elif verbose:
                    print(f"   -> Không có mẫu hợp lệ cho nhãn {label}\n")

        if verbose:
            total_codes = sum(len(codes) for codes in self.db.values())
            label_count = len(self.db)
            print(f"========== HOÀN TẤT: {label_count} nhãn / ")
            print(f"{total_codes} Iris Code ==========\n")

    def match(self, input_iris_code, top_k=3, ambiguity_margin=0.005):
        scores = []

        for label in self.db:
            distances = [hamming(input_iris_code, code) for code in self.db[label]]
            if distances:
                scores.append((label, min(distances)))

        scores.sort(key=lambda x: x[1])
        top_results = scores[:top_k]

        if not scores:
            return top_results, None

        if len(scores) >= 2 and abs(scores[0][1] - scores[1][1]) < ambiguity_margin:
            return top_results, None

        return top_results, scores[0]

    def labels(self):
        return sorted(self.db.keys())