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
        
        image_files = []
        for file in all_files:
            file_lower = file.lower()
            if file_lower.endswith(".jpg") or file_lower.endswith(".jpeg") or file_lower.endswith(".png") or file_lower.endswith(".bmp"):
                image_files.append(file)
        
        image_files.sort()
        
        result = image_files[:limit]
        
        return result

    def load(self, base="data", authorized_users=None, samples_per_eye=4, verbose=True):
        base = Path(base)
        
        self.db = {}

        if not base.exists():
            if verbose:
                print(f"[ERROR] Không tìm thấy thư mục database: {base}")
            return

        if authorized_users is None:
            person_folders = []
            for item in base.iterdir():
                if item.is_dir():
                    person_folders.append(item.name)
            person_folders.sort()
        else:
            person_folders = []
            for user in authorized_users:
                user_str = str(user)
                formatted_user = user_str.zfill(3)
                person_folders.append(formatted_user)

        # In thông tin quá trình load
        if verbose:
            print("\n========== LOAD AUTHORIZED IRIS DATABASE ==========\n")
            print(f"[DATA] {base}")
            
            # Tạo chuỗi danh sách các thư mục người dùng
            users_str = ', '.join(person_folders)
            print(f"[USERS] {users_str}")
            
            print(f"[SAMPLES/EYE] {samples_per_eye}")
            print("[CACHE] Disabled: đọc và xử lý ảnh trực tiếp mỗi lần chạy.\n")

        # Duyệt qua từng người dùng được phép
        for person_folder in person_folders:
            # Duyệt qua từng mắt (L hoặc R)
            for eye in ["L", "R"]:
                # Tạo nhãn cho label này (ví dụ: "001-L")
                label = f"{person_folder}-{eye}"
                
                # Xác định đường dẫn thư mục mắt
                eye_folder = base / person_folder / eye
                
                # Khởi tạo danh sách iris code cho mắt này
                iris_codes = []

                if verbose:
                    print(f"[USER] {label}")

                # Lấy tối đa samples_per_eye ảnh từ thư mục mắt
                image_filenames = self._image_files(eye_folder, samples_per_eye)
                
                # Duyệt qua từng ảnh
                for image_filename in image_filenames:
                    # Tạo đường dẫn tệp hình ảnh
                    image_path = eye_folder / image_filename
                    
                    # Xử lý ảnh để trích xuất iris code
                    result = process(image_path)

                    # Kiểm tra xem xử lý có thành công không
                    if result is None:
                        if verbose:
                            print(f"   ERR {image_filename}")
                        continue

                    # Tách iris code từ kết quả xử lý
                    iris_code = result[0]
                    
                    # Thêm iris code vào danh sách
                    iris_codes.append(iris_code)

                    if verbose:
                        print(f"   OK  {image_filename}")

                # Lưu iris codes vào database nếu có ít nhất một sample
                if iris_codes:
                    self.db[label] = iris_codes
                    
                    if verbose:
                        sample_count = len(iris_codes)
                        print(f"   -> {sample_count} samples\n")
                elif verbose:
                    print("   -> failed\n")

        # In tóm tắt kết quả load
        if verbose:
            # Tính tổng số iris codes đã load
            total_codes = 0
            for codes in self.db.values():
                total_codes = total_codes + len(codes)
            
            # Tính số labels (người dùng x mắt)
            label_count = len(self.db)
            
            print(f"========== DONE: {label_count} labels / {total_codes} iris codes ==========\n")

    def match(self, input_iris_code, top_k=3, ambiguity_margin=0.005):
        # Khởi tạo danh sách điểm số (label, distance)
        scores = []

        # Duyệt qua từng label trong database
        for label in self.db:
            stored_codes = self.db[label]
            
            # Tính khoảng cách Hamming giữa iris code đầu vào và tất cả stored codes
            distances = []
            for code in stored_codes:
                distance = hamming(input_iris_code, code)
                distances.append(distance)
            
            # Nếu có ít nhất một stored code, lấy khoảng cách nhỏ nhất
            if distances:
                min_distance = min(distances)
                # Thêm (label, khoảng cách nhỏ nhất) vào danh sách scores
                scores.append((label, min_distance))

        for i in range(len(scores)):
            for j in range(i + 1, len(scores)):
                item_i = scores[i]
                item_j = scores[j]
                
                distance_i = item_i[1]
                distance_j = item_j[1]
                
                # Nếu item_j có khoảng cách nhỏ hơn, hoán đổi
                if distance_j < distance_i:
                    scores[i] = item_j
                    scores[j] = item_i

        top_results = scores[:top_k]

        if not scores:
            return top_results, None

        if len(scores) >= 2:
            best_result = scores[0]
            second_result = scores[1]
            
            best_distance = best_result[1]
            second_distance = second_result[1]
            
            # Tính hiệu số giữa hai khoảng cách
            distance_diff = abs(best_distance - second_distance)
            
            # Nếu hiệu số nhỏ hơn ngưỡng, coi là ambiguous
            if distance_diff < ambiguity_margin:
                return top_results, None

        best_match = scores[0]
        
        return top_results, best_match

    def labels(self):
        label_list = list(self.db.keys())
        
        label_list.sort()
        
        return label_list
