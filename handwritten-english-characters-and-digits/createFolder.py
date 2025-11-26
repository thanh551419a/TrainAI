import os
import shutil

# ================================
# CẤU HÌNH ĐƯỜNG DẪN
# ================================
train_folder = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\train"
test1_folder = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\test1"

# Tạo test1 nếu chưa có
os.makedirs(test1_folder, exist_ok=True)

# ================================
# TẠO THƯ MỤC
# ================================
train_classes = sorted(os.listdir(train_folder))

print("Tìm thấy", len(train_classes), "class trong train")
print(train_classes)

for cls in train_classes:
    new_dir = os.path.join(test1_folder, cls)
    os.makedirs(new_dir, exist_ok=True)

print("\n>> ĐÃ TẠO TOÀN BỘ", len(train_classes), "THƯ MỤC TRONG test1")
