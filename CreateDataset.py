import os
import random
from PIL import Image, ImageDraw

# ===========================
# ĐƯỜNG DẪN DATASET GỐC
# ===========================
root_train = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\train"
root_test  = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\test"

os.makedirs(root_train, exist_ok=True)
os.makedirs(root_test, exist_ok=True)

IMG_SIZE = 100   # ảnh gốc 100×100 px
STROKE = 4       # độ dày nét


# ===========================
# HÀM VẼ HÌNH TRÒN (NÉT ĐEN, NỀN TRẮNG)
# ===========================
def create_circle(path, count):
    os.makedirs(path, exist_ok=True)
    for i in range(count):
        img = Image.new("L", (IMG_SIZE, IMG_SIZE), 255)  # nền trắng
        draw = ImageDraw.Draw(img)

        r = random.randint(20, 40)
        cx = random.randint(r + 5, IMG_SIZE - r - 5)
        cy = random.randint(r + 5, IMG_SIZE - r - 5)

        draw.ellipse(
            (cx - r, cy - r, cx + r, cy + r),
            outline=0,              # nét đen
            width=STROKE
        )

        img.save(f"{path}/{i}.png")


# ===========================
# HÀM VẼ HÌNH CHỮ NHẬT (NÉT ĐEN, NỀN TRẮNG)
# ===========================
def create_rectangle(path, count):
    os.makedirs(path, exist_ok=True)
    for i in range(count):
        img = Image.new("L", (IMG_SIZE, IMG_SIZE), 255)  # nền trắng
        draw = ImageDraw.Draw(img)

        w = random.randint(30, 70)
        h = random.randint(20, 60)

        x1 = random.randint(5, IMG_SIZE - w - 5)
        y1 = random.randint(5, IMG_SIZE - h - 5)

        draw.rectangle(
            (x1, y1, x1 + w, y1 + h),
            outline=0,              # nét đen
            width=STROKE
        )

        img.save(f"{path}/{i}.png")


# ===========================
# TẠO DATASET
# ===========================
print(">> Đang tạo dataset hình tròn & chữ nhật...")

create_circle(os.path.join(root_train, "circle"), 2000)
create_rectangle(os.path.join(root_train, "rectangle"), 2000)

create_circle(os.path.join(root_test, "circle"), 400)
create_rectangle(os.path.join(root_test, "rectangle"), 400)

print(">> HOÀN TẤT – ĐÃ TẠO 2 CLASS circle + rectangle (nền trắng, nét đen, 100x100)")
