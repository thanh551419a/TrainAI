import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt  # cần để hiển thị ảnh

# ============================
# LOAD DATA
# ============================
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_path = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\train"

train_data = datasets.ImageFolder(train_path, transform=transform)

# ============================
# LẤY ẢNH ĐẦU TIÊN + LABEL
# ============================
image_tensor, label = train_data[0]

print("Label số:", label)
print("Tên class:", train_data.classes[label])
print("Kích thước tensor:", image_tensor.shape)

# ============================
# HIỂN THỊ ẢNH
# ============================
# Chuyển ngược lại từ [-1,1] về [0,1]
image = image_tensor * 0.5 + 0.5
image = image.squeeze(0)  # bỏ kênh 1xHxW → HxW

plt.imshow(image, cmap="gray")
plt.title(f"Label: {train_data.classes[label]}")
plt.axis("off")
plt.show()
