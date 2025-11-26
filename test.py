import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os

# ================================
# Model
# ================================
class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


# ================================
# MAIN TEST
# ================================
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Đang dùng:", device)

    # Transform giống hệt lúc train
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # ================================
    # Load dataset TEST
    # ================================
    test_path = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\test1"

    test_data = datasets.ImageFolder(test_path, transform=transform)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    num_classes = len(test_data.classes)
    print("Tổng số nhãn trong test:", num_classes)
    print("Tên nhãn:", test_data.classes)

    # ================================
    # Load model + checkpoint
    # ================================
    model = CNN(num_classes).to(device)

    checkpoint_path = "cnn_checkpoint.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Không tìm thấy file cnn_checkpoint.pth để test!")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    print(">> Đã load checkpoint ở epoch:", checkpoint["epoch"] + 1)

    model.eval()

    # ================================
    # TEST
    # ================================
    total = 0
    correct = 0

    print("\n===== KẾT QUẢ DỰ ĐOÁN =====\n")

    with torch.no_grad():
        for idx, (img, label) in enumerate(test_loader):
            img = img.to(device)
            label = label.to(device)

            output = model(img)
            _, pred = torch.max(output, 1)

            real_label = test_data.classes[label.item()]
            pred_label = test_data.classes[pred.item()]

            print(f"Ảnh {idx+1:04d}:  Thực tế = {real_label}   |   Dự đoán = {pred_label}")

            total += 1
            correct += (pred == label).sum().item()

    # ================================
    # KẾT QUẢ CUỐI CÙNG
    # ================================
    acc = correct / total * 100
    print("\n==============================")
    print(f"Accuracy: {correct}/{total}  →  {acc:.2f}%")
    print("==============================")
