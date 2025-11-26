import torch
import torch.nn as nn
import torch.optim as optim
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
# MAIN
# ================================
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Đang dùng:", device)

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_path = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\train"

    train_data = datasets.ImageFolder(train_path, transform=transform)

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    num_classes = len(train_data.classes)

    model = CNN(num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    checkpoint_path = "cnn_checkpoint.pth"
    start_epoch = 0

    # ================================
    # LOAD CHECKPOINT
    # ================================
    if os.path.exists(checkpoint_path):
        print(">> Phát hiện checkpoint – tiếp tục training")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
    else:
        print(">> Không có checkpoint – bắt đầu từ đầu")


    # ================================
    # TRAINING
    # ================================
    epochs = 10

    for epoch in range(start_epoch, start_epoch+epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        total_batches = len(train_loader)
        total_samples = len(train_data)

        print(f"\nEpoch [{epoch + 1}/{start_epoch+epochs}]")

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Accuracy
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # ===========================
            # HIỂN THỊ PROGRESS BAR
            # ===========================
            progress = (batch_idx + 1) / total_batches
            bar_len = 30
            filled = int(bar_len * progress)
            bar = "█" * filled + "-" * (bar_len - filled)

            current_sample = (batch_idx + 1) * train_loader.batch_size
            if current_sample > total_samples:
                current_sample = total_samples

            print(
                f"\r[{bar}] {progress * 100:5.1f}% | "
                f"Ảnh: {current_sample}/{total_samples} | "
                f"Loss: {total_loss / (batch_idx + 1):.4f} | "
                f"Acc: {correct / total * 100:.2f}%",
                end=""
            )

        print()  # xuống dòng epoch

        # ================================
        # LƯU CHECKPOINT MỖI KHI XONG 1 EPOCH
        # ================================
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }, checkpoint_path)

        print(f">> Đã lưu checkpoint tại epoch {epoch + 1}")


    print("Train hoàn tất!")
