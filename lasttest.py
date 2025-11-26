import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# ================================
# Model
# ================================
class CNN(nn.Module):
    def __init__(self, num_classes=64):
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
# LABELS (62 ký tự + thêm 2 nhãn)
# ================================
labels_64 = [
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z",
    "circle","rectangle"
]


# ================================
# MAIN TEST
# ================================
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Đang dùng:", device)

    # Transform giống lúc train
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # ================================
    # Load ONE IMAGE từ thư mục test1
    # ================================
    test_folder = r"Y:\TrainAI\handwritten-english-characters-and-digits\combined_folder\test1"

    # Lấy file đầu tiên trong test1
    files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if len(files) == 0:
        raise FileNotFoundError("Không tìm thấy ảnh trong thư mục test1!")

    image_path = os.path.join(test_folder, files[0])
    print("Đang test ảnh:", image_path)

    # Load ảnh
    img = Image.open(image_path)
    img = transform(img).unsqueeze(0).to(device)   # (1,1,28,28)

    # ================================
    # Load model + checkpoint
    # ================================
    checkpoint_path = "cnn_checkpoint.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Không tìm thấy checkpoint cnn_checkpoint.pth!")

    model = CNN(num_classes=64).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    model.eval()

    # ================================
    # Predict
    # ================================
    with torch.no_grad():
        output = model(img)
        _, pred = torch.max(output, dim=1)

    predicted_label = labels_64[pred.item()]

    print("\n==============================")
    print("KẾT QUẢ DỰ ĐOÁN:", predicted_label)
    print("==============================")
