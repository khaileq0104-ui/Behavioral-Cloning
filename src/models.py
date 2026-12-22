"""Ba CNN hồi quy. PyTorch tự khởi tạo Conv và Linear khi tạo mô hình."""
from torch import nn


def get_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Activation không hợp lệ: {name}")


class BaselineCNN(nn.Module):
    """B là số ảnh trong batch. Thứ tự các trục là (B, C, H, W)."""

    def __init__(self, activation="elu"):
        super().__init__()
        # Padding 1 giữ nguyên H, W. Pool chia đôi và làm tròn xuống.
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),   # (B, 16, 66, 200)
            get_activation(activation),       # Giữ nguyên kích thước
            nn.MaxPool2d(2),                  # (B, 16, 33, 100)
            nn.Conv2d(16, 32, 3, padding=1),  # (B, 32, 33, 100)
            get_activation(activation),
            nn.MaxPool2d(2),                  # (B, 32, 16, 50)
            nn.Conv2d(32, 64, 3, padding=1),  # (B, 64, 16, 50)
            get_activation(activation),
            nn.MaxPool2d(2),                  # (B, 64, 8, 25)
        )
        self.head = nn.Sequential(
            nn.Flatten(),                     # (B, 12800)
            nn.Linear(64 * 8 * 25, 1),        # (B, 1)
            nn.Tanh(),                        # (B, 1), giới hạn [-1, 1]
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


class PilotNet(nn.Module):
    """Không padding. Mỗi chiều mới bằng (chiều cũ - kernel) // stride + 1."""

    def __init__(self, activation="elu", dropout_rate=0.3):
        super().__init__()
        # Ảnh đã được chuẩn hóa ngay trong Dataset. Activation giữ nguyên shape.
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2),    # (B, 24, 31, 98)
            get_activation(activation),
            nn.Conv2d(24, 36, 5, stride=2),   # (B, 36, 14, 47)
            get_activation(activation),
            nn.Conv2d(36, 48, 5, stride=2),   # (B, 48, 5, 22)
            get_activation(activation),
            nn.Conv2d(48, 64, 3),             # (B, 64, 3, 20)
            get_activation(activation),
            nn.Conv2d(64, 64, 3),             # (B, 64, 1, 18)
            get_activation(activation),
        )
        self.head = pilot_head(activation, dropout_rate)

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


class PilotNetBN(nn.Module):
    """BatchNorm chuẩn hóa từng kênh trước activation. Cả hai đều giữ nguyên shape."""

    def __init__(self, activation="elu", dropout_rate=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2),    # (B, 24, 31, 98)
            nn.BatchNorm2d(24),
            get_activation(activation),
            nn.Conv2d(24, 36, 5, stride=2),   # (B, 36, 14, 47)
            nn.BatchNorm2d(36),
            get_activation(activation),
            nn.Conv2d(36, 48, 5, stride=2),   # (B, 48, 5, 22)
            nn.BatchNorm2d(48),
            get_activation(activation),
            nn.Conv2d(48, 64, 3),             # (B, 64, 3, 20)
            nn.BatchNorm2d(64),
            get_activation(activation),
            nn.Conv2d(64, 64, 3),             # (B, 64, 1, 18)
            nn.BatchNorm2d(64),
            get_activation(activation),
        )
        self.head = pilot_head(activation, dropout_rate)

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


def pilot_head(activation, dropout_rate):
    # Mỗi lần gọi tạo các lớp mới. Hai mô hình không chia sẻ trọng số.
    return nn.Sequential(
        nn.Flatten(),                         # (B, 64 * 1 * 18) = (B, 1152)
        nn.Dropout(dropout_rate),             # (B, 1152), chỉ hoạt động khi train
        nn.Linear(1152, 100),                 # (B, 100)
        get_activation(activation),
        nn.Linear(100, 50),                   # (B, 50)
        get_activation(activation),
        nn.Linear(50, 10),                    # (B, 10)
        get_activation(activation),
        nn.Linear(10, 1),                     # (B, 1)
        nn.Tanh(),                            # (B, 1)
    )
