"""Đọc log, chia theo thời gian, tạo mẫu camera và biến đổi từng ảnh."""
import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

BLOCK = 150
GAP = 15
NUM_BINS = 25
BALANCE_CAP = {"mild": 3.0, "strong": 1.4}
ROADS = {"lake": "self_driving_car_dataset_make",
         "jungle": "self_driving_car_dataset_jungle"}
CAMERAS = {"center": 0.0, "left": 0.2, "right": -0.2}


def read_image(path):
    # Đọc qua NumPy để hỗ trợ cả tên thư mục có dấu trên Windows.
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError("Tệp ảnh rỗng")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None or img.shape[0] <= 85:
        raise ValueError("Ảnh hỏng hoặc quá thấp để cắt ROI")
    return img


def read_log(data_dir, road):
    folder = Path(data_dir) / ROADS[road]
    rows = []
    skipped = 0
    with (folder / "driving_log.csv").open(encoding="utf-8-sig", newline="") as f:
        # Dùng bốn cột đầu. Log có hoặc không có tiêu đề đều đọc được.
        reader = csv.reader(f, skipinitialspace=True)
        for frame, row in enumerate(tqdm(reader, desc=f"Kiểm tra {road}")):
            if frame == 0 and row and row[0].strip().lower() == "center":
                continue
            try:
                steering = float(row[3])
                if not math.isfinite(steering) or abs(steering) > 1:
                    raise ValueError("Góc ngoài miền chuẩn hóa")
                record = {"road": road, "frame": frame, "steering": steering}
                for i, camera in enumerate(CAMERAS):
                    # Bỏ đường dẫn tuyệt đối cũ kiểu C:\... hoặc /home/...
                    filename = Path(row[i].strip().replace("\\", "/")).name
                    path = folder / "IMG" / filename
                    read_image(path)  # Kiểm tra cả khả năng giải mã, không giữ ảnh trong RAM.
                    record[camera] = str(path)
            except (IndexError, ValueError, OSError, cv2.error):
                skipped += 1
                continue
            rows.append(record)
    print(f"{road}: {len(rows)} frame hợp lệ, bỏ {skipped} dòng lỗi.")
    if not rows:
        raise ValueError(f"Không có dữ liệu hợp lệ trong {folder}. Kiểm tra log và IMG/.")
    return pd.DataFrame(rows)


def split_blocks(df, seed=42):
    """Gán tập cho từng khối rồi quay về thứ tự thời gian để cắt vùng đệm."""
    n = math.ceil(len(df) / BLOCK)  # Giữ cả khối cuối chưa đủ 150 frame.
    if n < 3:
        raise ValueError("Mỗi đường cần ít nhất 3 khối để chia Train, Val, Test.")
    order = np.random.default_rng(seed).permutation(n)
    n_train = min(round(0.70 * n), n - 2)
    n_val = (n - n_train) // 2
    # Nếu khối đuôi quá ngắn, GAP có thể xóa sạch tập chỉ có một khối.
    if len(df) % BLOCK in range(1, GAP + 1):
        if n == 3:
            raise ValueError("Khối thứ ba quá ngắn. Cần ít nhất 316 frame hợp lệ.")
        tail = int(np.flatnonzero(order == n - 1)[0])
        order[0], order[tail] = order[tail], order[0]

    labels = np.full(n, "test", dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train:n_train + n_val]] = "val"
    # labels[i] mô tả khối thứ i trong log gốc, không phải thứ tự xáo trộn.
    split = np.repeat(labels, BLOCK)[:len(df)]
    for i in range(1, n):
        if labels[i - 1] != labels[i]:
            boundary = i * BLOCK
            split[boundary - GAP:boundary + GAP] = "gap"
    print(f"{df.road.iloc[0]}: {pd.Series(split).value_counts().to_dict()}")
    return {name: df.loc[split == name].copy() for name in ("train", "val", "test")}


def camera_samples(df, train=False):
    # Chỉ mở rộng sau khi chia. Mọi góc nhìn của một frame cùng thuộc một tập.
    parts = []
    cameras = CAMERAS if train else {"center": 0.0}
    for camera, offset in cameras.items():
        part = df[["road", "frame"]].copy()
        part["path"] = df[camera]
        part["steering"] = (df["steering"] + offset).clip(-1, 1)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def balance_train(samples, balance="mild", seed=42):
    if balance == "none":
        return samples
    cap = math.ceil(BALANCE_CAP[balance] * len(samples) / NUM_BINS)
    edges = np.linspace(-1, 1, NUM_BINS + 1)
    # 24 mốc trong tạo 25 bin, kể cả y = -1 và y = +1.
    bins = np.digitize(samples["steering"], edges[1:-1])
    rng = np.random.default_rng(seed)
    keep = []
    for i in range(NUM_BINS):
        indices = np.flatnonzero(bins == i)
        if len(indices) > cap:
            indices = rng.choice(indices, size=cap, replace=False)
        keep.extend(indices)
    return samples.iloc[sorted(keep)].reset_index(drop=True)


def prepare_data(data_dir, scenario, balance, seed):
    train_parts, val_parts, tests = [], [], {}
    for road in ROADS:
        df = read_log(data_dir, road)
        if scenario == "zeroshot" and road == "jungle":
            # Toàn bộ jungle hợp lệ chỉ để kiểm tra, không chia và không cắt gap.
            tests["test_jungle"] = camera_samples(df)
            continue
        parts = split_blocks(df, seed)
        train_parts.append(camera_samples(parts["train"], train=True))
        val_parts.append(camera_samples(parts["val"]))
        if scenario == "main":
            tests[f"test_{road}"] = camera_samples(parts["test"])
    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True)
    train = balance_train(train, balance, seed)
    print(f"Sau xử lý: {len(train)} mẫu Train, {len(val)} mẫu Val.")
    return train, val, tests


def augment(img, steering):
    # Ảnh đang ở dạng BGR, 66 x 200. Mỗi lần đọc có thể tạo biến thể khác.
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.float32) * random.uniform(0.8, 1.2)
    hsv[:, :, 2] = np.clip(brightness, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    tx = random.randint(-30, 30)
    matrix = np.float32([[1, 0, tx], [0, 1, 0]])
    img = cv2.warpAffine(img, matrix, (200, 66), borderMode=cv2.BORDER_REPLICATE)
    return img, float(np.clip(steering + 0.002 * tx, -1, 1))


class SteeringDataset(Dataset):
    def __init__(self, samples, train=False, use_augmentation=False):
        self.paths = samples["path"].tolist()
        self.angles = samples["steering"].to_numpy()
        self.frames = samples["frame"].to_numpy()
        self.use_augmentation = train and use_augmentation

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = read_image(self.paths[index])
        steering = self.angles[index]
        img = img[60:-25, :, :]  # Bỏ trời và nắp capo.
        img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)
        if self.use_augmentation:
            img, steering = augment(img, steering)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        x = (x - 0.5) / 0.5  # mean = std = 0.5 cho cả 3 kênh.
        # Nhãn (1,) tạo batch (B, 1), khớp chính xác đầu ra kể cả B = 1.
        return x, torch.tensor([steering], dtype=torch.float32)
