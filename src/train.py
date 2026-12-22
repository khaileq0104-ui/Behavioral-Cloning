"""Huấn luyện, theo dõi Val và phục hồi trọng số ở epoch tốt nhất."""
import math
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)  # Tránh để mỗi worker tạo thêm quá nhiều luồng.


def seed_worker(worker_id):
    # DataLoader đã đặt seed riêng cho torch theo worker_id.
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    cv2.setNumThreads(1)


def make_loader(dataset, args, device, shuffle=False):
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, worker_init_fn=seed_worker,
        generator=generator, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0 and shuffle),
    )


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    # Val không nhận optimizer. eval() tắt Dropout và dùng thống kê BN đã học.
    training = optimizer is not None
    model.train(training)
    amp = training and scaler.is_enabled()
    total_mse = total_mae = 0.0

    with torch.set_grad_enabled(training):
        for images, angles in tqdm(loader, desc="Train" if training else "Val", leave=False):
            images = images.to(device, non_blocking=True)
            angles = angles.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)  # Xóa gradient batch cũ.

            # Chỉ forward dùng AMP. Tính MSE bằng float32 để hạn chế tràn số.
            with torch.autocast(device_type=device.type, enabled=amp):
                predictions = model(images)
            predictions = predictions.float()
            loss = criterion(predictions, angles)

            if training:
                # Khi AMP tắt, scaler thực hiện backward và step thông thường.
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            # Batch cuối có thể ngắn. Phải cộng theo số mẫu thay vì số batch.
            total_mse += loss.item() * len(images)
            total_mae += (predictions.detach() - angles).abs().sum().item()

    n = len(loader.dataset)
    return total_mse / n, total_mae / n


def train_model(model, train_loader, val_loader, args, device, checkpoint):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    history = {"train_loss": [], "val_loss": [], "train_mae": [], "val_mae": [], "lr": []}
    best_loss = math.inf
    bad_epochs = 0
    patience = 6

    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]  # LR thực sự dùng trong epoch này.
        train_loss, train_mae = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_mae = run_epoch(model, val_loader, criterion, device)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise FloatingPointError("Loss không hữu hạn. Kiểm tra dữ liệu và learning rate.")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["lr"].append(lr)
        print(f"Epoch {epoch}/{args.epochs} | LR {lr:g} | "
              f"MSE train/val {train_loss:.6f}/{val_loss:.6f} | "
              f"MAE train/val {train_mae:.6f}/{val_mae:.6f}")
        scheduler.step(val_loss)  # Điều chỉnh LR của epoch kế tiếp.

        # Early stopping dựa duy nhất vào Val. Test không tham gia chọn epoch.
        if val_loss < best_loss:
            best_loss = val_loss
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_loss": val_loss, "config": vars(args)}, checkpoint)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Dừng sớm sau {patience} epoch không cải thiện.")
                break

    # Chỉ đọc checkpoint vừa tự huấn luyện trong lần chạy hiện tại.
    best = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    model.eval()
    print(f"Nạp lại epoch {best['epoch']} có Val MSE = {best_loss:.6f}.")
    return history
