"""Đánh giá hồi quy từng cung đường và lưu hình phục vụ báo cáo."""
import matplotlib
matplotlib.use("Agg")  # Lưu ảnh được trên Colab và máy không có màn hình.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm


def regression_metrics(y_true, y_pred, train_mean):
    # Mốc trung bình phải lấy từ Train, tuyệt đối không lấy trung bình Test.
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    error = y_pred - y_true
    mse = np.mean(error ** 2)
    mse_zero = np.mean(y_true ** 2)
    mse_mean = np.mean((y_true - train_mean) ** 2)
    reference = min(mse_zero, mse_mean)
    straight = np.abs(y_true) <= 0.05
    turn = np.abs(y_true) > 0.15
    direction = np.abs(y_true) > 0.05
    same_sign = np.sign(y_pred) == np.sign(y_true)

    # Nhóm rỗng, mẫu số 0 hoặc chuỗi hằng khiến một số chỉ số không xác định.
    corr = np.nan
    if np.ptp(y_true) > 0 and np.ptp(y_pred) > 0:
        corr = np.corrcoef(y_true, y_pred)[0, 1]
    return {
        "mse": mse, "rmse": np.sqrt(mse), "mae": np.mean(np.abs(error)),
        "mse_zero": mse_zero, "mse_mean": mse_mean,
        "skill_score": 1 - mse / reference if reference > 0 else np.nan,
        "mae_straight": np.abs(error[straight]).mean() if straight.any() else np.nan,
        "mae_turn": np.abs(error[turn]).mean() if turn.any() else np.nan,
        "sign_acc": same_sign[direction].mean() if direction.any() else np.nan,
        "corr": corr,
    }


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # Giải phóng bộ nhớ khi vẽ nhiều hình.


def plot_history(history, folder):
    epochs = np.arange(1, len(history["lr"]) + 1)
    best_epoch = np.argmin(history["val_loss"]) + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ["loss", "mae"], ["MSE", "MAE"]):
        ax.plot(epochs, history["train_" + key], ".-", label="Train")
        ax.plot(epochs, history["val_" + key], ".-", label="Val")
        ax.axvline(best_epoch, ls="--", color="gray", label="Val MSE thấp nhất")
        ax.set(xlabel="Epoch", ylabel=title)
        ax.legend()
    save_plot(fig, folder / "learning_curves.png")


def plot_regression(frames, y_true, y_pred, folder):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=10, alpha=0.35)
    ax.plot([-1, 1], [-1, 1], "r--", label="y = x")
    ax.set(xlabel="Góc thật", ylabel="Góc dự đoán", title="So sánh trên tập Test")
    ax.legend()
    save_plot(fig, folder / "scatter.png")

    # Khi số frame nhảy cóc, bắt đầu đoạn mới. Không nối qua gap hay dòng hỏng.
    cuts = np.flatnonzero(np.diff(frames) != 1) + 1
    segments = np.split(np.arange(len(frames)), cuts)
    idx = max(segments, key=len)[:300]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(frames[idx], y_true[idx], ".-", label="Thực tế")
    ax.plot(frames[idx], y_pred[idx], ".-", label="Dự đoán")
    ax.set(xlabel="Chỉ số frame trong log", ylabel="Góc lái chuẩn hóa")
    ax.legend()
    save_plot(fig, folder / "time_series.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_pred - y_true, bins=40, color="teal", edgecolor="white")
    ax.axvline(0, color="black", ls="--")
    ax.set(xlabel="Sai số (dự đoán − thực tế)", ylabel="Số frame")
    save_plot(fig, folder / "error_histogram.png")


def to_rgb(tensor):
    # Đảo chuẩn hóa để matplotlib nhận RGB trong [0, 1], kích thước H x W x C.
    return ((tensor.permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)


def plot_errors(dataset, y_true, y_pred, folder):
    errors = np.abs(y_pred - y_true)
    worst = np.argsort(-errors)[:9]
    fig, axes = plt.subplots(3, 3, figsize=(13, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst):
        x, _ = dataset[i]
        ax.imshow(to_rgb(x))
        ax.set_title(f"y_true={y_true[i]:.3f}  y_pred={y_pred[i]:.3f}  |err|={errors[i]:.3f}",
                     fontsize=9)
    save_plot(fig, folder / "worst_errors.png")


class SteeringTarget:
    """Grad-CAM gọi target trên đầu ra của từng ảnh, tức tensor có một phần tử."""

    def __init__(self, sign=1):
        self.sign = sign

    def __call__(self, output):
        # Trả scalar còn đồ thị gradient. Dùng .item() ở đây sẽ làm đứt gradient.
        return self.sign * output.reshape(())


def plot_gradcam(model, dataset, device, folder):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    model.eval()  # Giữ BN và Dropout ở chế độ đánh giá nhưng vẫn cần gradient.
    convs = [layer for layer in model.features if isinstance(layer, nn.Conv2d)]
    # Conv thứ ba còn 5 x 22 ô, thấy được chiều dọc tốt hơn Conv cuối chỉ có 1 x 18.
    indices = np.linspace(0, len(dataset) - 1, min(3, len(dataset)), dtype=int)
    images = torch.stack([dataset[i][0] for i in indices])
    inputs = images.to(device)
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 1.9 * len(indices)), squeeze=False)
    for row, i in enumerate(indices):
        axes[row, 0].imshow(to_rgb(images[row]))
        axes[row, 0].set_title(f"Frame {dataset.frames[i]}")

    # Tách hai chiều vì Grad-CAM chỉ giữ phần đóng góp dương cho target.
    with torch.enable_grad(), GradCAM(model=model, target_layers=[convs[2]]) as cam:
        for col, sign in [(1, 1), (2, -1)]:
            targets = [SteeringTarget(sign) for _ in indices]
            maps = cam(input_tensor=inputs, targets=targets)
            for row, heatmap in enumerate(maps):
                overlay = show_cam_on_image(to_rgb(images[row]), heatmap, use_rgb=True)
                axes[row, col].imshow(overlay)
                axes[row, col].set_title("Tăng góc lái" if sign == 1 else "Giảm góc lái")
    for ax in axes.flat:
        ax.axis("off")
    save_plot(fig, folder / "gradcam.png")


def evaluate(model, loader, device, train_mean, folder, use_cam):
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    predictions = []
    # Test loader phải giữ nguyên thứ tự để dự đoán khớp với số frame và ảnh.
    with torch.no_grad():
        for images, _ in tqdm(loader, desc=folder.name, leave=False):
            output = model(images.to(device, non_blocking=True))
            predictions.extend(output[:, 0].cpu().tolist())
    dataset = loader.dataset
    y_true = dataset.angles
    y_pred = np.asarray(predictions)
    metrics = regression_metrics(y_true, y_pred, train_mean)
    pd.DataFrame({"frame": dataset.frames, "path": dataset.paths, "y_true": y_true,
                  "y_pred": y_pred, "error": y_pred - y_true}).to_csv(
        folder / "predictions.csv", index=False
    )
    plot_regression(dataset.frames, y_true, y_pred, folder)
    plot_errors(dataset, y_true, y_pred, folder)
    if use_cam:
        plot_gradcam(model, dataset, device, folder)
    return metrics
