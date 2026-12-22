"""Điểm bắt đầu cho một lần huấn luyện và đánh giá."""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from src.dataset import SteeringDataset, prepare_data
from src.models import BaselineCNN, PilotNet, PilotNetBN
from src.train import make_loader, set_seed, train_model


def parse_args():
    parser = argparse.ArgumentParser(description="Dự đoán góc lái Udacity từ ảnh RGB")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--model", choices=["baseline", "pilotnet", "pilotnet_bn"],
                        default="pilotnet_bn")
    parser.add_argument("--activation", choices=["elu", "relu", "leaky_relu"], default="elu")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--balance", choices=["mild", "strong", "none"], default="mild")
    parser.add_argument("--scenario", choices=["main", "zeroshot"], default="main")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Bật AMP nếu có GPU CUDA")
    aug = parser.add_mutually_exclusive_group()
    aug.add_argument("--use_aug", dest="use_aug", action="store_true")
    aug.add_argument("--no_aug", dest="use_aug", action="store_false")
    parser.set_defaults(use_aug=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("Cần epochs, batch_size >= 1 và num_workers >= 0.")
    if not 0 <= args.dropout < 1 or not 0 < args.lr < float("inf"):
        parser.error("Cần 0 <= dropout < 1 và learning rate dương hữu hạn.")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("Seed phải thuộc [0, 2**32).")
    if args.use_aug is None:
        args.use_aug = args.model != "baseline"
    args.weight_decay = 0.0 if args.model == "baseline" else 1e-5
    if args.model == "baseline":
        args.dropout = 0.0  # Ghi đúng cấu hình thực tế vào bảng so sánh.
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and device.type == "cpu":
        print("Không có CUDA. Chuyển sang CPU float32.")
        args.amp = False
    print(f"Thiết bị: {device} | {vars(args)}")

    train, val, tests = prepare_data(args.data_dir, args.scenario, args.balance, args.seed)
    train_set = SteeringDataset(train, train=True, use_augmentation=args.use_aug)
    train_loader = make_loader(train_set, args, device, shuffle=True)
    val_loader = make_loader(SteeringDataset(val), args, device)
    # Mốc cố định sau mở rộng và cân bằng, trước biến đổi ngẫu nhiên mỗi epoch.
    train_mean = float(train["steering"].mean())

    if args.model == "baseline":
        model = BaselineCNN(args.activation)
    elif args.model == "pilotnet":
        model = PilotNet(args.activation, args.dropout)
    else:
        model = PilotNetBN(args.activation, args.dropout)
    model.to(device)

    # Mỗi lần chạy có mã riêng để không ghi đè kết quả của cấu hình trước.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_id = f"{args.scenario}_{args.model}_{stamp}"
    folder = Path("outputs") / run_id
    folder.mkdir(parents=True)
    checkpoint = Path("checkpoints") / f"{run_id}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    history = train_model(model, train_loader, val_loader, args, device, checkpoint)
    del train_loader  # Giải phóng các worker Train trước khi đánh giá.
    table = pd.DataFrame(history)
    table.index += 1  # Đánh số epoch từ 1 như trên màn hình.
    table.to_csv(folder / "history.csv", index_label="epoch")

    # Chỉ nạp thư viện vẽ ở tiến trình chính, tránh tốn RAM cho worker Windows.
    from src.evaluate import evaluate, plot_history
    plot_history(history, folder)
    rows = []
    for name, samples in tests.items():
        loader = make_loader(SteeringDataset(samples), args, device)
        metrics = evaluate(model, loader, device, train_mean, folder / name,
                           use_cam=args.model != "baseline")
        print(name, " | ".join(f"{key}={value:.5f}" for key, value in metrics.items()))
        rows.append({
            "run_id": run_id, **vars(args), "device": device.type,
            "n_train": len(train), "n_val": len(val), "train_mean": train_mean,
            "epochs_run": len(table), "best_epoch": table.val_loss.idxmin(),
            "best_val_loss": table.val_loss.min(), "test_set": name,
            "n_test": len(samples), **metrics,
        })

    # Một dòng cho mỗi đường Test, cùng run_id nếu thuộc cùng lần huấn luyện.
    summary = Path("outputs/summary.csv")
    pd.DataFrame(rows).to_csv(summary, mode="a", header=not summary.exists(),
                              index=False, na_rep="NaN")
    print(f"Đã lưu: {checkpoint}, {folder} và {summary}")


if __name__ == "__main__":
    # Cần thiết khi Windows tạo tiến trình con cho DataLoader.
    main()
