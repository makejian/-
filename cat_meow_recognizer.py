import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from torchlibrosa.stft import LogmelFilterBank, Spectrogram

    TORCHLIBROSA_AVAILABLE = True
except Exception:
    TORCHLIBROSA_AVAILABLE = False


PET_MODEL_PATHS: Dict[str, Path] = {
    "cat": Path("models/cat_meow_panns.pt"),
}

PANN_SAMPLE_RATE = 32000
PANN_BACKBONE = "panns"
PANN_WEIGHTS_PATH = Path("models/panns/Cnn14_DecisionLevelAtt_mAP0.425.pth")
NEGATIVE_LABELS = {"background", "noise", "unknown", "other", "非目标", "非猫"}

DEFAULT_MODEL_PATH = Path("models/cat_meow_panns.pt")


@dataclass
class AudioSample:
    path: Path
    label: str


def collect_audio_samples(data_dir: Path) -> Tuple[List[AudioSample], List[str]]:
    samples: List[AudioSample] = []
    labels: List[str] = []

    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir():
            wav_files = list(class_dir.glob("*.wav"))
            if wav_files:
                label = class_dir.name
                labels.append(label)
                for audio_file in wav_files:
                    samples.append(AudioSample(audio_file, label))
            else:
                for sub_dir in sorted(class_dir.iterdir()):
                    if sub_dir.is_dir():
                        sub_wavs = list(sub_dir.glob("*.wav"))
                        if sub_wavs:
                            label = sub_dir.name
                            labels.append(label)
                            for audio_file in sub_wavs:
                                samples.append(AudioSample(audio_file, label))

    return samples, labels


class EmbeddingDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class PannsConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: Tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)

        _, _, h, w = x.shape
        kh = max(1, min(pool_size[0], h))
        kw = max(1, min(pool_size[1], w))
        x = nn.functional.avg_pool2d(x, kernel_size=(kh, kw))
        return x


class PannsCnn14(nn.Module):
    def __init__(self, sample_rate: int = 32000):
        super().__init__()
        if not TORCHLIBROSA_AVAILABLE:
            raise RuntimeError("缺少依赖 torchlibrosa，请先安装 torchlibrosa")

        self.spectrogram = Spectrogram(
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel = LogmelFilterBank(
            sr=sample_rate,
            n_fft=1024,
            n_mels=64,
            fmin=50,
            fmax=14000,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )
        self.bn0 = nn.BatchNorm2d(64)

        self.conv_block1 = PannsConvBlock(1, 64)
        self.conv_block2 = PannsConvBlock(64, 128)
        self.conv_block3 = PannsConvBlock(128, 256)
        self.conv_block4 = PannsConvBlock(256, 512)
        self.conv_block5 = PannsConvBlock(512, 1024)
        self.conv_block6 = PannsConvBlock(1024, 2048)

        self.fc1 = nn.Linear(2048, 2048)
        self.dropout = nn.Dropout(0.5)

    def forward(self, input_waveform: torch.Tensor) -> torch.Tensor:
        x = self.spectrogram(input_waveform)
        x = self.logmel(x)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2))
        x = self.conv_block2(x, pool_size=(2, 2))
        x = self.conv_block3(x, pool_size=(2, 2))
        x = self.conv_block4(x, pool_size=(2, 2))
        x = self.conv_block5(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))

        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = self.dropout(torch.relu(self.fc1(x)))
        return x


def load_audio_mono(audio_path: Path, sr: int) -> np.ndarray:
    y, _ = librosa.load(audio_path.as_posix(), sr=sr, mono=True)
    if len(y) == 0:
        raise ValueError(f"空音频文件: {audio_path}")
    y = librosa.util.normalize(y)
    return y.astype(np.float32)


def random_crop_or_pad(y: np.ndarray, sr: int, seconds: float = 2.0) -> np.ndarray:
    target_len = int(sr * seconds)
    if len(y) > target_len:
        start = np.random.randint(0, len(y) - target_len + 1)
        return y[start : start + target_len]
    if len(y) < target_len:
        return y
    return y


def center_crop_or_pad(y: np.ndarray, sr: int, seconds: float = 2.0) -> np.ndarray:
    target_len = int(sr * seconds)
    if len(y) > target_len:
        start = max(0, (len(y) - target_len) // 2)
        return y[start : start + target_len]
    if len(y) < target_len:
        return y
    return y


def augment_waveform(
    y: np.ndarray,
    sr: int,
    seconds: float = 2.0,
) -> np.ndarray:
    y = y.copy()
    y = random_crop_or_pad(y, sr=sr, seconds=seconds)

    gain = np.random.uniform(0.7, 1.3)
    y = y * gain

    noise_scale = np.random.uniform(0.0003, 0.002)
    noise = np.random.randn(len(y)).astype(np.float32) * noise_scale
    y = y + noise

    y = librosa.util.normalize(y)
    return y.astype(np.float32)


def load_panns_model(device: torch.device, weights_path: Path | None = None):
    if not TORCHLIBROSA_AVAILABLE:
        raise RuntimeError("缺少依赖 torchlibrosa，请先安装 torchlibrosa")

    weights_path = weights_path or PANN_WEIGHTS_PATH
    if not weights_path.exists():
        raise RuntimeError(
            "未找到 PANNs 权重文件，请先下载到指定路径："
            f"{weights_path}。可通过 --panns-weights 指定其它路径。"
        )

    model = PannsCnn14(sample_rate=PANN_SAMPLE_RATE)

    state = torch.load(weights_path, map_location="cpu")
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state_dict, strict=False)

    model = model.to(device)
    model.eval()
    return model


def extract_panns_embedding(
    model: nn.Module,
    audio_path: Path,
    device: torch.device,
    sr: int = PANN_SAMPLE_RATE,
    waveform: np.ndarray | None = None,
) -> np.ndarray:
    if waveform is None:
        y = load_audio_mono(audio_path, sr=sr)
    else:
        y = waveform

    waveform_tensor = torch.from_numpy(y).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(waveform_tensor)

    if isinstance(output, (tuple, list)):
        output = output[0]

    if output.dim() == 3:
        output = output.mean(dim=1)

    embedding = output.squeeze(0).detach().cpu().numpy()
    return embedding.astype(np.float32)


def load_dataset_embeddings(
    data_dir: Path,
    panns_weights: Path | None = None,
    augment: bool = False,
    label_to_idx: dict[str, int] | None = None,
    augment_seconds: float = 2.0,
    no_process: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not data_dir.exists():
        raise ValueError(f"数据目录不存在: {data_dir}")

    samples, labels = collect_audio_samples(data_dir)

    if not samples:
        raise ValueError("未找到数据集。请按 data/<label>/*.wav 或 data/<pet>/<label>/*.wav 的结构准备数据。")

    if label_to_idx is None:
        label_to_idx = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    else:
        missing = sorted(set(labels) - set(label_to_idx))
        if missing:
            raise ValueError(f"测试集包含未知类别: {', '.join(missing)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panns_model = load_panns_model(device, weights_path=panns_weights)

    X = []
    y = []
    for sample in samples:
        raw = load_audio_mono(sample.path, sr=PANN_SAMPLE_RATE)
        if no_process:
            pass
        elif augment:
            raw = augment_waveform(raw, sr=PANN_SAMPLE_RATE, seconds=augment_seconds)
        else:
            raw = center_crop_or_pad(raw, sr=PANN_SAMPLE_RATE, seconds=augment_seconds)

        feat = extract_panns_embedding(panns_model, sample.path, device, waveform=raw)
        X.append(feat)
        y.append(label_to_idx[sample.label])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    idx_to_label = [label for label, _ in sorted(label_to_idx.items(), key=lambda x: x[1])]

    return X, y, idx_to_label


def resolve_model_path(
    model_path: Path | None,
    pet_type: str,
) -> Path:
    if model_path is not None:
        return model_path
    if pet_type not in PET_MODEL_PATHS:
        return DEFAULT_MODEL_PATH
    return PET_MODEL_PATHS[pet_type]


def split_indices(y: np.ndarray, test_ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    classes = np.unique(y)

    train_indices: List[int] = []
    test_indices: List[int] = []

    for c in classes:
        cls_idx = np.where(y == c)[0]
        rng.shuffle(cls_idx)
        n_cls = len(cls_idx)

        n_test = max(1, int(np.ceil(n_cls * test_ratio))) if n_cls > 1 else 0
        n_test = min(n_test, n_cls - 1) if n_cls > 1 else 0

        if n_test > 0:
            test_indices.extend(cls_idx[:n_test].tolist())
            train_indices.extend(cls_idx[n_test:].tolist())
        else:
            train_indices.extend(cls_idx.tolist())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return np.array(train_indices), np.array(test_indices)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def evaluate_detailed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    labels: List[str],
) -> Dict[str, object]:
    model.eval()
    n_classes = len(labels)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1)

            y_true = yb.cpu().numpy()
            y_pred = preds.cpu().numpy()

            for t, p in zip(y_true, y_pred):
                cm[int(t), int(p)] += 1

    per_class = []
    precisions = []
    recalls = []
    f1s = []

    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(cm[i, :].sum()),
            }
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
    }

    return {
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro_avg": macro,
    }


def print_detailed_metrics(metrics: Dict[str, object]):
    cm = np.array(metrics["confusion_matrix"], dtype=np.int64)
    per_class = metrics["per_class"]
    macro = metrics["macro_avg"]

    print("Confusion Matrix (row=true, col=pred):")
    for row in cm:
        print("  " + " ".join(f"{int(v):4d}" for v in row))

    print("Precision/Recall/F1 per class:")
    for item in per_class:
        print(
            f"  - {item['label']}: "
            f"precision={item['precision']:.4f}, "
            f"recall={item['recall']:.4f}, "
            f"f1={item['f1']:.4f}, "
            f"support={item['support']}"
        )

    print(
        "Macro avg: "
        f"precision={macro['precision']:.4f}, "
        f"recall={macro['recall']:.4f}, "
        f"f1={macro['f1']:.4f}"
    )


def train_model_panns(
    data_dir: Path,
    model_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    panns_weights: Path | None = None,
    augment: bool = False,
    test_data_dir: Path | None = None,
    augment_seconds: float = 2.0,
    early_stop_patience: int = 0,
    early_stop_delta: float = 0.0,
):
    X, y, labels = load_dataset_embeddings(
        data_dir,
        panns_weights=panns_weights,
        augment=augment,
        augment_seconds=augment_seconds,
    )

    if test_data_dir is not None:
        label_to_idx = {label: idx for idx, label in enumerate(labels)}
        X_test, y_test, _ = load_dataset_embeddings(
            test_data_dir,
            panns_weights=panns_weights,
            augment=False,
            label_to_idx=label_to_idx,
            augment_seconds=augment_seconds,
            no_process=True,
        )
        X_train, y_train = X, y
    else:
        train_idx, test_idx = split_indices(y, test_size, random_state)
        X_train, y_train = X[train_idx], y[train_idx]
        if len(test_idx) > 0:
            X_test, y_test = X[test_idx], y[test_idx]
        else:
            X_test, y_test = X_train, y_train

    train_loader = DataLoader(EmbeddingDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(EmbeddingDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = nn.Sequential(
        nn.Linear(X.shape[1], 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, len(labels)),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)

    history = []
    best_val_acc = -1.0
    best_epoch = -1
    best_state_dict = None
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        classifier.train()
        running_loss = 0.0
        running_total = 0
        running_correct = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = classifier(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            running_correct += (preds == yb).sum().item()
            running_total += xb.size(0)

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_loss, val_acc = evaluate(classifier, test_loader, device)

        if val_acc > best_val_acc + early_stop_delta:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(metrics)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        if early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
            print(f"验证集连续 {early_stop_patience} 轮未提升（delta={early_stop_delta:.4f}），提前停止训练。")
            break

    final_state_dict = best_state_dict if best_state_dict is not None else classifier.state_dict()

    package = {
        "state_dict": final_state_dict,
        "labels": labels,
        "meta": {
            "sample_rate": PANN_SAMPLE_RATE,
            "backbone": PANN_BACKBONE,
            "embedding_dim": int(X.shape[1]),
        },
        "backbone": "panns",
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(package, model_path)

    classifier.load_state_dict(final_state_dict)
    detailed_metrics = evaluate_detailed(classifier, test_loader, device, labels)

    report_path = model_path.with_suffix(".report.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "history": history,
                "best": {
                    "epoch": best_epoch,
                    "val_acc": best_val_acc,
                },
                "detailed_metrics": detailed_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"最佳模型已保存: {model_path}（best_epoch={best_epoch}, best_val_acc={best_val_acc:.4f}）")
    print(f"训练报告已保存: {report_path}")
    print_detailed_metrics(detailed_metrics)


def load_model(model_path: Path, device: torch.device) -> Tuple[nn.Module, List[str], Dict[str, object]]:
    package = torch.load(model_path, map_location=device)
    labels: List[str] = package["labels"]
    backbone = package.get("backbone", "panns")

    if backbone != "panns":
        raise RuntimeError("当前版本仅支持 PANNs 模型，请使用 panns 重新训练并推理。")

    embedding_dim = int(package.get("meta", {}).get("embedding_dim", 1024))
    state_dict = package.get("state_dict", {})
    if "6.weight" in state_dict:
        model = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, len(labels)),
        ).to(device)
    else:
        model = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, len(labels)),
        ).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    return model, labels, package


def infer_audio_file(
    model_path: Path,
    audio_path: Path,
    reject_threshold: float = 0.65,
    margin_threshold: float = 0.15,
    negative_labels: set[str] | None = None,
    segment_seconds: float = 2,
    hop_seconds: float = 0.75,
    segment_min_prob: float = 0.45,
    detect_cat_ratio_threshold: float = 0.30,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels, _ = load_model(model_path, device)

    panns_model = load_panns_model(device)

    y = load_audio_mono(audio_path, sr=PANN_SAMPLE_RATE)
    seg_len = max(1, int(PANN_SAMPLE_RATE * segment_seconds))
    hop_len = max(1, int(PANN_SAMPLE_RATE * hop_seconds))

    segments: List[np.ndarray] = []
    if len(y) <= seg_len:
        segments.append(center_crop_or_pad(y, sr=PANN_SAMPLE_RATE, seconds=segment_seconds))
    else:
        for start in range(0, len(y) - seg_len + 1, hop_len):
            segments.append(y[start : start + seg_len])
        if (len(y) - seg_len) % hop_len != 0:
            segments.append(y[-seg_len:])

    negative_labels = {label for label in (negative_labels or set())}

    kept_probs: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    cat_probs: List[np.ndarray] = []
    cat_like_segments = 0

    with torch.no_grad():
        for seg in segments:
            feat = extract_panns_embedding(panns_model, audio_path, device, waveform=seg)
            x = torch.from_numpy(feat).unsqueeze(0).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0].astype(np.float32)
            all_probs.append(probs)

            seg_pred_idx = int(np.argmax(probs))
            seg_pred_label = labels[seg_pred_idx]
            seg_max_prob = float(probs[seg_pred_idx])

            if seg_max_prob >= segment_min_prob:
                kept_probs.append(probs)

            if seg_pred_label not in negative_labels and seg_max_prob >= segment_min_prob:
                cat_like_segments += 1
                cat_probs.append(probs)

    segments_total = len(all_probs)
    cat_like_ratio = (cat_like_segments / segments_total) if segments_total > 0 else 0.0
    cat_detected = cat_like_ratio >= detect_cat_ratio_threshold and len(cat_probs) > 0

    if cat_detected:
        used_probs = cat_probs
    else:
        used_probs = kept_probs if kept_probs else all_probs

    probs = np.mean(np.stack(used_probs, axis=0), axis=0)

    cat_class_indices = [idx for idx, label in enumerate(labels) if label not in negative_labels]
    ranking_probs = probs.copy()
    if cat_class_indices:
        for idx, _ in enumerate(labels):
            if idx not in cat_class_indices:
                ranking_probs[idx] = -1.0

    pred_idx = int(np.argmax(ranking_probs))
    sorted_indices = np.argsort(ranking_probs)[::-1]
    top_indices = [idx for idx in sorted_indices if ranking_probs[idx] >= 0][:3]
    if not top_indices:
        top_indices = sorted_indices[:3]
    top3 = [{"label": labels[idx], "prob": float(probs[idx])} for idx in top_indices]

    max_prob = float(probs[top_indices[0]]) if top_indices else 0.0
    second_prob = float(probs[top_indices[1]]) if len(top_indices) > 1 else 0.0
    margin = max_prob - second_prob

    pred_label = labels[pred_idx]
    rejected = max_prob < reject_threshold or margin < margin_threshold

    if not cat_detected:
        final_pred = "未检测到猫叫"
    elif rejected:
        final_pred = "已检测到猫叫（类别待确认）"
    else:
        final_pred = pred_label

    return {
        "pred": final_pred,
        "top3": top3,
        "rejected": rejected,
        "cat_detected": cat_detected,
        "cat_like_ratio": cat_like_ratio,
        "max_prob": max_prob,
        "margin": margin,
        "segments_total": segments_total,
        "segments_kept": len(kept_probs),
        "cat_like_segments": cat_like_segments,
    }


def predict_audio(model_path: Path, audio_path: Path):
    result = infer_audio_file(model_path, audio_path, negative_labels=NEGATIVE_LABELS)
    print(f"预测结果: {result['pred']}")
    print("最可能的含义 Top-3:")
    for item in result["top3"]:
        print(f"  - {item['label']}: {item['prob']:.4f}")


def predict_batch(model_path: Path, audio_dir: Path, out_csv: Path):
    if not audio_dir.exists() or not audio_dir.is_dir():
        raise ValueError(f"音频目录不存在或不是目录: {audio_dir}")

    audio_files = sorted(audio_dir.rglob("*.wav"))
    if not audio_files:
        print(f"未在目录中找到 wav 文件: {audio_dir}")
        return

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "file_path",
                "pred",
                "rejected",
                "max_prob",
                "margin",
                "top1_label",
                "top1_prob",
                "top2_label",
                "top2_prob",
                "top3_label",
                "top3_prob",
            ]
        )

        for audio_file in audio_files:
            result = infer_audio_file(model_path, audio_file, negative_labels=NEGATIVE_LABELS)
            top3 = result.get("top3", [])

            def _top_item(idx: int):
                if idx < len(top3):
                    return top3[idx].get("label", ""), float(top3[idx].get("prob", 0.0))
                return "", 0.0

            t1_label, t1_prob = _top_item(0)
            t2_label, t2_prob = _top_item(1)
            t3_label, t3_prob = _top_item(2)

            writer.writerow(
                [
                    str(audio_file),
                    result.get("pred", ""),
                    bool(result.get("rejected", False)),
                    float(result.get("max_prob", 0.0)),
                    float(result.get("margin", 0.0)),
                    t1_label,
                    t1_prob,
                    t2_label,
                    t2_prob,
                    t3_label,
                    t3_prob,
                ]
            )

    print(f"批量预测完成，共处理 {len(audio_files)} 个文件")
    print(f"结果已导出: {out_csv}")


def build_parser():
    parser = argparse.ArgumentParser(description="宠物叫声音频识别（PANNs）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="训练模型（PANNs embedding + MLP）")
    train_parser.add_argument("--data-dir", type=Path, default=Path("data"), help="数据集目录")
    train_parser.add_argument("--model-path", type=Path, default=None, help="模型保存路径（默认自动分配）")
    train_parser.add_argument("--pet-type", type=str, choices=["cat"], default="cat", help="宠物类型")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例（未提供独立测试集时生效）")
    train_parser.add_argument("--test-data-dir", type=Path, default=None, help="独立测试集目录（提供后不再拆分训练集）")
    train_parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    train_parser.add_argument("--batch-size", type=int, default=32, help="批大小")
    train_parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    train_parser.add_argument(
        "--panns-weights",
        type=Path,
        default=PANN_WEIGHTS_PATH,
        help="PANNs 权重文件路径（离线）",
    )
    train_parser.add_argument("--augment", action="store_true", help="训练时启用数据增强")
    train_parser.add_argument("--augment-seconds", type=float, default=2.0, help="增强：裁剪/补零时长（秒）")
    train_parser.add_argument("--early-stop-patience", type=int, default=0, help="早停耐心值（0 表示关闭）")
    train_parser.add_argument("--early-stop-delta", type=float, default=0.0, help="早停最小提升阈值")

    predict_parser = subparsers.add_parser("predict", help="预测单个音频")
    predict_parser.add_argument("--model-path", type=Path, default=None, help="模型路径")
    predict_parser.add_argument("--pet-type", type=str, choices=["cat"], default="cat", help="宠物类型")
    predict_parser.add_argument("--audio-path", type=Path, required=True, help="待预测音频路径（wav）")

    batch_parser = subparsers.add_parser("predict-batch", help="批量预测目录中的 wav，并导出 CSV")
    batch_parser.add_argument("--model-path", type=Path, default=None, help="模型路径")
    batch_parser.add_argument("--pet-type", type=str, choices=["cat"], default="cat", help="宠物类型")
    batch_parser.add_argument("--audio-dir", type=Path, required=True, help="待预测音频目录")
    batch_parser.add_argument("--out-csv", type=Path, default=Path("outputs/predict_batch.csv"), help="CSV 输出路径")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        train_model_panns(
            data_dir=args.data_dir,
            model_path=resolve_model_path(args.model_path, args.pet_type),
            test_size=args.test_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            panns_weights=args.panns_weights,
            augment=args.augment,
            test_data_dir=args.test_data_dir,
            augment_seconds=args.augment_seconds,
            early_stop_patience=args.early_stop_patience,
            early_stop_delta=args.early_stop_delta,
        )
    elif args.command == "predict":
        predict_audio(
            model_path=resolve_model_path(args.model_path, args.pet_type),
            audio_path=args.audio_path,
        )
    elif args.command == "predict-batch":
        predict_batch(
            model_path=resolve_model_path(args.model_path, args.pet_type),
            audio_dir=args.audio_dir,
            out_csv=args.out_csv,
        )


if __name__ == "__main__":
    main()
