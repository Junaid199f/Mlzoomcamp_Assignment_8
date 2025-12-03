import os
import random
import statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from torchvision import datasets, transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
    from PIL import Image

# Reproducibility setup
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class HairClassifierCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # After conv + pool: input (3, 200, 200) -> (32, 99, 99)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 99 * 99, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),  # logits for binary classification
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def _get_transforms(augment: bool):
    """
    Returns train and test transforms using torchvision if available; otherwise a minimal fallback.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if HAS_TORCHVISION:
        base = [
            transforms.Resize((200, 200)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
        if augment:
            train_t = transforms.Compose(
                [
                    transforms.RandomRotation(50),
                    transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
        else:
            train_t = transforms.Compose(base)
        test_t = transforms.Compose(base)
        return train_t, test_t

    # Minimal replacements for torchvision transforms
    class Compose:
        def __init__(self, ops):
            self.ops = ops

        def __call__(self, img):
            for op in self.ops:
                img = op(img)
            return img

    class Resize:
        def __init__(self, size):
            self.size = size
            self.resample = getattr(Image, "Resampling", Image).BILINEAR

        def __call__(self, img):
            return img.resize(self.size, self.resample)

    class ToTensor:
        def __call__(self, img):
            arr = np.array(img).astype(np.float32) / 255.0
            if arr.ndim == 2:  # grayscale to 3-channel
                arr = np.repeat(arr[..., None], 3, axis=2)
            return torch.from_numpy(arr).permute(2, 0, 1)

    class Normalize:
        def __init__(self, mean_vals, std_vals):
            self.mean = torch.tensor(mean_vals)[:, None, None]
            self.std = torch.tensor(std_vals)[:, None, None]

        def __call__(self, tensor):
            return (tensor - self.mean) / self.std

    class RandomHorizontalFlip:
        def __init__(self, p=0.5):
            self.p = p

        def __call__(self, img):
            if random.random() < self.p:
                return img.transpose(Image.FLIP_LEFT_RIGHT)
            return img

    class RandomRotation:
        def __init__(self, degrees):
            self.degrees = degrees
            self.resample = getattr(Image, "Resampling", Image).BILINEAR

        def __call__(self, img):
            angle = random.uniform(-self.degrees, self.degrees)
            return img.rotate(angle, resample=self.resample)

    class RandomResizedCrop:
        def __init__(self, size, scale=(0.08, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)):
            self.size = size
            self.scale = scale
            self.ratio = ratio
            self.resample = getattr(Image, "Resampling", Image).BILINEAR

        def __call__(self, img):
            width, height = img.size
            area = width * height

            for _ in range(10):
                target_area = random.uniform(self.scale[0], self.scale[1]) * area
                log_ratio = (np.log(self.ratio[0]), np.log(self.ratio[1]))
                aspect_ratio = np.exp(random.uniform(*log_ratio))

                new_w = int(round((target_area * aspect_ratio) ** 0.5))
                new_h = int(round((target_area / aspect_ratio) ** 0.5))

                if new_w <= width and new_h <= height:
                    x1 = random.randint(0, width - new_w)
                    y1 = random.randint(0, height - new_h)
                    img = img.crop((x1, y1, x1 + new_w, y1 + new_h))
                    return img.resize((self.size, self.size), resample=self.resample)

            # Fallback to center crop then resize
            min_side = min(width, height)
            x1 = (width - min_side) // 2
            y1 = (height - min_side) // 2
            img = img.crop((x1, y1, x1 + min_side, y1 + min_side))
            return img.resize((self.size, self.size), resample=self.resample)

    base = Compose([Resize((200, 200)), ToTensor(), Normalize(mean, std)])
    if augment:
        train_t = Compose(
            [
                RandomRotation(50),
                RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
                RandomHorizontalFlip(),
                ToTensor(),
                Normalize(mean, std),
            ]
        )
    else:
        train_t = base
    test_t = base
    return train_t, test_t


class SimpleImageFolder(Dataset):
    """Lightweight ImageFolder alternative when torchvision is unavailable."""

    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.samples = []
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
        for cls in self.classes:
            for path in (self.root / cls).glob("*"):
                if path.suffix.lower() in image_exts:
                    self.samples.append((path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target


def get_dataloaders(
    data_dir: Path, train_transform, test_transform, batch_size: int = 20
):
    train_path = data_dir / "train"
    test_path = data_dir / "test"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Expected train/test folders inside {data_dir}, found train: {train_path.exists()}, test: {test_path.exists()}"
        )

    if HAS_TORCHVISION:
        train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
        test_dataset = datasets.ImageFolder(test_path, transform=test_transform)
    else:
        train_dataset = SimpleImageFolder(train_path, transform=train_transform)
        test_dataset = SimpleImageFolder(test_path, transform=test_transform)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, train_dataset.classes


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predicted = (torch.sigmoid(outputs) > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)

        predicted = (torch.sigmoid(outputs) > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def run_training_phase(
    model,
    optimizer,
    criterion,
    train_loader,
    test_loader,
    num_epochs,
    device,
    start_epoch=0,
    history=None,
):
    if history is None:
        history = {"acc": [], "loss": [], "val_acc": [], "val_loss": []}

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate_one_epoch(model, test_loader, criterion, device)

        history["loss"].append(train_loss)
        history["acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {start_epoch + epoch + 1:02d} | "
            f"Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}"
        )

    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"

    batch_size = 20
    base_epochs = 10
    aug_epochs = 10

    train_transform_base, test_transform = _get_transforms(augment=False)
    train_loader, test_loader, classes = get_dataloaders(
        data_dir, train_transform_base, test_transform, batch_size=batch_size
    )
    print(f"Classes: {classes}")

    model = HairClassifierCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")

    # Phase 1: baseline training
    history = run_training_phase(
        model,
        optimizer,
        criterion,
        train_loader,
        test_loader,
        num_epochs=base_epochs,
        device=device,
        start_epoch=0,
    )

    median_train_acc = statistics.median(history["acc"])
    std_train_loss = statistics.pstdev(history["loss"])
    print(f"Median training accuracy (phase 1): {median_train_acc:.4f}")
    print(f"Std dev training loss (phase 1): {std_train_loss:.4f}")

    # Phase 2: continue training with augmentations
    train_transform_aug, _ = _get_transforms(augment=True)
    aug_train_loader, test_loader, _ = get_dataloaders(
        data_dir, train_transform_aug, test_transform, batch_size=batch_size
    )

    aug_history = run_training_phase(
        model,
        optimizer,
        criterion,
        aug_train_loader,
        test_loader,
        num_epochs=aug_epochs,
        device=device,
        start_epoch=base_epochs,
    )

    mean_test_loss_aug = statistics.mean(aug_history["val_loss"])
    last5_acc = aug_history["val_acc"][-5:] if len(aug_history["val_acc"]) >= 5 else aug_history["val_acc"]
    avg_last5_acc = statistics.mean(last5_acc) if last5_acc else float("nan")
    print(f"Mean test loss (phase 2 with augmentations): {mean_test_loss_aug:.4f}")
    print(f"Average test accuracy (epochs 6-10 in phase 2): {avg_last5_acc:.4f}")

    save_path = base_dir / "hair_classifier_cnn.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
