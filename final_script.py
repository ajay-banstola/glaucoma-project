import os
import glob
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

# --- Configuration ---
# Path to the folder containing your .npz files
DATA_DIR = '/content/drive/MyDrive/CSCE566_2025_DM_Project/Problem_3_Glaucoma_Progression_Prediction_using_RNFLT_Maps/GDP500'
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 40
PATIENCE = 5
MODEL_TYPE = 'resnet'  # Choose 'resnet' or 'vgg'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RNG_SEED = 42

# --- 1. Custom Dataset Class ---
class GDP500Dataset(Dataset):
    def __init__(self, file_paths, transform=None):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load the .npz file
        data = np.load(self.file_paths[idx])

        # Extract Input: RNFLT map
        img = data['rnflt'].astype(np.float32)

        # Preprocessing: Replace -1 or negatives with 0, normalize roughly to [0, 1]
        img = np.maximum(img, 0)
        img = img / 200.0  # Assuming max thickness ~200 microns for normalization

        # Convert to Tensor and add channel dimension (1, H, W)
        img = torch.tensor(img).unsqueeze(0)

        if self.transform:
            img = self.transform(img)

        # Extract Label: progression_md (0 or 1)
        label = int(data['progression_md'])

        # Extract Race for evaluation
        race = str(data['race'])

        return img, torch.tensor(label, dtype=torch.float32), race

# --- 2. Model Setup (VGG & ResNet) ---
def get_model(model_name):
    if model_name == 'resnet':
        model = models.resnet50(pretrained=True)
        # Modify first layer to accept 1 channel (grayscale) instead of 3
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Modify last layer for binary classification
        model.fc = nn.Linear(model.fc.in_features, 1)

    elif model_name == 'vgg':
        model = models.vgg16(pretrained=True)
        # Modify first layer
        model.features[0] = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        # Modify classifier
        model.classifier[6] = nn.Linear(4096, 1)

    else:
        raise ValueError("Model must be 'resnet' or 'vgg'")

    return model.to(DEVICE)

# --- 3. Metrics Helper ---
def compute_subgroup_metrics(y_true, y_pred, races):
    """Computes AUC for input arrays, overall and per race."""
    metrics = {}

    # Overall AUC
    if len(np.unique(y_true)) > 1:
        metrics['Overall_AUC'] = roc_auc_score(y_true, y_pred)
    else:
        metrics['Overall_AUC'] = np.nan

    # Sensitivity and Specificity (using threshold 0.5)
    y_pred_bin = (np.array(y_pred) > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0, 1]).ravel()
    metrics['Sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

    # Per-Race AUC
    unique_races = np.unique(races)
    for r in unique_races:
        indices = [i for i, x in enumerate(races) if x == r]
        sub_y_true = [y_true[i] for i in indices]
        sub_y_pred = [y_pred[i] for i in indices]

        if len(np.unique(sub_y_true)) > 1:
            metrics[f'AUC_{r}'] = roc_auc_score(sub_y_true, sub_y_pred)
        else:
            metrics[f'AUC_{r}'] = "Not Defined (only one class present)"

    return metrics

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_label(path):
    with np.load(path) as data:
        return int(data['progression_md'])


def build_dataloaders(train_files, val_files, test_files):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    train_dataset = GDP500Dataset(train_files, transform=train_transform)
    val_dataset = GDP500Dataset(val_files, transform=eval_transform)
    test_dataset = GDP500Dataset(test_files, transform=eval_transform)

    train_labels = [load_label(fp) for fp in train_files]
    class_sample_weights = []
    class_counts = np.bincount(train_labels, minlength=2)
    for label in train_labels:
        class_sample_weights.append(len(train_labels) / (class_counts[label] + 1e-6))

    sampler = WeightedRandomSampler(class_sample_weights, num_samples=len(class_sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader, class_counts


def evaluate_model(model, loader):
    model.eval()
    all_labels = []
    all_preds = []
    all_races = []

    with torch.no_grad():
        for images, labels, races in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = torch.sigmoid(model(images).squeeze())
            probs = outputs.detach().cpu().numpy()
            all_preds.extend(probs if probs.ndim > 0 else [probs])
            all_labels.extend(labels.cpu().numpy())
            all_races.extend(races)

    metrics = compute_subgroup_metrics(all_labels, all_preds, all_races)
    return metrics


def print_metrics(title, metrics):
    print(f"\n--- {title} ---")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")


# --- 4. Main Execution ---
if __name__ == "__main__":
    set_seed(RNG_SEED)

    all_files = glob.glob(os.path.join(DATA_DIR, '*.npz'))
    if not all_files:
        print(f"No .npz files found in {DATA_DIR}. Please check the path.")
        exit()

    labels = [load_label(fp) for fp in all_files]

    print(f"Found {len(all_files)} samples.")

    train_files, temp_files, train_labels, temp_labels = train_test_split(
        all_files,
        labels,
        test_size=0.3,
        stratify=labels,
        random_state=RNG_SEED
    )

    val_files, test_files, _, test_labels = train_test_split(
        temp_files,
        temp_labels,
        test_size=2/3,
        stratify=temp_labels,
        random_state=RNG_SEED
    )

    train_loader, val_loader, test_loader, class_counts = build_dataloaders(train_files, val_files, test_files)
    print(f"Training stats: {class_counts[0]} Stable (0) vs {class_counts[1]} Progressing (1)")

    print(f"Initializing {MODEL_TYPE}...")
    model = get_model(MODEL_TYPE)

    pos_weight = torch.tensor([class_counts[0] / (class_counts[1] + 1e-6)]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    best_state = None
    best_val_auc = -np.inf
    epochs_without_improve = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        val_metrics = evaluate_model(model, val_loader)
        val_auc = val_metrics.get('Overall_AUC', 0.0)
        scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)

        print(f"Epoch {epoch}/{NUM_EPOCHS} - Train Loss: {epoch_loss:.4f} - Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state:
        model.load_state_dict(best_state)

    print_metrics("Validation Results (Best Model)", evaluate_model(model, val_loader))
    print_metrics("Test Results (Best Model)", evaluate_model(model, test_loader))