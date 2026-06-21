# =========================
# FIX FOR VS CODE
# =========================
import matplotlib
matplotlib.use('TkAgg')

# =========================
# IMPORTS
# =========================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F

from torch import optim
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

sns.set(style='darkgrid')

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(25),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# =========================
# DATASET
# =========================
train_path = r"C:\Users\Ankita Konar\Desktop\Diagnosis of Diabetic Retinopathy\train"

full_dataset = torchvision.datasets.ImageFolder(
    train_path,
    transform=transform
)

# =========================
# SPLIT DATASET
# =========================
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_set, val_set = random_split(
    full_dataset,
    [train_size, val_size]
)

# =========================
# DATALOADER
# =========================
train_loader = DataLoader(
    train_set,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_set,
    batch_size=32,
    shuffle=False
)

print("Classes:", full_dataset.classes)

# =========================
# DEVICE
# =========================
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using Device:", device)

# =========================
# CNN MODEL
# =========================
class CNN_Retino(nn.Module):

    def __init__(self, num_classes):

        super(CNN_Retino, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            32, 64,
            kernel_size=3,
            padding=1
        )

        self.conv3 = nn.Conv2d(
            64, 128,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            2, 2
        )

        self.fc1 = nn.Linear(
            128 * 28 * 28,
            128
        )

        self.fc2 = nn.Linear(
            128,
            num_classes
        )

        self.dropout = nn.Dropout(0.5)

    def forward(self, X):

        X = self.pool(
            F.relu(self.conv1(X))
        )

        X = self.pool(
            F.relu(self.conv2(X))
        )

        X = self.pool(
            F.relu(self.conv3(X))
        )

        X = X.view(
            X.size(0), -1
        )

        X = F.relu(
            self.fc1(X)
        )

        X = self.dropout(X)

        X = self.fc2(X)

        return F.log_softmax(X, dim=1)

# =========================
# MODEL
# =========================
model = CNN_Retino(
    len(full_dataset.classes)
)

model = model.to(device)

# =========================
# LOSS & OPTIMIZER
# =========================
loss_func = nn.NLLLoss()

opt = optim.Adam(
    model.parameters(),
    lr=1e-4
)

scheduler = ReduceLROnPlateau(
    opt,
    mode='min',
    factor=0.5,
    patience=3
)

# =========================
# TRAIN FUNCTION
# =========================
def train_val(model, train_dl, val_dl, epochs):

    loss_history = {"train":[],"val":[]}
    acc_history = {"train":[],"val":[]}

    best_model_wts = copy.deepcopy(
        model.state_dict()
    )

    best_loss = float('inf')

    patience = 3
    counter = 0

    for epoch in tqdm(range(epochs)):

        print("\nEpoch:", epoch+1)

        print(
            "Learning Rate:",
            opt.param_groups[0]['lr']
        )

        # TRAIN
        model.train()

        train_loss = 0.0
        correct = 0

        for X, y in train_dl:

            X = X.to(device)
            y = y.to(device)

            opt.zero_grad()

            outputs = model(X)

            loss = loss_func(
                outputs, y
            )

            loss.backward()

            opt.step()

            train_loss += loss.item()

            _, preds = torch.max(
                outputs,1
            )

            correct += (
                preds == y
            ).sum().item()

        train_loss /= len(train_dl)

        train_acc = (
            correct /
            len(train_dl.dataset)
        )

        # VALIDATION
        model.eval()

        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():

            for X, y in val_dl:

                X = X.to(device)
                y = y.to(device)

                outputs = model(X)

                loss = loss_func(
                    outputs, y
                )

                val_loss += loss.item()

                _, preds = torch.max(
                    outputs,1
                )

                val_correct += (
                    preds == y
                ).sum().item()

        val_loss /= len(val_dl)

        val_acc = (
            val_correct /
            len(val_dl.dataset)
        )

        # SAVE BEST MODEL
        if val_loss < best_loss:

            best_loss = val_loss

            best_model_wts = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                model.state_dict(),
                "best_model.pt"
            )

            counter = 0

        else:
            counter += 1

        # EARLY STOPPING
        if counter >= patience:

            print(
                "Early stopping triggered"
            )
            break

        scheduler.step(val_loss)

        loss_history["train"].append(
            train_loss
        )

        loss_history["val"].append(
            val_loss
        )

        acc_history["train"].append(
            train_acc
        )

        acc_history["val"].append(
            val_acc
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        print(
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model.load_state_dict(
        best_model_wts
    )

    return model, loss_history, acc_history

# =========================
# CONFUSION MATRIX
# =========================
def plot_confusion_matrix(
        model,
        loader,
        classes):

    model.eval()

    all_preds=[]
    all_labels=[]

    with torch.no_grad():

        for X,y in loader:

            X=X.to(device)

            outputs=model(X)

            _,preds=torch.max(
                outputs,1
            )

            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                y.numpy()
            )

    cm = confusion_matrix(
        all_labels,
        all_preds
    )

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(
        "Confusion Matrix"
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.show()

# =========================
# CLASSIFICATION REPORT
# =========================
def classification_rep(
        model,
        loader,
        classes):

    model.eval()

    all_preds=[]
    all_labels=[]

    with torch.no_grad():

        for X,y in loader:

            X=X.to(device)

            outputs=model(X)

            _,preds=torch.max(
                outputs,1
            )

            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                y.numpy()
            )

    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=classes
        )
    )

# =========================
# SAMPLE PREDICTIONS
# =========================
def show_predictions(
        model,
        loader,
        classes):

    model.eval()

    X,y = next(
        iter(loader)
    )

    X = X.to(device)

    outputs = model(X)

    _, preds = torch.max(
        outputs,1
    )

    plt.figure(
        figsize=(10,5)
    )

    for i in range(6):

        plt.subplot(
            2,3,i+1
        )

        img = X[i].cpu().numpy()
        img = img.transpose(
            1,2,0
        )

        img = np.clip(
            img,0,1
        )

        plt.imshow(img)

        plt.title(
            f"P:{classes[preds[i]]}"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()

# =========================
# TRAIN
# =========================
epochs = 10

model, loss_hist_m, metric_hist_m = train_val(
    model,
    train_loader,
    val_loader,
    epochs
)

# =========================
# RESULTS
# =========================
plot_confusion_matrix(
    model,
    val_loader,
    full_dataset.classes
)

classification_rep(
    model,
    val_loader,
    full_dataset.classes
)

show_predictions(
    model,
    val_loader,
    full_dataset.classes
)

# =========================
# LOSS & ACCURACY GRAPH
# =========================
fig, ax = plt.subplots(
    1,2,
    figsize=(12,5)
)

sns.lineplot(
    x=range(
        1,
        len(loss_hist_m["train"])+1
    ),
    y=loss_hist_m["train"],
    ax=ax[0],
    label="Train Loss"
)

sns.lineplot(
    x=range(
        1,
        len(loss_hist_m["val"])+1
    ),
    y=loss_hist_m["val"],
    ax=ax[0],
    label="Validation Loss"
)

ax[0].set_title(
    "Loss Graph"
)

sns.lineplot(
    x=range(
        1,
        len(metric_hist_m["train"])+1
    ),
    y=metric_hist_m["train"],
    ax=ax[1],
    label="Train Accuracy"
)

sns.lineplot(
    x=range(
        1,
        len(metric_hist_m["val"])+1
    ),
    y=metric_hist_m["val"],
    ax=ax[1],
    label="Validation Accuracy"
)

ax[1].set_title(
    "Accuracy Graph"
)

plt.tight_layout()
plt.show()