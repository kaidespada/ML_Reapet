import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TransportNet(nn.Module):
    """Полносвязная нейросеть для выявления девиантного поведения."""

    def __init__(self, in_features: int, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def prepare_data(csv_path: str) -> tuple[DataLoader, DataLoader, int]:
    """Загружает, очищает данные и возвращает DataLoader для train и test."""
    df = pd.read_csv(csv_path).drop_duplicates()
    df = df.drop(columns=["name", "model_year", "origin"])
    df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    df["is_deviant"] = (df["acceleration"] < 11.5).astype(int)
    features = ["weight", "horsepower", "displacement", "cylinders", "mpg"]

    x_data = df[features].values
    y_data = df["is_deviant"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    return train_loader, test_loader, len(features)
