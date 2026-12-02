"""PyTorch Autoencoder architecture and training/scoring helpers."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class NetworkAutoencoder(nn.Module):
    """Symmetric bottleneck autoencoder trained exclusively on normal network flows."""

    def __init__(self, input_dim: int, latent_dim: int = 12) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, latent_dim),
            nn.LeakyReLU(0.1),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.decoder(encoded)


@dataclass
class AutoencoderTrainConfig:
    """Hyperparameters for unsupervised Autoencoder training."""

    latent_dim: int = 12
    batch_size: int = 512
    max_epochs: int = 35
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    seed: int = 42


def train_autoencoder(
    x_train_normal: np.ndarray,
    x_val_normal: np.ndarray,
    config: AutoencoderTrainConfig | None = None,
) -> tuple[NetworkAutoencoder, list[dict[str, float]]]:
    """Train Autoencoder solely on normal flows with early stopping on validation MSE."""
    cfg = config or AutoencoderTrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NetworkAutoencoder(
        input_dim=x_train_normal.shape[1], latent_dim=cfg.latent_dim
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train_normal, dtype=torch.float32)),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(x_train_normal) > cfg.batch_size,
    )
    x_val_tensor = torch.tensor(x_val_normal, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)
            total_samples += len(batch_x)

        train_loss = running_loss / max(total_samples, 1)

        model.eval()
        with torch.no_grad():
            val_recon = model(x_val_tensor)
            val_loss = float(criterion(val_recon, x_val_tensor).item())

        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
            }
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    return model, history


def compute_reconstruction_errors(
    model: NetworkAutoencoder, x_matrix: np.ndarray, batch_size: int = 4096
) -> np.ndarray:
    """Compute per-flow mean squared reconstruction error."""
    model.eval()
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_matrix), batch_size):
            batch = torch.tensor(x_matrix[start : start + batch_size], dtype=torch.float32)
            recon = model(batch)
            mse = torch.mean((recon - batch) ** 2, dim=1)
            errors.append(mse.numpy())
    return np.concatenate(errors) if errors else np.empty(0, dtype=np.float32)
