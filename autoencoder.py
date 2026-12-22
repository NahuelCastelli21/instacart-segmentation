import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.manual_seed(42)

df = pd.read_parquet("data/processed/features_dept.parquet")
drop_cols = ["user_id", "dept_missing", "dept_other", "dept_bulk"]
X = df.drop(columns=drop_cols).to_numpy(dtype=np.float32)
X = StandardScaler().fit_transform(X).astype(np.float32)

rng = np.random.default_rng(42)
perm = rng.permutation(len(X))
n_val = int(0.1 * len(X))
X_val, X_train = X[perm[:n_val]], X[perm[n_val:]]

LATENT = 8
MAX_EPOCHS = 150
PATIENCE = 5
MIN_DELTA = 0.0005
BATCH = 1024


class AutoEncoder(nn.Module):
    def __init__(self, n_features, latent):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, latent)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 32), nn.ReLU(), nn.Linear(32, n_features)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = AutoEncoder(X.shape[1], LATENT)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

train_t = torch.from_numpy(X_train)
val_t = torch.from_numpy(X_val)

train_losses, val_losses = [], []
best_val = float("inf")
best_epoch = 0
best_state = None
wait = 0

for epoch in range(MAX_EPOCHS):
    model.train()
    order = torch.randperm(len(train_t))
    batch_losses = []
    for i in range(0, len(order), BATCH):
        batch = train_t[order[i : i + BATCH]]
        optimizer.zero_grad()
        loss = loss_fn(model(batch), batch)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(val_t), val_t).item()
    train_losses.append(float(np.mean(batch_losses)))
    val_losses.append(val_loss)

    if (epoch + 1) % 5 == 0:
        print(f"epoch {epoch + 1:3d}  train={train_losses[-1]:.4f}  val={val_loss:.4f}")

    # Early stopping
    if val_loss < best_val - MIN_DELTA:
        best_val = val_loss
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

model.load_state_dict(best_state)
print(f"Best epoch: {best_epoch}  val={best_val:.4f}")

# Baseline: PCA with the same number of components
pca = PCA(n_components=LATENT).fit(X_train)
X_val_pca = pca.inverse_transform(pca.transform(X_val))
pca_mse = float(np.mean((X_val - X_val_pca) ** 2))
print(f"PCA({LATENT}) validation MSE:  {pca_mse:.4f}")
print(f"Autoencoder validation MSE: {best_val:.4f}")

# Chart: loss curves, best epoch and the PCA baseline
plt.figure(figsize=(7, 4.5))
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.axvline(best_epoch - 1, color="green", linestyle=":", label="best epoch")
plt.axhline(pca_mse, color="gray", linestyle="--", label=f"PCA({LATENT}) baseline")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
Path("reports").mkdir(exist_ok=True)
plt.savefig("reports/autoencoder_loss.png", dpi=150)

# Save the embeddings (8 numbers per user) from the best model
with torch.no_grad():
    emb = model.encoder(torch.from_numpy(X)).numpy()
emb_df = pd.DataFrame(emb, columns=[f"emb_{i}" for i in range(LATENT)])
emb_df.insert(0, "user_id", df["user_id"].to_numpy())
emb_df.to_parquet("data/processed/embeddings_ae8.parquet", index=False)
print("Embeddings saved")

plt.show()