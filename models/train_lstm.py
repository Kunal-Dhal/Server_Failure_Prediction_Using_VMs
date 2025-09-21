import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from models.utils import scaler  # assuming your scaler is defined there


# --- LSTM Model ---
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # last hidden state
        return self.sigmoid(out)


# --- Custom Dataset (lazy sequence generation) ---
class ServerDataset(Dataset):
    def __init__(self, df, features, seq_len=60):
        self.df = df.reset_index(drop=True)
        self.features = features
        self.seq_len = seq_len
        self.values = df[features].values
        self.labels = df["failure_label"].values

    def __len__(self):
        return len(self.values) - self.seq_len

    def __getitem__(self, idx):
        X = self.values[idx:idx+self.seq_len]
        y = self.labels[idx+self.seq_len]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# --- Training Loop ---
def train_model(df, features, save_path, seq_len=60, epochs=10, batch_size=256, lr=0.001):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 Training on: {DEVICE}")

    # Train/validation split (time-ordered)
    train_df, val_df = train_test_split(df, test_size=0.1, shuffle=False)

    train_dataset = ServerDataset(train_df, features, seq_len)
    val_dataset = ServerDataset(val_df, features, seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Initialize model
    model = LSTMModel(len(features)).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    for epoch in range(epochs):
        # --- Training ---
        model.train()
        train_loss = 0
        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # --- Validation ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE).unsqueeze(1)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()

        print(
            f"✅ Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f}"
        )

    # Save model + scaler
    torch.save({"model_state": model.state_dict(), "scaler": scaler}, save_path)
    print(f"💾 Model saved to {save_path}")


# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    parser.add_argument("--save", required=True, help="Path to save model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seq_len", type=int, default=60)
    args = parser.parse_args()

    # Load dataset
    df = pd.read_csv(args.data)

    # Features used for training
    features = ["cpu", "ram", "network_latency", "temperature", "error_logs"]

    # Train model
    train_model(
        df,
        features,
        save_path=args.save,
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
