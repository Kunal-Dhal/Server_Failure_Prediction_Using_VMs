import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

def prepare_sequences(df, features, seq_len=60):
    # Extract feature values
    data = df[features].values
    
    # Scale the features
    scaled = scaler.fit_transform(data)
    
    X, y = [], []
    
    # Create sequences
    for i in range(len(scaled) - seq_len):
        X.append(scaled[i:i+seq_len])
        y.append(df["failure_label"].iloc[i+seq_len])
    
    # Convert to NumPy arrays
    X = np.array(X)
    y = np.array(y)
    
    # Convert to Torch tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    
    return X_tensor, y_tensor
