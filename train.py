import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import pandas as pd
from tqdm import tqdm

# Load the data
file_path = 'data.csv'
data = pd.read_csv(file_path)

# Separate features and targets
X = data[['elongation', 'bending_curvature', 'O1', 'O2', 'O3', 'O4']].values
y = data[['fx', 'fy', 'fz']].values

# Convert to PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# Split data into training and test sets (80/20 split)
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# Define simple neural network model
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(6, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 3)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Define a convolutional neural network model
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32*6, 64)
        self.fc2 = nn.Linear(64, 3)
    
    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Define an LSTM model
class LSTM(nn.Module):
    def __init__(self):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=6, hidden_size=64, num_layers=1, batch_first=True)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 3)
    
    def forward(self, x):
        x, _ = self.lstm(x.unsqueeze(1))
        x = torch.relu(self.fc1(x[:, -1, :]))
        x = self.fc2(x)
        return x

# Define a transformer model
class TransformerModel(nn.Module):
    def __init__(self):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(6, 64)
        self.transformer = nn.Transformer(d_model=64, nhead=4, num_encoder_layers=2)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 3)
    
    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)
        x = self.transformer(x, x)
        x = torch.relu(self.fc1(x[:, 0, :]))
        x = self.fc2(x)
        return x

# Define a function to train and evaluate a model
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, epochs=50):
    model.train()
    for epoch in range(epochs):
        train_loss = 0.0
        for X_batch, y_batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{epochs}"):
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1}/{epochs} - Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")
    return model

# Function to calculate magnitude and phase errors
def magnitude_phase_errors(y_true, y_pred):
    mag_true = np.linalg.norm(y_true, axis=1)
    mag_pred = np.linalg.norm(y_pred, axis=1)
    phase_true = np.arctan2(y_true[:, 1], y_true[:, 0])
    phase_pred = np.arctan2(y_pred[:, 1], y_pred[:, 0])
    
    mag_error = np.mean(np.abs(mag_true - mag_pred))
    phase_error = np.mean(np.abs(phase_true - phase_pred))
    
    return mag_error, phase_error

# Perform 5-fold cross-validation for each model
kf = KFold(n_splits=5)
models_dict = {
    'SimpleNN': SimpleNN,
    'CNN': CNN,
    'LSTM': LSTM,
    'Transformer': TransformerModel
}

results = {}

for model_name, model_class in models_dict.items():
    models = []
    fold_metrics = {'MSE': [], 'MAE': [], 'R2': []}
    fold_metrics_fx = {'MSE': [], 'MAE': [], 'R2': []}
    fold_metrics_fy = {'MSE': [], 'MAE': [], 'R2': []}
    fold_metrics_fz = {'MSE': [], 'MAE': [], 'R2': []}
    fold_mag_error = []
    fold_phase_error = []
    
    print(f"Training model: {model_name}")
    for train_idx, val_idx in kf.split(train_dataset):
        train_subsampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_subsampler = torch.utils.data.SubsetRandomSampler(val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=32, sampler=train_subsampler)
        val_loader = DataLoader(train_dataset, batch_size=32, sampler=val_subsampler)
        
        model = model_class()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        model = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer)
        models.append(model)
        
        val_predictions = []
        y_val = []
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                val_predictions.append(outputs)
                y_val.append(y_batch)
        
        val_predictions = torch.cat(val_predictions)
        y_val = torch.cat(y_val)
        
        fold_metrics['MSE'].append(mean_squared_error(y_val.numpy(), val_predictions.numpy()))
        fold_metrics['MAE'].append(mean_absolute_error(y_val.numpy(), val_predictions.numpy()))
        fold_metrics['R2'].append(r2_score(y_val.numpy(), val_predictions.numpy()))
        
        # Separate metrics for fx, fy, fz
        for i, label in enumerate(['fx', 'fy', 'fz']):
            fold_metrics_fx['MSE'].append(mean_squared_error(y_val[:, i].numpy(), val_predictions[:, i].numpy()))
            fold_metrics_fx['MAE'].append(mean_absolute_error(y_val[:, i].numpy(), val_predictions[:, i].numpy()))
            fold_metrics_fx['R2'].append(r2_score(y_val[:, i].numpy(), val_predictions[:, i].numpy()))
        
        # Magnitude and phase errors
        mag_error, phase_error = magnitude_phase_errors(y_val.numpy(), val_predictions.numpy())
        fold_mag_error.append(mag_error)
        fold_phase_error.append(phase_error)
    
    # Ensemble the models and evaluate on the test set
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            ensemble_preds = torch.zeros(X_batch.size(0), 3)
            for model in models:
                ensemble_preds += model(X_batch)
            ensemble_preds /= len(models)
            predictions.append(ensemble_preds)
    predictions = torch.cat(predictions)

    # Calculate metrics for the ensemble
    y_test = torch.cat([y for _, y in test_loader])
    mse = mean_squared_error(y_test.numpy(), predictions.numpy())
    mae = mean_absolute_error(y_test.numpy(), predictions.numpy())
    r2 = r2_score(y_test.numpy(), predictions.numpy())

    # Separate metrics for fx, fy, fz in the ensemble
    mse_fx = mean_squared_error(y_test[:, 0].numpy(), predictions[:, 0].numpy())
    mae_fx = mean_absolute_error(y_test[:, 0].numpy(), predictions[:, 0].numpy())
    r2_fx = r2_score(y_test[:, 0].numpy(), predictions[:, 0].numpy())
    mse_fy = mean_squared_error(y_test[:, 1].numpy(), predictions[:, 1].numpy())
    mae_fy = mean_absolute_error(y_test[:, 1].numpy(), predictions[:, 1].numpy())
    r2_fy = r2_score(y_test[:, 1].numpy(), predictions[:, 1].numpy())

    mse_fz = mean_squared_error(y_test[:, 2].numpy(), predictions[:, 2].numpy())
    mae_fz = mean_absolute_error(y_test[:, 2].numpy(), predictions[:, 2].numpy())
    r2_fz = r2_score(y_test[:, 2].numpy(), predictions[:, 2].numpy())

    # Magnitude and phase errors for the ensemble
    mag_error, phase_error = magnitude_phase_errors(y_test.numpy(), predictions.numpy())

    # Save results
    results[model_name] = {
        'models': models,
        'ensemble_predictions': predictions,
        'metrics': {
            'folds': fold_metrics,
            'ensemble': {
                'MSE': mse,
                'MAE': mae,
                'R2': r2,
                'MagError': mag_error,
                'PhaseError': phase_error
            },
            'fx': {
                'MSE': mse_fx,
                'MAE': mae_fx,
                'R2': r2_fx
            },
            'fy': {
                'MSE': mse_fy,
                'MAE': mae_fy,
                'R2': r2_fy
            },
            'fz': {
                'MSE': mse_fz,
                'MAE': mae_fz,
                'R2': r2_fz
            }
        },
        'parameters': sum(p.numel() for p in model.parameters())
    }

# Print results
for model_name, result in results.items():
    print(f"Model {model_name}:")
    for i, model in enumerate(result['models']):
        print(f"  Model (fold{i+1}):")
        print(f"    MSE: {result['metrics']['folds']['MSE'][i]}")
        print(f"    MAE: {result['metrics']['folds']['MAE'][i]}")
        print(f"    R2: {result['metrics']['folds']['R2'][i]}")
    print("  Model (ensembles):")
    print(f"    Parameters: {result['parameters']}")
    print(f"    MSE: {result['metrics']['ensemble']['MSE']}")
    print(f"    MAE: {result['metrics']['ensemble']['MAE']}")
    print(f"    R2: {result['metrics']['ensemble']['R2']}")
    print(f"    Magnitude Error: {result['metrics']['ensemble']['MagError']}")
    print(f"    Phase Error: {result['metrics']['ensemble']['PhaseError']}")
    print(f"    fx - MSE: {result['metrics']['fx']['MSE']}, MAE: {result['metrics']['fx']['MAE']}, R2: {result['metrics']['fx']['R2']}")
    print(f"    fy - MSE: {result['metrics']['fy']['MSE']}, MAE: {result['metrics']['fy']['MAE']}, R2: {result['metrics']['fy']['R2']}")
    print(f"    fz - MSE: {result['metrics']['fz']['MSE']}, MAE: {result['metrics']['fz']['MAE']}, R2: {result['metrics']['fz']['R2']}")

# Model comparison and selection of the best model
best_model_name = None
best_r2 = -float('inf')
for model_name, result in results.items():
    ensemble_r2 = result['metrics']['ensemble']['R2']
    if ensemble_r2 > best_r2:
        best_r2 = ensemble_r2
        best_model_name = model_name

print("\nModel Comparison:")
for model_name, result in results.items():
    print(f"Model {model_name}:")
    print(f"  MSE: {result['metrics']['ensemble']['MSE']}")
    print(f"  MAE: {result['metrics']['ensemble']['MAE']}")
    print(f"  R2: {result['metrics']['ensemble']['R2']}")
    print(f"  Magnitude Error: {result['metrics']['ensemble']['MagError']}")
    print(f"  Phase Error: {result['metrics']['ensemble']['PhaseError']}")
    print(f"  fx - MSE: {result['metrics']['fx']['MSE']}, MAE: {result['metrics']['fx']['MAE']}, R2: {result['metrics']['fx']['R2']}")
    print(f"  fy - MSE: {result['metrics']['fy']['MSE']}, MAE: {result['metrics']['fy']['MAE']}, R2: {result['metrics']['fy']['R2']}")
    print(f"  fz - MSE: {result['metrics']['fz']['MSE']}, MAE: {result['metrics']['fz']['MAE']}, R2: {result['metrics']['fz']['R2']}")

print(f"\nBest Model: {best_model_name}")
print(f"  Parameters: {results[best_model_name]['parameters']}")
print(f"  MSE: {results[best_model_name]['metrics']['ensemble']['MSE']}")
print(f"  MAE: {results[best_model_name]['metrics']['ensemble']['MAE']}")
print(f"  R2: {results[best_model_name]['metrics']['ensemble']['R2']}")
print(f"  Magnitude Error: {results[best_model_name]['metrics']['ensemble']['MagError']}")
print(f"  Phase Error: {results[best_model_name]['metrics']['ensemble']['PhaseError']}")
print(f"  fx - MSE: {results[best_model_name]['metrics']['fx']['MSE']}, MAE: {results[best_model_name]['metrics']['fx']['MAE']}, R2: {results[best_model_name]['metrics']['fx']['R2']}")
print(f"  fy - MSE: {results[best_model_name]['metrics']['fy']['MSE']}, MAE: {results[best_model_name]['metrics']['fy']['MAE']}, R2: {results[best_model_name]['metrics']['fy']['R2']}")
print(f"  fz - MSE: {results[best_model_name]['metrics']['fz']['MSE']}, MAE: {results[best_model_name]['metrics']['fz']['MAE']}, R2: {results[best_model_name]['metrics']['fz']['R2']}")
