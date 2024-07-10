import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.data import SubsetRandomSampler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.preprocessing import StandardScaler
import numpy as np
import random

# Set the random seed for reproducibility
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Load the data
file_path = 'data.csv'
data = pd.read_csv(file_path)

# Separate features and targets
X = data[['elongation', 'bending_curvature', 'O1', 'O2', 'O3', 'O4']].values
y = data[['fx', 'fy', 'fz']].values

# Normalize the features and targets
scaler_X = StandardScaler()
# scaler_y = StandardScaler()

X = scaler_X.fit_transform(X)
# y = scaler_y.fit_transform(y)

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

# Function to save neural network models
def save_nn_model(model, filename):
    os.makedirs('saved_models', exist_ok=True)
    torch.save(model.state_dict(), f'saved_models/{filename}.pth')

# Function to train and evaluate a model with early stopping
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, epochs=300, patience=20, model_name='model'):
    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(epochs):
        train_loss = 0.0
        model.train()
        with tqdm(total=len(train_loader), desc=f"Training Epoch {epoch+1}/{epochs}", leave=False) as pbar:
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                pbar.update(1)
        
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

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print("Early stopping")
                model.load_state_dict(best_model_state)
                break
    
    save_nn_model(model, model_name)
    return model

def visualize_test_results(y_true, y_pred_dict, save_path, idx):
    os.makedirs(save_path, exist_ok=True)
    colors = {
        'Ground Truth': 'blue',
        'SimpleNN': 'red',
        'CNN': 'green',
        'LSTM': 'orange',
        'Transformer': 'pink',
        'LinearRegression': 'purple',
        'RidgeRegression': 'brown',
        'RandomForest': 'cyan'
    }
    
    # Determine axis limits to include all points
    all_fx = [y_true[0]] + [y_pred[0] for y_pred in y_pred_dict.values()]
    all_fy = [y_true[1]] + [y_pred[1] for y_pred in y_pred_dict.values()]
    all_fz = [y_true[2]] + [y_pred[2] for y_pred in y_pred_dict.values()]

    fx_min, fx_max = min(all_fx) - 1, max(all_fx) + 1
    fy_min, fy_max = min(all_fy) - 1, max(all_fy) + 1
    fz_min, fz_max = min(all_fz) - 1, max(all_fz) + 1

    # fx-fy plane
    plt.figure()
    plt.quiver(0, 0, y_true[0], y_true[1], angles='xy', scale_units='xy', scale=1, color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        plt.quiver(0, 0, y_pred[0], y_pred[1], angles='xy', scale_units='xy', scale=1, color=colors[model_name], label=f'pred_{model_name}')
    plt.xlim([fx_min, fx_max])
    plt.ylim([fy_min, fy_max])
    plt.xlabel('fx')
    plt.ylabel('fy')
    plt.axhline(0, color='grey', lw=0.5)
    plt.axvline(0, color='grey', lw=0.5)
    plt.title(f'Test Point {idx} - fx-fy Plane')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fx_fy.png'))
    plt.close()

    # fz plane
    plt.figure()
    plt.quiver(0, 0, 0, y_true[2], angles='xy', scale_units='xy', scale=1, color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        plt.quiver(0, 0, 0, y_pred[2], angles='xy', scale_units='xy', scale=1, color=colors[model_name], label=f'pred_{model_name}')
    plt.xlim([-1, 1])
    plt.ylim([fz_min, fz_max])
    plt.xlabel('Index')
    plt.ylabel('fz')
    plt.axhline(0, color='grey', lw=0.5)
    plt.axvline(0, color='grey', lw=0.5)
    plt.title(f'Test Point {idx} - fz Plane')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fz.png'))
    plt.close()

    # 3D plot for fx-fy-fz
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.quiver(0, 0, 0, y_true[0], y_true[1], y_true[2], color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        ax.quiver(0, 0, 0, y_pred[0], y_pred[1], y_pred[2], color=colors[model_name], label=f'pred_{model_name}')
    ax.set_xlim([fx_min, fx_max])
    ax.set_ylim([fy_min, fy_max])
    ax.set_zlim([fz_min, fz_max])
    ax.set_xlabel('fx')
    ax.set_ylabel('fy')
    ax.set_zlabel('fz')
    ax.set_title(f'Test Point {idx} - fx-fy-fz')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fx_fy_fz.png'))
    plt.close()

# Initialize results dictionary and predictions dictionary
results = {}
predictions_dict = {
    'SimpleNN': [],
    'CNN': [],
    'LSTM': [],
    # 'Transformer': [],
    'LinearRegression': [],
    'RidgeRegression': [],
    'RandomForest': []
}

# Training and evaluating linear and machine learning models
X_train_np = X[train_dataset.indices].numpy()
y_train_np = y[train_dataset.indices].numpy()
X_test_np = X[test_dataset.indices].numpy()
y_test_np = y[test_dataset.indices].numpy()

# Linear Regression
linear_regression = LinearRegression()
linear_regression.fit(X_train_np, y_train_np)
predictions_dict['LinearRegression'] = linear_regression.predict(X_test_np)
os.makedirs('saved_models', exist_ok=True)
with open('saved_models/linear_regression.pkl', 'wb') as f:
    pickle.dump(linear_regression, f)

# Ridge Regression
ridge_regression = Ridge()
ridge_regression.fit(X_train_np, y_train_np)
predictions_dict['RidgeRegression'] = ridge_regression.predict(X_test_np)
with open('saved_models/ridge_regression.pkl', 'wb') as f):
    pickle.dump(ridge_regression, f)

# Random Forest Regressor
random_forest = RandomForestRegressor(n_estimators=100)
random_forest.fit(X_train_np, y_train_np)
predictions_dict['RandomForest'] = random_forest.predict(X_test_np)
with open('saved_models/random_forest.pkl', 'wb') as f):
    pickle.dump(random_forest, f)

# Perform 5-fold cross-validation for neural network models
kf = KFold(n_splits=5)

# for model_name, model_class in {'SimpleNN': SimpleNN, 'CNN': CNN, 'LSTM': LSTM, 'Transformer': TransformerModel}.items():
for model_name, model_class in {'SimpleNN': SimpleNN, 'CNN': CNN, 'LSTM': LSTM}.items():
    fold_metrics = {'MSE': [], 'MAE': [], 'R2': []}
    fold_mag_error = []
    fold_phase_error = []
    
    for train_idx, val_idx in kf.split(train_dataset):
        train_subsampler = SubsetRandomSampler(train_idx)
        val_subsampler = SubsetRandomSampler(val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=32, sampler=train_subsampler)
        val_loader = DataLoader(train_dataset, batch_size=32, sampler=val_subsampler)
        
        model = model_class()
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, model_name=model_name)
        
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

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    predictions = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            outputs = model(X_batch)
            predictions.append(outputs)
    predictions = torch.cat(predictions)
    predictions_dict[model_name] = predictions.numpy()

# Visualize test results for all models
save_path = 'test_vis'
os.makedirs(save_path, exist_ok=True)

for i in range(len(y_test_np)):
    y_true = y_test_np[i]
    y_pred_dict = {model_name: predictions_dict[model_name][i] for model_name in predictions_dict}
    visualize_test_results(y_true, y_pred_dict, save_path, i)

# Print model evaluation results
for model_name in predictions_dict:
    mse = mean_squared_error(y_test_np, predictions_dict[model_name])
    mae = mean_absolute_error(y_test_np, predictions_dict[model_name])
    r2 = r2_score(y_test_np, predictions_dict[model_name])
    print(f"{model_name} - MSE: {mse}, MAE: {mae}, R2: {r2}")
