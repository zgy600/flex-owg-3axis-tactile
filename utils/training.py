import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm.notebook import tqdm
import os

def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, epochs=50, patience=5, model_name='model'):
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
