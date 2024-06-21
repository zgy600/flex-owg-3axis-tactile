from sklearn.linear_model import LinearRegression, Ridge
import pickle
import os

def save_model(model, filename):
    os.makedirs('saved_models', exist_ok=True)
    with open(f'saved_models/{filename}', 'wb') as f:
        pickle.dump(model, f)

class LinearModels:
    def __init__(self):
        self.linear_regression = LinearRegression()
        self.ridge_regression = Ridge()

    def train(self, X_train, y_train):
        self.linear_regression.fit(X_train, y_train)
        save_model(self.linear_regression, 'linear_regression.pkl')

        self.ridge_regression.fit(X_train, y_train)
        save_model(self.ridge_regression, 'ridge_regression.pkl')

    def predict(self, X):
        return {
            'LinearRegression': self.linear_regression.predict(X),
            'RidgeRegression': self.ridge_regression.predict(X)
        }
