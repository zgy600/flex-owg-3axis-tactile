from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import pickle
import os

def save_model(model, filename):
    os.makedirs('saved_models', exist_ok=True)
    with open(f'saved_models/{filename}', 'wb') as f:
        pickle.dump(model, f)

class MLModels:
    def __init__(self):
        self.random_forest = RandomForestRegressor(n_estimators=100)
        # self.gradient_boosting = GradientBoostingRegressor(n_estimators=100)

    def train(self, X_train, y_train):
        self.random_forest.fit(X_train, y_train)
        save_model(self.random_forest, 'random_forest.pkl')

        # self.gradient_boosting.fit(X_train, y_train)
        # save_model(self.gradient_boosting, 'gradient_boosting.pkl')

    def predict(self, X):
        return {
            'RandomForest': self.random_forest.predict(X),
            # 'GradientBoosting': self.gradient_boosting.predict(X)
        }
