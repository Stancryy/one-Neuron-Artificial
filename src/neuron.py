import numpy as np
import pickle
from typing import Union, Tuple

class Perceptron:
    
    def __init__(self, input_size: int, learning_rate: float = 0.1):
        self.learning_rate = learning_rate
        self.weights = 2 * np.random.random((input_size, 1)) - 1
        self.bias = 2 * np.random.random() - 1
        
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    
    def _sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        return x * (1 - x)
    
    def predict(self, inputs: np.ndarray) -> np.ndarray:
        inputs = inputs.reshape(-1, 1)
        linear_output = np.dot(self.weights.T, inputs) + self.bias
        activation = self._sigmoid(linear_output)
        return activation

    def train_step(self, inputs: np.ndarray, target: float) -> float:
        inputs = inputs.reshape(-1, 1)
        
        linear_output = np.dot(self.weights.T, inputs) + self.bias
        prediction = self._sigmoid(linear_output)
        
        error = target - prediction
        
        adjustment = error * self._sigmoid_derivative(prediction)
        
        self.weights += self.learning_rate * adjustment * inputs
        self.bias += self.learning_rate * adjustment.flatten()[0]
        
        return error.flatten()[0] ** 2

    def save(self, filepath: str) -> None:
        with open(filepath, 'wb') as f:
            pickle.dump({'weights': self.weights, 'bias': self.bias}, f)
    
    def load(self, filepath: str) -> None:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.weights = data['weights']
            self.bias = data['bias']
