import numpy as np
import pytest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.neuron import Perceptron

def test_initialization():
    p = Perceptron(input_size=3)
    assert p.weights.shape == (3, 1)
    assert isinstance(p.bias, (float, np.float64))

def test_sigmoid():
    p = Perceptron(input_size=1)
    assert p._sigmoid(np.array([0])) == 0.5
    assert p._sigmoid(np.array([100])) > 0.99
    assert p._sigmoid(np.array([-100])) < 0.01

def test_and_gate_learning():
    p = Perceptron(input_size=2, learning_rate=0.2)
    
    inputs = np.array([[0,0], [0,1], [1,0], [1,1]])
    targets = np.array([0, 0, 0, 1])
    
    for _ in range(10000):
        for i in range(len(inputs)):
            p.train_step(inputs[i], targets[i])
            
    assert p.predict(np.array([0, 0])) < 0.1
    assert p.predict(np.array([0, 1])) < 0.1
    assert p.predict(np.array([1, 0])) < 0.1
    assert p.predict(np.array([1, 1])) > 0.9

def test_or_gate_learning():
    p = Perceptron(input_size=2, learning_rate=0.2)
    
    inputs = np.array([[0,0], [0,1], [1,0], [1,1]])
    targets = np.array([0, 1, 1, 1])
    
    for _ in range(10000):
        for i in range(len(inputs)):
            p.train_step(inputs[i], targets[i])
            
    assert p.predict(np.array([0, 0])) < 0.1
    assert p.predict(np.array([0, 1])) > 0.9
    assert p.predict(np.array([1, 0])) > 0.9
    assert p.predict(np.array([1, 1])) > 0.9
