import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.neuron import Perceptron

def train_and_gate():
    print("Treinando Perceptron na Porta AND...")
    
    inputs = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    targets = np.array([0, 0, 0, 1])
    
    neuron = Perceptron(input_size=2, learning_rate=0.1)
    
    epochs = 1000
    
    for epoch in range(epochs):
        total_loss = 0
        for i in range(len(inputs)):
            loss = neuron.train_step(inputs[i], targets[i])
            total_loss += loss
            
        avg_loss = total_loss / len(inputs)
        
        if epoch % 100 == 0:
            print(f"Época {epoch}: Perda (Loss) = {avg_loss:.6f}")
            
        if avg_loss < 0.001:
            print(f"Convergiu na época {epoch} com perda {avg_loss:.6f}")
            break
            
    os.makedirs('models', exist_ok=True)
    neuron.save('models/and_gate.pkl')
    print("Modelo salvo em models/and_gate.pkl")
    
    print("\nVerificação:")
    for i in range(len(inputs)):
        pred = neuron.predict(inputs[i])
        print(f"Entrada: {inputs[i]} -> Predição: {pred[0][0]:.4f} (Alvo: {targets[i]})")

if __name__ == "__main__":
    train_and_gate()
