# Neurônio Artificial (Perceptron)

Este projeto implementa um **Neurônio Artificial (Perceptron)** do zero utilizando **Python** e **NumPy**. Ele é capaz de aprender portas lógicas simples (como AND e OR) através do algoritmo de Gradiente Descendente Estocástico (SGD) com função de ativação Sigmoid.

## Pré-requisitos

- Python 3.10+
- Ambiente Virtual (recomendado)

## Instalação

1. Clone o repositório ou baixe os arquivos.
2. Crie e ative um ambiente virtual:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Instale as dependências:
   ```powershell
   pip install -r requirements.txt
   ```

Para treinar o neurônio na porta AND e ver a evolução da perda (loss):

```powershell
python src/train.py
```
O modelo treinado será salvo em `models/and_gate.pkl`.

Para rodar a suíte de testes e validar a implementação (portas AND e OR):

```powershell
python verify.py
```

## Estrutura

- `src/neuron.py`: Implementação da classe Perceptron (Lógica Matemática).
- `src/train.py`: Script de treinamento de exemplo.
- `tests/`: Testes automatizados com Pytest.
