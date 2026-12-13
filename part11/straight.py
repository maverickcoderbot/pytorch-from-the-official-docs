# Evidence probe: 2 passes in ONE program, to compare with train.py + resume.py
import torch

from common import NeuralNetwork, test_accuracy, train_one_epoch

torch.manual_seed(1729)
model = NeuralNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, 3):
    loss = train_one_epoch(model, optimizer)
    print(f"after epoch {epoch}: test accuracy {test_accuracy(model):.1f}%  last loss {loss:.4f}")
