import torch
from torch import nn

loss_fn = nn.CrossEntropyLoss()
answer = torch.tensor([0])                      # the right answer is class 0

for name, logits in [
    ("sure and right", torch.tensor([[4.0, 0.0, 0.0]])),
    ("no idea       ", torch.tensor([[0.0, 0.0, 0.0]])),
    ("sure and wrong", torch.tensor([[0.0, 4.0, 0.0]])),
]:
    chances = torch.softmax(logits, dim=1)
    loss = loss_fn(logits, answer)
    print(name, "chances:", chances, "loss:", loss)
