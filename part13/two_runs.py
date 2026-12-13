import torch
from torch import nn
from torch.utils.data import DataLoader
from fashion import NeuralNetwork, get_data, train_one_epoch, evaluate

train_data, test_data = get_data()


def one_run(seed=None):
    if seed is not None:
        torch.manual_seed(seed)                  # fix every random choice
    model = NeuralNetwork()                      # random starting knobs
    loader = DataLoader(train_data, batch_size=64, shuffle=True)  # random order
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    train_one_epoch(model, loader, loss_fn, optimizer)
    _, acc = evaluate(model, DataLoader(test_data, batch_size=64), loss_fn)
    return acc


print(f"no seed,   run 1: {one_run():.2%}")
print(f"no seed,   run 2: {one_run():.2%}")
print(f"seed 1729, run 1: {one_run(1729):.2%}")
print(f"seed 1729, run 2: {one_run(1729):.2%}")
