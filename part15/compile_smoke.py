import torch, sys
print(sys.version.split()[0], torch.__version__)
def foo(x, y):
    return torch.sin(x) + torch.cos(y)
opt = torch.compile(foo)
torch.manual_seed(1729)
x, y = torch.randn(3, 3), torch.randn(3, 3)
print(torch.allclose(opt(x, y), foo(x, y)))
print("compile on CPU works")
