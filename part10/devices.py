import torch

print("accelerator available:", torch.accelerator.is_available())
print("current accelerator:  ", torch.accelerator.current_accelerator())
print("GPU name:             ", torch.cuda.get_device_name(0))

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print("device:", device)

x = torch.ones(2, 3)
print("x lives on:", x.device)
x_gpu = x.to(device)
print("x_gpu lives on:", x_gpu.device)
print("x lives on:", x.device, "(still: .to() returns a copy for tensors)")
