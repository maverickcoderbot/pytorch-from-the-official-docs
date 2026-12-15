# The official torch.compile "Demonstrating Speedups" example
# (docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html), with a seed.
import numpy as np
import torch

torch.manual_seed(1729)


def foo3(x):
    y = x + 1
    z = torch.nn.functional.relu(y)
    u = z * 2
    return u


opt_foo3 = torch.compile(foo3)


# Time on the GPU with CUDA events (the tutorial's method)
def timed(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end) / 1000


inp = torch.randn(4096, 4096).cuda()
print("compile (first call):", timed(lambda: opt_foo3(inp))[1])
print("eager (first call):  ", timed(lambda: foo3(inp))[1])

eager_times = [timed(lambda: foo3(inp))[1] for _ in range(10)]
compile_times = [timed(lambda: opt_foo3(inp))[1] for _ in range(10)]
eager_med = np.median(eager_times)
compile_med = np.median(compile_times)
print(f"eager median: {eager_med:.6f} s, compile median: {compile_med:.6f} s, "
      f"speedup: {eager_med / compile_med:.2f}x")
