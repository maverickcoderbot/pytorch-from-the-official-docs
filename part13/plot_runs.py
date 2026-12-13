# Read the TensorBoard event files back and draw them (no smoothing)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, color in [("constant", "tab:orange"), ("steplr", "tab:blue")]:
    events = EventAccumulator(f"runs/{name}")
    events.Reload()
    for ax, tag in zip(axes, ["loss/val", "accuracy/val"]):
        points = events.Scalars(tag)
        ax.plot([p.step for p in points], [p.value for p in points],
                marker="o", color=color, label=name)
        ax.set_title(tag)
        ax.set_xlabel("epoch")
    print(name, "val acc:", [round(p.value, 4) for p in events.Scalars("accuracy/val")])
for ax in axes:
    ax.legend()
fig.savefig("runs.png", dpi=150, bbox_inches="tight")
print("saved runs.png")
