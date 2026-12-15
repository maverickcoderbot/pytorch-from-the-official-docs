from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator("runs/clothes"); ea.Reload()
for tag in ea.Tags()["scalars"]:
    print(tag, [(e.step, round(e.value, 4)) for e in ea.Scalars(tag)])
