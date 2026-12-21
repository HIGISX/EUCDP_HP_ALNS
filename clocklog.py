"""Process CPU clock and strict incumbent improvements for one serial run."""
import time

events = None


def begin():
    global start, events, stage, solution
    events = []
    stage = 'start'
    solution = None
    start = time.process_time()


def record(routes, uavs, cost):
    global solution
    if events is None:
        return
    t = time.process_time() - start
    if not events or cost < events[-1][1] - 1e-09:
        solution = ([list(r) for r in routes], list(uavs))
        events.append((t, float(cost), stage, solution))
