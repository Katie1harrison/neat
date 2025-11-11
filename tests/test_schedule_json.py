from neat.scheduler import CNOTGate, GateLayer, Schedule, ScheduleInfo


def test_schedule_json_roundtrip() -> None:
    gate1 = CNOTGate(0, 1)
    gate2 = CNOTGate(2, 3)
    layer1 = GateLayer([gate1])
    layer2 = GateLayer([gate2])
    sched = Schedule([layer1, layer2])
    info = ScheduleInfo(full_schedule=sched, x_schedule=sched, z_schedule=sched)

    data = info.to_json()
    loaded = ScheduleInfo.from_json(data)

    assert loaded == info
