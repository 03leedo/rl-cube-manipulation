"""Historical one-axis checks at the 12/12 bench pose. Offline replay only."""
import time


class GripperCheck:
    direction = 1
    axis = "gripper"
    target = 2459
    writer = "gripper_step"
    reference = dict(shoulder_pan=2059, shoulder_lift=997, elbow_flex=3092,
                     wrist_flex=2493, wrist_roll=3063, gripper=2387)

    def __init__(self, bus):
        self.bus = bus
        self.goal = None
        self.done = False

    def step(self):
        if self.done:
            raise RuntimeError("one shot already consumed")
        now = time.monotonic()
        rows = self.bus.inspect_hold()
        if set(rows) != set(self.reference):
            raise RuntimeError("unexpected joints")
        for name, (mode, torque, goal, actual) in rows.items():
            active = name == self.axis and self.goal is not None
            if mode or torque != int(active):
                raise RuntimeError(f"unexpected mode or torque: {name}")
            if active:
                if goal != self.goal or not min(self.start, goal)-4 <= actual <= max(self.start, goal)+4:
                    raise RuntimeError(f"unexpected {self.axis} feedback {actual=} {goal=}")
            elif abs(actual - self.reference[name]) > 6:
                raise RuntimeError(f"pose changed: {name}")
        actual = rows[self.axis][3]
        if self.goal is None:
            self.start = self.goal = actual
            self.started = self.last = now
            getattr(self.bus, self.writer)(actual)
        elif now - self.started > 4 or now - self.last > 0.25:
            raise RuntimeError(f"timeout {self.axis=} {actual=} {self.goal=} elapsed={now-self.started:.3f} since_step={now-self.last:.3f}")
        elif now - self.last >= 0.05:
            lag = self.direction * (self.goal - actual)
            if abs(lag) > 9:
                raise RuntimeError(f"tracking error {actual=} target={self.goal}")
            # Only the gripper can advance by a reduced increment.
            # Preserve the original wrist pause and the nine-tick ceiling.
            advance = min(3, 9 - lag)
            if advance <= 0 or (self.axis != "gripper" and advance < 3):
                return None
            self.last = now
            if self.goal == self.target:
                if abs(actual - self.goal) <= 4:
                    return actual
            else:
                self.goal += self.direction * min(advance, abs(self.target - self.goal))
                getattr(self.bus, self.writer)(self.goal)
        return None

    def stop(self):
        self.done = True
        self.bus.disable_torque()
        rows = self.bus.inspect_hold()
        if any(row[1] for row in rows.values()):
            raise RuntimeError("torque release not confirmed")
        return rows


class WristCheck(GripperCheck):
    """One positive 34-tick wrist roll from the measured pose."""
    axis = "wrist_roll"
    target = 3067
    writer = "wrist_step"
    reference = dict(GripperCheck.reference, wrist_roll=3033, gripper=2376)

    def step(self):
        if self.goal is None and abs(self.bus.inspect_hold()[self.axis][3] - 3033) > 1:
            raise RuntimeError("wrist start changed")
        return super().step()


class WristReturnCheck(GripperCheck):
    """Single reverse roll from the recorded open-gripper pose."""
    axis = "wrist_roll"
    direction = -1
    target = 2950
    writer = "wrist_return_step"
    reference = dict(GripperCheck.reference, shoulder_pan=2060, gripper=2451)
