from dataclasses import dataclass


PROTOCOL = 1
BUCKETS = (1, 2, 4, 8)


@dataclass(frozen=True)
class DFlyPhasePlan:
    epoch: int
    phase: str
    role: str
    counts: tuple[int, ...]
    bucket: int | None
    reason: str | None = None

    @property
    def is_seed_graph(self):
        return self.phase == "SEED"


def bucket_mask(buckets):
    return sum(1 << i for i, value in enumerate(BUCKETS) if value in buckets)


def plan_phase(rows, rank):
    epochs = {row[4] for row in rows}
    if len(epochs) != 1 or any(row[5] != PROTOCOL for row in rows):
        raise RuntimeError("DFLY seed phase protocol/epoch mismatch")
    epoch = rows[0][4]
    seeds = tuple(row[0] for row in rows)
    verify = tuple(row[1] for row in rows)
    if any(seeds) and not (any(row[3] for row in rows) and any(verify)):
        mask = rows[0][2]
        for row in rows[1:]:
            mask &= row[2]
        bucket = next((b for i, b in enumerate(BUCKETS)
                       if mask & (1 << i) and b >= max(seeds)), None)
        if bucket is not None:
            return DFlyPhasePlan(epoch, "SEED", "SEED" if seeds[rank] else "SEED_IDLE", seeds, bucket)
        counts = tuple(s or v for s, v in zip(seeds, verify))
        return DFlyPhasePlan(epoch, "LEGACY", "SEED" if seeds[rank] else "VERIFY" if verify[rank] else "IDLE", counts, None, "seed_graph_unavailable")
    return DFlyPhasePlan(epoch, "NORMAL", "VERIFY" if verify[rank] else "IDLE", verify, None)


class SeedStateOwnership:
    def __init__(self):
        self.slots = {}
        self.generation = 0

    def claim(self, owners):
        lease = []
        for slot, owner in owners:
            self.generation += 1
            entry = (owner, self.generation, False)
            self.slots[slot] = entry
            lease.append((slot, owner, self.generation))
        return tuple(lease)

    def publish(self, lease):
        for slot, owner, generation in lease:
            if self.slots.get(slot) != (owner, generation, False):
                raise RuntimeError("DFLY seed state lease was reused before publish")
        for slot, owner, generation in lease:
            self.slots[slot] = (owner, generation, True)

    def require_ready(self, owners):
        for slot, owner in owners:
            entry = self.slots.get(slot)
            if entry is None or entry[0] != owner or not entry[2]:
                raise RuntimeError("DFLY draft state is not ready for this request slot")
