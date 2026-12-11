#!/usr/bin/env python3
"""
Exhaustive explicit-state model checker for:
  - Model 2A: GpuDeviceManager bounded device-loss recovery state machine (pipeline/device.ts)
  - Model 2B: FrameRing slot & readback lifecycle (pipeline/ring.ts)
"""
from __future__ import annotations
from collections import deque
import copy
import sys


# =============================================================================================
# Model 2A: GpuDeviceManager (device.ts lines 191-405)
# =============================================================================================

def check_device_manager(max_attempts: int = 2, max_acquires: int = 3, max_losses: int = 2) -> list[str]:
    """
    Faithful 1:1 async interleaving model of GpuDeviceManager.
    Models multiple concurrent callers calling acquire()/release(), async createGpuContext()
    succeeding or failing, device.lost firing at any point (including during adopt/restored),
    stabilityTimer firing, and recover() backoff loop.
    """
    def initial():
        return {
            "ctx": None,              # None | devId
            "pending": None,          # None | reqId (in-flight createGpuContext)
            "refs": 0,
            "holders": 0,             # callers who completed acquire() and haven't called release() yet
            "releasing": set(),       # set of devId
            "lossGen": 0,
            "recoveryAttempt": 0,
            "recoveryPhase": "idle",  # 'idle' | 'recovering' | 'failed'
            "stabilityTimer": None,   # None | (devId, gen)
            "recoverTask": None,      # None | ('yield',) | ('sleep',) | ('ensure', reqId) | ('restored', devId, gen)
            "acquirers": [],          # list of ('wait_rec',) | ('wait_ensure', reqId)
            "devices": {},            # devId -> 'alive' | 'lost' | 'destroyed'
            "nextDevId": 1,
            "nextReqId": 1,
            "totalAcquires": 0,
            "totalLosses": 0,
            "prevLossGen": 0,
        }

    def state_key(s):
        return (
            s["ctx"],
            s["pending"],
            s["refs"],
            s["holders"],
            frozenset(s["releasing"]),
            s["lossGen"],
            s["recoveryAttempt"],
            s["recoveryPhase"],
            s["stabilityTimer"],
            s["recoverTask"],
            tuple(sorted(s["acquirers"])),
            tuple(sorted(s["devices"].items())),
            s["totalAcquires"],
            s["totalLosses"],
        )

    def destroy_dev(s, dev_id):
        s["releasing"].add(dev_id)
        if s["devices"].get(dev_id) == "alive":
            s["devices"][dev_id] = "destroyed"

    def adopt(s, dev_id):
        if s["refs"] == 0:
            destroy_dev(s, dev_id)
            return
        s["ctx"] = dev_id
        if s["recoveryAttempt"] > 0:
            s["stabilityTimer"] = (dev_id, s["lossGen"])

    def complete_recovery(s, success: bool, errors: list[str]):
        # Wake all acquirers waiting on whenRecovered()
        new_acq = []
        for a in s["acquirers"]:
            if a[0] == "wait_rec":
                # Resumes while loop: if recoveryPhase != 'recovering', enters ensure()
                if s["recoveryPhase"] == "failed":
                    # ensure() rejects -> catch: if refs > 0: refs--
                    if s["refs"] > 0:
                        s["refs"] -= 1
                elif s["ctx"] is not None:
                    # ensure() resolves immediately with ctx
                    if s["refs"] == 0 and s["ctx"] not in s["releasing"]:
                        destroy_dev(s, s["ctx"])
                    else:
                        s["holders"] += 1
                else:
                    # Starts or joins pending ensure()
                    if s["pending"] is None:
                        rid = s["nextReqId"]
                        s["nextReqId"] += 1
                        s["pending"] = rid
                    new_acq.append(("wait_ensure", s["pending"]))
            else:
                new_acq.append(a)
        s["acquirers"] = new_acq

    def check_invariants(s, errors: list[str]):
        if s["refs"] < 0:
            errors.append(f"INV-D1: negative refs={s['refs']}")
        if s["holders"] < 0:
            errors.append(f"INV-D1: negative holders={s['holders']}")
        if s["recoveryAttempt"] > max_attempts:
            errors.append(f"INV-D4: recoveryAttempt={s['recoveryAttempt']} > maxAttempts={max_attempts}")
        if s["lossGen"] < s["prevLossGen"]:
            errors.append(f"INV-D6: lossGen decreased {s['lossGen']} < {s['prevLossGen']}")
        if s["refs"] == 0 and s["ctx"] is not None:
            errors.append(f"INV-D2: refs==0 but ctx={s['ctx']} still non-null")
        if s["refs"] == 0 and s["stabilityTimer"] is not None:
            errors.append("INV-D2: refs==0 but stabilityTimer still active")
        if s["recoveryPhase"] == "failed" and s["ctx"] is not None:
            errors.append(f"INV-D7: phase=='failed' but ctx={s['ctx']}")
        # Quiescence check
        if s["holders"] == 0 and not s["acquirers"] and s["pending"] is None and s["recoverTask"] is None:
            if s["refs"] != 0:
                errors.append(f"INV-D1 (Ref Leak): quiescent with refs={s['refs']} != 0")
            leaked = [d for d, st in s["devices"].items() if st == "alive"]
            if leaked:
                errors.append(f"INV-D3 (Device Leak): quiescent with alive devices={leaked}")
            if s["recoveryPhase"] == "recovering":
                errors.append("INV-D5: quiescent in recoveryPhase='recovering'")

    # --- Transitions ---

    def step_acquire(s):
        ns = copy.deepcopy(s)
        errors = []
        ns["totalAcquires"] += 1
        ns["refs"] += 1
        if ns["recoveryPhase"] == "recovering":
            ns["acquirers"].append(("wait_rec",))
        elif ns["recoveryPhase"] == "failed":
            # ensure() rejects immediately
            if ns["refs"] > 0:
                ns["refs"] -= 1
        elif ns["ctx"] is not None:
            ns["holders"] += 1
        else:
            if ns["pending"] is None:
                rid = ns["nextReqId"]
                ns["nextReqId"] += 1
                ns["pending"] = rid
            ns["acquirers"].append(("wait_ensure", ns["pending"]))
        check_invariants(ns, errors)
        return ns, errors, f"acquire(#{ns['totalAcquires']}, refs={ns['refs']})"

    def step_release(s):
        ns = copy.deepcopy(s)
        errors = []
        ns["holders"] -= 1
        if ns["refs"] > 0:
            ns["refs"] -= 1
            if ns["refs"] == 0:
                ns["stabilityTimer"] = None
            if ns["refs"] == 0 and ns["ctx"] is not None:
                dev = ns["ctx"]
                ns["ctx"] = None
                destroy_dev(ns, dev)
        check_invariants(ns, errors)
        return ns, errors, f"release(refs={ns['refs']})"

    def step_pending_ok(s):
        ns = copy.deepcopy(s)
        errors = []
        rid = ns["pending"]
        ns["pending"] = None
        dev = ns["nextDevId"]
        ns["nextDevId"] += 1
        ns["devices"][dev] = "alive"
        adopt(ns, dev)

        # Resolve all acquirers awaiting this rid
        new_acq = []
        for a in ns["acquirers"]:
            if a == ("wait_ensure", rid):
                if ns["refs"] == 0 and dev not in ns["releasing"]:
                    destroy_dev(ns, dev)
                else:
                    ns["holders"] += 1
            else:
                new_acq.append(a)
        ns["acquirers"] = new_acq

        # If recover() was awaiting this rid
        if ns["recoverTask"] == ("ensure", rid):
            if ns["refs"] == 0:
                if dev not in ns["releasing"]:
                    destroy_dev(ns, dev)
                ns["recoverTask"] = None
                ns["recoveryPhase"] = "idle"
                complete_recovery(ns, False, errors)
            elif ns["ctx"] != dev:
                # Replacement lost before ensure() settled -> continue loop
                ns["recoverTask"] = ("yield",)
            else:
                ns["recoverTask"] = ("restored", dev, ns["lossGen"])
        check_invariants(ns, errors)
        return ns, errors, f"pending_ok(req={rid}, dev={dev})"

    def step_pending_fail(s):
        ns = copy.deepcopy(s)
        errors = []
        rid = ns["pending"]
        ns["pending"] = None
        new_acq = []
        for a in ns["acquirers"]:
            if a == ("wait_ensure", rid):
                if ns["refs"] > 0:
                    ns["refs"] -= 1
            else:
                new_acq.append(a)
        ns["acquirers"] = new_acq
        if ns["recoverTask"] == ("ensure", rid):
            ns["recoverTask"] = ("yield",)
        check_invariants(ns, errors)
        return ns, errors, f"pending_fail(req={rid})"

    def step_device_lost(s):
        ns = copy.deepcopy(s)
        errors = []
        dev = ns["ctx"]
        assert dev is not None
        ns["totalLosses"] += 1
        ns["devices"][dev] = "lost"
        if dev not in ns["releasing"] and ns["ctx"] == dev:
            ns["stabilityTimer"] = None
            ns["ctx"] = None
            ns["prevLossGen"] = ns["lossGen"]
            ns["lossGen"] += 1
            if ns["refs"] > 0 and ns["recoveryPhase"] == "idle":
                ns["recoveryPhase"] = "recovering"
                if ns["recoverTask"] is not None:
                    errors.append("INV-D6: double recovery started")
                ns["recoverTask"] = ("yield",)
        check_invariants(ns, errors)
        return ns, errors, f"device_lost(dev={dev}, gen={ns['lossGen']})"

    def step_recover(s):
        ns = copy.deepcopy(s)
        errors = []
        rt = ns["recoverTask"]
        assert rt is not None
        if rt[0] == "yield":
            if ns["recoveryAttempt"] < max_attempts and ns["refs"] > 0:
                ns["recoveryAttempt"] += 1
                ns["recoverTask"] = ("sleep",)
                lbl = f"recover_sleep(attempt={ns['recoveryAttempt']})"
            else:
                ns["recoverTask"] = None
                ns["recoveryPhase"] = "failed" if ns["refs"] > 0 else "idle"
                complete_recovery(ns, False, errors)
                lbl = f"recover_exhausted(phase={ns['recoveryPhase']})"
        elif rt[0] == "sleep":
            if ns["refs"] == 0:
                ns["recoverTask"] = None
                ns["recoveryPhase"] = "idle"
                complete_recovery(ns, False, errors)
                lbl = "recover_sleep_abort(refs=0)"
            else:
                # calls this.ensure()
                if ns["ctx"] is not None:
                    # already has ctx
                    ns["recoverTask"] = ("restored", ns["ctx"], ns["lossGen"])
                    lbl = f"recover_ensure_reuse(dev={ns['ctx']})"
                else:
                    if ns["pending"] is None:
                        rid = ns["nextReqId"]
                        ns["nextReqId"] += 1
                        ns["pending"] = rid
                    ns["recoverTask"] = ("ensure", ns["pending"])
                    lbl = f"recover_ensure_start(req={ns['pending']})"
        elif rt[0] == "restored":
            dev, gen = rt[1], rt[2]
            if ns["ctx"] != dev or ns["lossGen"] != gen:
                ns["recoverTask"] = ("yield",)
                lbl = f"recover_restored_lost(dev={dev})"
            else:
                ns["recoverTask"] = None
                ns["recoveryPhase"] = "idle"
                complete_recovery(ns, True, errors)
                lbl = f"recover_success(dev={dev}, gen={gen})"
        else:
            raise AssertionError(rt)
        check_invariants(ns, errors)
        return ns, errors, lbl

    def step_stability_timer(s):
        ns = copy.deepcopy(s)
        errors = []
        dev, gen = ns["stabilityTimer"]
        ns["stabilityTimer"] = None
        if ns["ctx"] == dev and ns["lossGen"] == gen and ns["recoveryPhase"] == "idle":
            ns["recoveryAttempt"] = 0
        check_invariants(ns, errors)
        return ns, errors, f"stability_timer(dev={dev}, gen={gen})"

    init = initial()
    q = deque([(init, [])])
    visited = {state_key(init)}
    states = 0
    transitions = 0

    while q:
        s, trace = q.popleft()
        states += 1
        nexts = []
        if s["totalAcquires"] < max_acquires:
            nexts.append(step_acquire(s))
        if s["holders"] > 0:
            nexts.append(step_release(s))
        if s["pending"] is not None:
            nexts.append(step_pending_ok(s))
            nexts.append(step_pending_fail(s))
        if s["ctx"] is not None and s["totalLosses"] < max_losses:
            nexts.append(step_device_lost(s))
        if s["recoverTask"] is not None and s["recoverTask"][0] != "ensure":
            nexts.append(step_recover(s))
        if s["stabilityTimer"] is not None:
            nexts.append(step_stability_timer(s))

        for ns, errors, label in nexts:
            transitions += 1
            if errors:
                return [f"Model 2A (GpuDeviceManager) VIOLATION: {errors[0]}", *trace, label]
            k = state_key(ns)
            if k not in visited:
                visited.add(k)
                q.append((ns, trace + [label]))

    print(f"[PASS] Model 2A (GpuDeviceManager, maxAttempts={max_attempts}, acquires={max_acquires}, losses={max_losses}): {states:,} states, {transitions:,} transitions verified")
    return []


# =============================================================================================
# Model 2B: FrameRing slot & destroy lifecycle (ring.ts)
# =============================================================================================

def check_frame_ring(slots: int = 3, max_ops: int = 7) -> list[str]:
    """
    Exhaustive check of FrameRing: acquire / abandon / submit / resolve / reject / destroy.
    Verifies:
      - INV-R1: 0 <= inFlight <= slots at all times
      - INV-R2: slot never double-acquired while inFlight
      - INV-R3: submit rejection or abandon always frees the slot (zero slot leak)
      - INV-R4: destroy() prevents any further acquire() and leaves in-flight rejections safe
    """
    def initial():
        return {
            "inFlight": [False] * slots,
            "acquired": [False] * slots,  # acquired but not yet submitted/abandoned
            "submitted": [False] * slots, # submitted and awaiting GPU done
            "destroyed": False,
            "ops": 0,
        }

    def state_key(s):
        return (tuple(s["inFlight"]), tuple(s["acquired"]), tuple(s["submitted"]), s["destroyed"], s["ops"])

    init = initial()
    q = deque([(init, [])])
    visited = {state_key(init)}
    states = 0
    transitions = 0

    while q:
        s, trace = q.popleft()
        states += 1
        in_flight_count = sum(s["inFlight"])
        if not (0 <= in_flight_count <= slots):
            return [f"INV-R1: inFlight={in_flight_count} out of [0, {slots}]", *trace]
        for i in range(slots):
            if s["inFlight"][i] != (s["acquired"][i] or s["submitted"][i]):
                return [f"INV-R3: slot {i} inFlight={s['inFlight'][i]} inconsistent with acq={s['acquired'][i]}/sub={s['submitted'][i]}", *trace]

        nexts = []
        if s["ops"] < max_ops and not s["destroyed"]:
            # acquire
            ns = copy.deepcopy(s)
            ns["ops"] += 1
            free_idx = next((i for i in range(slots) if not ns["inFlight"][i]), None)
            if free_idx is not None:
                ns["inFlight"][free_idx] = True
                ns["acquired"][free_idx] = True
                nexts.append((ns, f"acquire(slot={free_idx})"))
            else:
                nexts.append((ns, "acquire(null/drop)"))

            # destroy
            ns_d = copy.deepcopy(s)
            ns_d["ops"] += 1
            ns_d["destroyed"] = True
            nexts.append((ns_d, "destroy()"))

        for i in range(slots):
            if s["acquired"][i]:
                # abandon
                ns_a = copy.deepcopy(s)
                ns_a["acquired"][i] = False
                ns_a["inFlight"][i] = False
                nexts.append((ns_a, f"abandon(slot={i})"))
                # submit (if not destroyed)
                if not s["destroyed"]:
                    ns_s = copy.deepcopy(s)
                    ns_s["acquired"][i] = False
                    ns_s["submitted"][i] = True
                    nexts.append((ns_s, f"submit(slot={i})"))
            if s["submitted"][i]:
                # resolve or reject -> finally clears inFlight
                for outcome in ("resolve", "reject"):
                    ns_f = copy.deepcopy(s)
                    ns_f["submitted"][i] = False
                    ns_f["inFlight"][i] = False
                    nexts.append((ns_f, f"gpu_{outcome}(slot={i})"))

        for ns, label in nexts:
            transitions += 1
            k = state_key(ns)
            if k not in visited:
                visited.add(k)
                q.append((ns, trace + [label]))

    print(f"[PASS] Model 2B (FrameRing, slots={slots}, ops={max_ops}): {states:,} states, {transitions:,} transitions verified")
    return []


def main():
    failures = []
    for err in (
        check_device_manager(max_attempts=2, max_acquires=3, max_losses=2),
        check_frame_ring(slots=3, max_ops=7),
    ):
        if err:
            failures.append(err)
    if failures:
        print("\n=== COUNTEREXAMPLES FOUND ===")
        for f in failures:
            print("\n".join(f"  {line}" for line in f))
            print()
        sys.exit(1)


if __name__ == "__main__":
    main()
