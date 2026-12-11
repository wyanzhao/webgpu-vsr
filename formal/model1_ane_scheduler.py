#!/usr/bin/env python3
"""
Exhaustive explicit-state model checker for:
  - Model 1A: VFG-OFF Depth-3 ANE Scheduler (session.ts: ingestAne / pumpAne / drainAneReady / flushAne)
  - Model 1B: Hybrid VFG (GPU) + VSR (ANE) Depth-3 Scheduler (session.ts: encodeAndSubmitVfgAne /
              pumpAneVfg / launchAneVfgJob / completeAneVfgReal / onMidpointRafAne / flushVfg / flushAne)

Models every GPU buffer (source slots, interp slots, x0/readback, d3) and every async interleaving
(rVFC normal, rVFC hardBypass, out-of-order ANE completions, rAF midpoint timing, flush).
Prints minimal BFS counterexample traces for any invariant violation.
"""
from __future__ import annotations
from collections import deque
import copy
import sys


# =============================================================================================
# Model 1A: VFG-OFF Depth-3 ANE Scheduler
# =============================================================================================

def check_vfg_off_ane(max_in_flight: int, max_frames: int = 5, max_flushes: int = 2) -> list[str]:
    slot_count = 4 if max_in_flight >= 3 else (3 if max_in_flight == 2 else 2)

    def initial():
        return {
            "aneEpoch": 0,
            "aneIssueSeq": 0,
            "aneNextPresentSeq": 1,
            "aneNextSlot": 0,
            "aneInFlight": [None, None, None],  # None | (source, d3Slot, seq, epoch, frameId, running_bool)
            "aneSlotBusy": [False, False, False],  # ComposedPipeline.aneSlotBusy
            "anePending": None,  # None | (slot, epoch, frameId, preEncodedSlot)
            "aneReady": [],  # list of (seq, epoch, slot, d3Slot, frameId)
            "srcContent": [None] * slot_count,
            "x0Content": [None, None, None],
            "d3Content": [None, None, None],
            "nextFrame": 1,
            "flushes": 0,
            "lastPresented": 0,
            "lastPresentedEpoch": 0,
        }

    def state_key(s):
        return (
            s["aneEpoch"],
            s["aneIssueSeq"],
            s["aneNextPresentSeq"],
            s["aneNextSlot"],
            tuple(s["aneInFlight"]),
            tuple(s["aneSlotBusy"]),
            s["anePending"],
            tuple(s["aneReady"]),
            tuple(s["srcContent"]),
            tuple(s["x0Content"]),
            tuple(s["d3Content"]),
            s["nextFrame"],
            s["flushes"],
            s["lastPresented"],
        )

    def is_src_in_flight(s, src):
        return any(x is not None and x[0] == src for x in s["aneInFlight"])

    def pump(s, errors):
        job = s["anePending"]
        if job is None:
            return
        slot, epoch, fid, pre_slot = job
        if epoch != s["aneEpoch"]:
            s["anePending"] = None
            return
        d3 = None
        pre_encoded = False
        if pre_slot is not None and pre_slot < max_in_flight and s["aneInFlight"][pre_slot] is None:
            d3 = pre_slot
            pre_encoded = True
        else:
            for i in range(max_in_flight):
                if s["aneInFlight"][i] is None:
                    d3 = i
                    break
        if d3 is None:
            return
        s["anePending"] = None
        if s["aneSlotBusy"][d3]:
            errors.append(f"INV-3: aneRunNetwork called on busy d3Slot={d3} for frame={fid}")
            return
        if pre_encoded:
            if s["x0Content"][d3] != fid:
                errors.append(
                    f"INV-4: preEncoded x0[{d3}] holds frame {s['x0Content'][d3]}, expected {fid}"
                )
        else:
            # Non-preEncoded runs fold_pack now
            if s["srcContent"][slot] != fid:
                errors.append(
                    f"INV-4: fold_pack reads src[{slot}]={s['srcContent'][slot]}, expected {fid}"
                )
            s["x0Content"][d3] = s["srcContent"][slot]
        s["aneIssueSeq"] += 1
        seq = s["aneIssueSeq"]
        s["aneInFlight"][d3] = (slot, d3, seq, s["aneEpoch"], fid, True)
        s["aneSlotBusy"][d3] = True

    def drain_ready(s, errors):
        while s["aneReady"]:
            idx = next((i for i, e in enumerate(s["aneReady"]) if e[0] == s["aneNextPresentSeq"]), -1)
            if idx == -1:
                return
            seq, epoch, slot, d3, fid = s["aneReady"].pop(idx)
            s["aneNextPresentSeq"] += 1
            if epoch == s["aneEpoch"]:
                if s["srcContent"][slot] != fid or s["d3Content"][d3] != fid:
                    errors.append(
                        f"INV-4: torn present frame={fid}, src[{slot}]={s['srcContent'][slot]}, d3[{d3}]={s['d3Content'][d3]}"
                    )
                if fid <= s["lastPresented"]:
                    errors.append(f"INV-5: non-monotonic present {fid} after {s['lastPresented']}")
                if epoch < s["aneEpoch"]:
                    errors.append(f"INV-6: stale epoch present {epoch} < {s['aneEpoch']}")
                s["lastPresented"] = fid
            cur = s["aneInFlight"][d3]
            if cur is not None and cur[2] == seq:
                s["aneInFlight"][d3] = None

    def step_ingest(s):
        ns = copy.deepcopy(s)
        errors = []
        fid = ns["nextFrame"]
        ns["nextFrame"] += 1
        target = ns["aneNextSlot"] % slot_count
        for i in range(slot_count):
            cand = (ns["aneNextSlot"] + i) % slot_count
            if not is_src_in_flight(ns, cand):
                target = cand
                break
        if is_src_in_flight(ns, target):
            errors.append(f"INV-1: ingestAne overwrote in-flight src[{target}]")
        free_d3 = None
        if ns["anePending"] is None:
            for i in range(max_in_flight):
                if ns["aneInFlight"][i] is None:
                    free_d3 = i
                    break
        ns["srcContent"][target] = fid
        fuse = free_d3 is not None
        if fuse:
            if ns["aneSlotBusy"][free_d3]:
                errors.append(f"INV-2: encodeFoldPack on busy d3Slot={free_d3}")
            ns["x0Content"][free_d3] = fid
        ns["anePending"] = (target, ns["aneEpoch"], fid, free_d3 if fuse else None)
        ns["aneNextSlot"] = (target + 1) % slot_count
        pump(ns, errors)
        return ns, errors, f"rVFC(frame={fid}, target={target}, fuse={free_d3})"

    def step_finish(s, d3):
        ns = copy.deepcopy(s)
        errors = []
        slot, _, seq, epoch, fid, running = ns["aneInFlight"][d3]
        assert running
        # ANE finishes and writes d3[d3]
        ns["d3Content"][d3] = ns["x0Content"][d3]
        ns["aneSlotBusy"][d3] = False
        stale = epoch != ns["aneEpoch"]
        held = False
        if not stale:
            ns["aneInFlight"][d3] = (slot, d3, seq, epoch, fid, False)
            ns["aneReady"].append((seq, epoch, slot, d3, fid))
            held = True
            drain_ready(ns, errors)
        if not held:
            cur = ns["aneInFlight"][d3]
            if cur is not None and cur[2] == seq:
                ns["aneInFlight"][d3] = None
        pump(ns, errors)
        return ns, errors, f"ANE_Finish(d3={d3}, frame={fid}, seq={seq}, stale={stale})"

    def step_flush(s):
        ns = copy.deepcopy(s)
        errors = []
        ns["flushes"] += 1
        ns["aneEpoch"] += 1
        ns["anePending"] = None
        for seq, epoch, slot, d3, fid in ns["aneReady"]:
            cur = ns["aneInFlight"][d3]
            if cur is not None and cur[2] == seq:
                ns["aneInFlight"][d3] = None
        ns["aneReady"].clear()
        ns["aneNextPresentSeq"] = ns["aneIssueSeq"] + 1
        return ns, errors, f"Flush(epoch={ns['aneEpoch']})"

    init = initial()
    q = deque([(init, [])])
    visited = {state_key(init)}
    states = 0
    transitions = 0

    while q:
        s, trace = q.popleft()
        states += 1

        # Quiescence / liveness check: if nothing is running and no pending work can be pumped,
        # no slots may remain leaked.
        any_running = any(x is not None and x[5] for x in s["aneInFlight"])
        if not any_running:
            if any(s["aneSlotBusy"]):
                return [f"INV-7 (max={max_in_flight}): aneSlotBusy leaked when idle: {s['aneSlotBusy']}", *trace]
            if s["aneReady"]:
                return [f"INV-7 (max={max_in_flight}): aneReady stranded when nothing running: {s['aneReady']}", *trace]
            if any(x is not None for x in s["aneInFlight"]):
                return [f"INV-7 (max={max_in_flight}): aneInFlight leaked when idle: {s['aneInFlight']}", *trace]

        nexts = []
        if s["nextFrame"] <= max_frames:
            nexts.append(step_ingest(s))
        for d3 in range(max_in_flight):
            if s["aneInFlight"][d3] is not None and s["aneInFlight"][d3][5]:
                nexts.append(step_finish(s, d3))
        if s["flushes"] < max_flushes and (any_running or s["anePending"] is not None or s["aneReady"]):
            nexts.append(step_flush(s))

        for ns, errors, label in nexts:
            transitions += 1
            if errors:
                return [f"Model 1A (maxInFlight={max_in_flight}) VIOLATION: {errors[0]}", *trace, label]
            k = state_key(ns)
            if k not in visited:
                visited.add(k)
                q.append((ns, trace + [label]))

    print(f"[PASS] Model 1A (VFG-OFF ANE, maxInFlight={max_in_flight}): {states:,} states, {transitions:,} transitions verified")
    return []


# =============================================================================================
# Model 1B: Hybrid VFG (GPU) + VSR (ANE) Depth-3 Scheduler (exact 1:1 with session.ts)
# =============================================================================================

def check_hybrid_vfg_ane(max_in_flight: int, max_frames: int = 4, allow_bypass: bool = True, max_flushes: int = 1) -> list[str]:
    def real_d3_slot(src: int) -> int:
        return 2 if (max_in_flight >= 3 and src == 1) else 0

    def initial():
        return {
            "vfgPhase": "idle",  # 'idle' | 'primed' | 'steady'
            "vfgPrevSlot": 0,
            "vfgNextSlot": 1,
            "vfgNextInterpSlot": 0,
            "vfgInterpEpoch": 0,
            "aneEpoch": 0,
            "aneIssueSeq": 0,
            "aneNextSlot": 0,
            # aneInFlight[d3]: None | (source, d3Slot, seq, epoch, kind, vfgInterpEpoch, frameId, pairedInterp)
            "aneInFlight": [None, None, None],
            "aneSlotBusy": [False, False, False],
            "aneVfgPendingReal": None,
            "aneVfgPendingInterp": None,
            "aneVfgPendingPrefetch": None,
            # aneVfgPrefetched: None | dict(source, d3Slot, epoch, seq, ready, frameId, waitingReal)
            "aneVfgPrefetched": None,
            # aneVfgMidpoint: None | dict(source, interpEpoch, aneEpoch, aneReady, consumed, frameId)
            "aneVfgMidpoint": None,
            # aneVfgReadyInterp: None | dict(interpEpoch, aneEpoch, source, frameId)
            "aneVfgReadyInterp": None,
            "aneVfgLastRealEpoch": 0,
            "rafArmed": False,
            # Physical GPU buffers (store logical timestamp: 2*k for real frame k, 2*(k-1)+1 for midpoint)
            "slotContent": [None, None],
            "interpContent": [None, None],
            "x0Content": [None, None, None],
            "d3Content": [None, None, None],
            "nextFrame": 1,
            "flushes": 0,
            "bypasses": 0,
            "lastPresentedTs": 0,
            "lastPresentedEpoch": 0,
            "primedAnchorTs": None,
        }

    def freeze(obj):
        if isinstance(obj, dict):
            return tuple((k, freeze(v)) for k, v in sorted(obj.items()))
        if isinstance(obj, list):
            return tuple(freeze(v) for v in obj)
        return obj

    def state_key(s):
        return freeze(s)

    def is_src_in_flight(s, src):
        return any(x is not None and x["source"] == src for x in s["aneInFlight"])

    def get_src_content(s, src):
        if src in (0, 1):
            return s["slotContent"][src]
        return s["interpContent"][0 if src == "interp0" else 1]

    def present(s, source, d3, is_interp, expected_ts, epoch, errors):
        src_ts = get_src_content(s, source)
        d3_ts = s["d3Content"][d3]
        if src_ts != expected_ts or d3_ts != expected_ts:
            errors.append(
                f"INV-H4 (Torn Present): present(src={source}, d3={d3}, interp={is_interp}) expected ts={expected_ts}, got src={src_ts}, d3={d3_ts}"
            )
            return
        if epoch != s["aneEpoch"]:
            errors.append(f"INV-H6 (Stale Epoch): presented epoch={epoch} != current {s['aneEpoch']}")
            return
        if expected_ts < s["lastPresentedTs"]:
            errors.append(
                f"INV-H5 (Backward Time Order): presented ts={expected_ts} (interp={is_interp}) after lastPresentedTs={s['lastPresentedTs']}"
            )
            return
        if expected_ts == s["lastPresentedTs"]:
            if is_interp or s["primedAnchorTs"] != expected_ts:
                errors.append(
                    f"INV-H5 (Duplicate Present): presented ts={expected_ts} (interp={is_interp}) twice (primedAnchor={s['primedAnchorTs']})"
                )
                return
            s["primedAnchorTs"] = None
        s["lastPresentedTs"] = expected_ts
        s["lastPresentedEpoch"] = epoch

    def complete_real(s, source, d3, epoch, vfg_interp_epoch, paired_interp, expected_ts, errors):
        # Enforce strict monotonic real-frame order (prevents out-of-order Case 1 or stale Case 2 presents).
        if vfg_interp_epoch <= s["aneVfgLastRealEpoch"]:
            return
        mid = s["aneVfgMidpoint"]
        if mid is not None and not mid["consumed"] and mid["interpEpoch"] < vfg_interp_epoch:
            s["rafArmed"] = False
            mid["consumed"] = True
            s["aneVfgMidpoint"] = None
        s["aneVfgLastRealEpoch"] = max(s["aneVfgLastRealEpoch"], vfg_interp_epoch)
        if s["aneVfgReadyInterp"] is not None and s["aneVfgReadyInterp"]["interpEpoch"] < vfg_interp_epoch:
            s["aneVfgReadyInterp"] = None
        present(s, source, d3, False, expected_ts, epoch, errors)
        if errors:
            return
        if paired_interp is not None:
            ri = s["aneVfgReadyInterp"]
            already_ready = (
                ri is not None
                and ri["interpEpoch"] == paired_interp["interpEpoch"]
                and ri["aneEpoch"] == epoch
            )
            if already_ready:
                s["aneVfgReadyInterp"] = None
            s["aneVfgMidpoint"] = {
                "source": paired_interp["source"],
                "interpEpoch": paired_interp["interpEpoch"],
                "aneEpoch": epoch,
                "aneReady": already_ready,
                "consumed": False,
                "ts": paired_interp["ts"],
            }
            if max_in_flight == 1 and not already_ready:
                s["aneVfgPendingInterp"] = {
                    "kind": "interp",
                    "source": paired_interp["source"],
                    "d3Slot": 1,
                    "epoch": epoch,
                    "vfgInterpEpoch": paired_interp["interpEpoch"],
                    "preEncoded": False,
                    "ts": paired_interp["ts"],
                }
            s["rafArmed"] = True

    def launch_job(s, job, errors):
        if job["epoch"] != s["aneEpoch"]:
            pump(s, errors)
            return
        d3 = job["d3Slot"]
        if s["aneSlotBusy"][d3]:
            errors.append(f"INV-H2 (Busy d3Slot): launch {job['kind']} on busy d3Slot={d3}")
            return
        if job.get("preEncoded"):
            if s["x0Content"][d3] != job["ts"]:
                errors.append(
                    f"INV-H2 (Stale Pre-Encoded x0): launch {job['kind']} on d3={d3} expected x0 ts={job['ts']}, got {s['x0Content'][d3]}"
                )
                return
        else:
            src_ts = get_src_content(s, job["source"])
            if src_ts != job["ts"]:
                errors.append(
                    f"INV-H1 (Overwritten Source before fold_pack): launch {job['kind']} src={job['source']} expected ts={job['ts']}, got {src_ts}"
                )
                return
            s["x0Content"][d3] = src_ts

        # Check d3[1] protection invariant explicitly
        if d3 == 1:
            mid = s["aneVfgMidpoint"]
            if mid is not None and not mid["consumed"] and mid["aneReady"]:
                errors.append(f"INV-H3 (d3[1] Overwrite): launching on d3[1] while ready midpoint ts={mid['ts']} unconsumed")
                return
            if s["aneVfgReadyInterp"] is not None:
                errors.append(f"INV-H3 (d3[1] Overwrite): launching on d3[1] while readyInterp ts={s['aneVfgReadyInterp']['ts']} held")
                return

        s["aneIssueSeq"] += 1
        seq = s["aneIssueSeq"]
        s["aneInFlight"][d3] = {
            "source": job["source"],
            "d3Slot": d3,
            "seq": seq,
            "epoch": s["aneEpoch"],
            "kind": job["kind"],
            "vfgInterpEpoch": job["vfgInterpEpoch"],
            "pairedInterp": job.get("pairedInterp"),
            "ts": job["ts"],
        }
        s["aneSlotBusy"][d3] = True
        if job["kind"] == "prefetch" and job["source"] in (0, 1) and d3 in (0, 2):
            s["aneVfgPrefetched"] = {
                "source": job["source"],
                "d3Slot": d3,
                "epoch": s["aneEpoch"],
                "seq": seq,
                "ready": False,
                "ts": job["ts"],
                "waitingReal": None,
            }

    def pump(s, errors):
        def can_start_interp():
            job = s["aneVfgPendingInterp"]
            if job is None:
                return False
            if s["aneInFlight"][1] is not None:
                return False
            mid = s["aneVfgMidpoint"]
            ri = s["aneVfgReadyInterp"]
            if (
                (mid is not None and not mid["consumed"] and mid["aneReady"] and mid["interpEpoch"] != job["vfgInterpEpoch"])
                or (ri is not None and ri["interpEpoch"] != job["vfgInterpEpoch"])
            ):
                return False
            return True

        if max_in_flight == 1:
            if any(x is not None for x in s["aneInFlight"]):
                return
            if can_start_interp():
                job = s["aneVfgPendingInterp"]
                s["aneVfgPendingInterp"] = None
                launch_job(s, job, errors)
            elif s["aneVfgPendingReal"] is not None:
                job = s["aneVfgPendingReal"]
                s["aneVfgPendingReal"] = None
                launch_job(s, job, errors)
            return

        if s["aneVfgPendingReal"] is not None and s["aneInFlight"][s["aneVfgPendingReal"]["d3Slot"]] is None:
            job = s["aneVfgPendingReal"]
            s["aneVfgPendingReal"] = None
            launch_job(s, job, errors)
            if errors:
                return
        if can_start_interp():
            job = s["aneVfgPendingInterp"]
            s["aneVfgPendingInterp"] = None
            launch_job(s, job, errors)
            if errors:
                return
        if (
            max_in_flight >= 3
            and s["aneVfgPrefetched"] is None
            and s["aneVfgPendingPrefetch"] is not None
            and s["aneInFlight"][s["aneVfgPendingPrefetch"]["d3Slot"]] is None
        ):
            job = s["aneVfgPendingPrefetch"]
            s["aneVfgPendingPrefetch"] = None
            launch_job(s, job, errors)

    def step_rvfc(s, hard_bypass: bool, stay_idle: bool = False):
        ns = copy.deepcopy(s)
        errors = []
        fid = ns["nextFrame"]
        ns["nextFrame"] += 1
        ts = 2 * fid
        if hard_bypass:
            ns["bypasses"] += 1

        # Case 1: idle or hardBypass
        if ns["vfgPhase"] == "idle" or hard_bypass:
            if ns["vfgPhase"] != "idle":
                ns["aneEpoch"] += 1
                ns["aneVfgLastRealEpoch"] = 0
            ns["rafArmed"] = False
            ns["aneVfgMidpoint"] = None
            ns["aneVfgReadyInterp"] = None
            ns["aneVfgPendingPrefetch"] = None
            ns["aneVfgPrefetched"] = None
            pref = 1 if ns["aneNextSlot"] == 1 else 0
            alt = 0 if pref == 1 else 1
            if not is_src_in_flight(ns, pref):
                target = pref
            elif not is_src_in_flight(ns, alt):
                target = alt
            else:
                return ns, errors, f"rVFC_Case1_Drop(frame={fid}, bypass={hard_bypass})"
            target_d3 = real_d3_slot(target)
            fuse_direct = ns["aneInFlight"][target_d3] is None
            ns["slotContent"][target] = ts
            if fuse_direct:
                if ns["aneSlotBusy"][target_d3]:
                    errors.append(f"INV-H2: Case1 encodeFoldPack on busy d3={target_d3}")
                ns["x0Content"][target_d3] = ts
            ns["aneVfgPendingInterp"] = None
            ns["vfgInterpEpoch"] += 1
            ie = ns["vfgInterpEpoch"]
            ns["aneVfgPendingReal"] = {
                "kind": "real",
                "source": target,
                "d3Slot": target_d3,
                "epoch": ns["aneEpoch"],
                "vfgInterpEpoch": ie,
                "preEncoded": fuse_direct,
                "ts": ts,
                "pairedInterp": None,
            }
            ns["aneNextSlot"] = 1 if target == 0 else 0
            ns["vfgPrevSlot"] = target
            ns["vfgNextSlot"] = 1 if target == 0 else 0
            ns["vfgPhase"] = "idle" if stay_idle else "primed"
            ns["primedAnchorTs"] = None if stay_idle else ts
            pump(ns, errors)
            return ns, errors, f"rVFC_Case1(frame={fid}, target={target}, d3={target_d3}, bypass={hard_bypass})"

        # Case 2: Primed / Steady
        prev_slot = ns["vfgPrevSlot"]
        curr_slot = ns["vfgNextSlot"]
        if is_src_in_flight(ns, curr_slot):
            return ns, errors, f"rVFC_Case2_Drop(frame={fid}, currBusy={curr_slot})"
        if ns["aneVfgPrefetched"] is not None and ns["aneVfgPrefetched"]["source"] == curr_slot:
            ns["aneVfgPrefetched"] = None
        if ns["aneVfgPendingPrefetch"] is not None and ns["aneVfgPendingPrefetch"]["source"] == curr_slot:
            ns["aneVfgPendingPrefetch"] = None

        prev_d3 = real_d3_slot(prev_slot)
        curr_d3 = real_d3_slot(curr_slot)
        pf = ns["aneVfgPrefetched"]
        prefetch_matches_prev = (
            pf is not None and pf["source"] == prev_slot and pf["d3Slot"] == prev_d3 and pf["epoch"] == ns["aneEpoch"]
        )
        prefetch_ready = prefetch_matches_prev and pf["ready"]
        prefetch_in_flight = prefetch_matches_prev and not pf["ready"]
        ppf = ns["aneVfgPendingPrefetch"]
        pending_prefetch_matches_prev = (
            ppf is not None and ppf["source"] == prev_slot and ppf["d3Slot"] == prev_d3 and ppf["epoch"] == ns["aneEpoch"]
        )

        def interp_name(idx):
            return "interp0" if idx == 0 else "interp1"

        def interp_in_use(idx):
            nm = interp_name(idx)
            mid = ns["aneVfgMidpoint"]
            ri = ns["aneVfgReadyInterp"]
            return (
                is_src_in_flight(ns, nm)
                or (mid is not None and not mid["consumed"] and mid["source"] == nm)
                or (ri is not None and ri["source"] == nm)
            )

        interp_slot = ns["vfgNextInterpSlot"]
        if interp_in_use(interp_slot):
            alt = 1 if interp_slot == 0 else 0
            interp_slot = None if interp_in_use(alt) else alt

        mid = ns["aneVfgMidpoint"]
        d3_interp_protected = (
            ns["aneInFlight"][1] is not None
            or (mid is not None and not mid["consumed"] and mid["aneReady"])
            or ns["aneVfgReadyInterp"] is not None
        )
        fuse_interp = interp_slot is not None and max_in_flight >= 2 and not d3_interp_protected
        fuse_curr_prefetch = max_in_flight >= 3 and ns["aneInFlight"][curr_d3] is None
        fuse_prev_real = (
            not prefetch_ready
            and not prefetch_in_flight
            and not pending_prefetch_matches_prev
            and ns["aneInFlight"][prev_d3] is None
            and (not fuse_curr_prefetch or prev_d3 != curr_d3)
        )

        ns["vfgInterpEpoch"] += 1
        ie = ns["vfgInterpEpoch"]
        prev_ts = ns["slotContent"][prev_slot]
        interp_ts = prev_ts + 1  # midpoint between prev_ts (2*(k-1)) and ts (2*k)

        # GPU command encoder execution
        ns["slotContent"][curr_slot] = ts
        if interp_slot is not None:
            if interp_in_use(interp_slot):
                errors.append(f"INV-H1: encodeInterpolate overwrote in-use interp{interp_slot}")
            ns["interpContent"][interp_slot] = interp_ts
        if fuse_prev_real:
            if ns["aneSlotBusy"][prev_d3]:
                errors.append(f"INV-H2: fusePrevReal on busy d3={prev_d3}")
            ns["x0Content"][prev_d3] = prev_ts
        if fuse_interp:
            if ns["aneSlotBusy"][1]:
                errors.append("INV-H2: fuseInterp on busy d3=1")
            ns["x0Content"][1] = interp_ts
        if fuse_curr_prefetch:
            if ns["aneSlotBusy"][curr_d3]:
                errors.append(f"INV-H2: fuseCurrPrefetch on busy d3={curr_d3}")
            ns["x0Content"][curr_d3] = ts

        ns["vfgPrevSlot"] = curr_slot
        ns["vfgNextSlot"] = prev_slot
        ns["vfgPhase"] = "steady"
        if interp_slot is not None:
            ns["vfgNextInterpSlot"] = 1 if interp_slot == 0 else 0

        paired_interp = (
            {"source": interp_name(interp_slot), "interpEpoch": ie, "ts": interp_ts}
            if interp_slot is not None
            else None
        )

        if prefetch_ready:
            ns["aneVfgPrefetched"] = None
            ns["aneVfgPendingReal"] = None
            complete_real(ns, prev_slot, prev_d3, ns["aneEpoch"], ie, paired_interp, prev_ts, errors)
        elif prefetch_in_flight:
            ns["aneVfgPendingReal"] = None
            ns["aneVfgPrefetched"]["waitingReal"] = {
                "vfgInterpEpoch": ie,
                "pairedInterp": paired_interp,
                "ts": prev_ts,
            }
        else:
            prev_pre_encoded = fuse_prev_real
            if pending_prefetch_matches_prev:
                prev_pre_encoded = ns["aneVfgPendingPrefetch"]["preEncoded"]
                ns["aneVfgPendingPrefetch"] = None
            ns["aneVfgPrefetched"] = None
            ns["aneVfgPendingReal"] = {
                "kind": "real",
                "source": prev_slot,
                "d3Slot": prev_d3,
                "epoch": ns["aneEpoch"],
                "vfgInterpEpoch": ie,
                "preEncoded": prev_pre_encoded,
                "ts": prev_ts,
                "pairedInterp": paired_interp,
            }

        if paired_interp is not None and max_in_flight >= 2:
            ns["aneVfgPendingInterp"] = {
                "kind": "interp",
                "source": paired_interp["source"],
                "d3Slot": 1,
                "epoch": ns["aneEpoch"],
                "vfgInterpEpoch": ie,
                "preEncoded": fuse_interp,
                "ts": interp_ts,
            }
        if max_in_flight >= 3:
            ns["aneVfgPendingPrefetch"] = {
                "kind": "prefetch",
                "source": curr_slot,
                "d3Slot": curr_d3,
                "epoch": ns["aneEpoch"],
                "vfgInterpEpoch": 0,
                "preEncoded": fuse_curr_prefetch,
                "ts": ts,
            }
        if not errors:
            pump(ns, errors)
        return ns, errors, f"rVFC_Case2(frame={fid}, prev={prev_slot}[ts={prev_ts}], curr={curr_slot}[ts={ts}], interp={interp_slot})"

    def step_finish(s, d3):
        ns = copy.deepcopy(s)
        errors = []
        job = ns["aneInFlight"][d3]
        assert job is not None
        ns["d3Content"][d3] = ns["x0Content"][d3]
        ns["aneSlotBusy"][d3] = False
        stale = job["epoch"] != ns["aneEpoch"]
        if not stale:
            kind = job["kind"]
            if kind == "real":
                complete_real(
                    ns,
                    job["source"],
                    d3,
                    job["epoch"],
                    job["vfgInterpEpoch"],
                    job["pairedInterp"],
                    job["ts"],
                    errors,
                )
            elif kind == "prefetch":
                pf = ns["aneVfgPrefetched"]
                if pf is not None and pf["seq"] == job["seq"]:
                    waiting = pf["waitingReal"]
                    if waiting is not None:
                        ns["aneVfgPrefetched"] = None
                        complete_real(
                            ns,
                            job["source"],
                            d3,
                            job["epoch"],
                            waiting["vfgInterpEpoch"],
                            waiting["pairedInterp"],
                            waiting["ts"],
                            errors,
                        )
                    else:
                        pf["ready"] = True
            else:  # interp
                mid = ns["aneVfgMidpoint"]
                if mid is not None and not mid["consumed"] and mid["interpEpoch"] == job["vfgInterpEpoch"] and mid["aneEpoch"] == job["epoch"]:
                    mid["aneReady"] = True
                    ns["rafArmed"] = True
                elif job["vfgInterpEpoch"] > ns["aneVfgLastRealEpoch"] and job["source"] in ("interp0", "interp1"):
                    ns["aneVfgReadyInterp"] = {
                        "interpEpoch": job["vfgInterpEpoch"],
                        "aneEpoch": job["epoch"],
                        "source": job["source"],
                        "ts": job["ts"],
                    }
        if ns["aneInFlight"][d3] is not None and ns["aneInFlight"][d3]["seq"] == job["seq"]:
            ns["aneInFlight"][d3] = None
        if not errors:
            pump(ns, errors)
        return ns, errors, f"ANE_Finish(d3={d3}, kind={job['kind']}, ts={job['ts']}, ie={job['vfgInterpEpoch']}, stale={stale})"

    def step_raf(s, outcome: str):
        ns = copy.deepcopy(s)
        errors = []
        ns["rafArmed"] = False
        mid = ns["aneVfgMidpoint"]
        if mid is None or mid["consumed"] or mid["aneEpoch"] != ns["aneEpoch"]:
            return ns, errors, f"rAF_{outcome}(noop)"
        if outcome == "late":
            mid["consumed"] = True
            ns["aneVfgMidpoint"] = None
            pump(ns, errors)
            return ns, errors, f"rAF_late(ts={mid['ts']})"
        if not mid["aneReady"]:
            if outcome == "wait_timeout":
                mid["consumed"] = True
                ns["aneVfgMidpoint"] = None
                pump(ns, errors)
                return ns, errors, f"rAF_timeout(ts={mid['ts']})"
            ns["rafArmed"] = True
            return ns, errors, f"rAF_rearm(ts={mid['ts']})"
        mid["consumed"] = True
        ns["aneVfgMidpoint"] = None
        present(ns, mid["source"], 1, True, mid["ts"], mid["aneEpoch"], errors)
        if not errors:
            pump(ns, errors)
        return ns, errors, f"rAF_present(src={mid['source']}, ts={mid['ts']})"

    def step_flush(s):
        ns = copy.deepcopy(s)
        errors = []
        ns["flushes"] += 1
        ns["rafArmed"] = False
        ns["vfgInterpEpoch"] += 1
        ns["vfgPhase"] = "idle"
        ns["vfgNextInterpSlot"] = 0
        ns["aneEpoch"] += 1
        ns["aneVfgPendingReal"] = None
        ns["aneVfgPendingInterp"] = None
        ns["aneVfgPendingPrefetch"] = None
        ns["aneVfgPrefetched"] = None
        ns["aneVfgMidpoint"] = None
        ns["aneVfgReadyInterp"] = None
        ns["aneVfgLastRealEpoch"] = 0
        return ns, errors, f"Flush(epoch={ns['aneEpoch']})"

    init = initial()
    q = deque([(init, [])])
    visited = {state_key(init)}
    states = 0
    transitions = 0

    while q:
        s, trace = q.popleft()
        states += 1

        any_running = any(x is not None for x in s["aneInFlight"])
        if not any_running:
            if any(s["aneSlotBusy"]):
                return [f"INV-H7: aneSlotBusy leaked when idle: {s['aneSlotBusy']}", *trace]
            if s["aneVfgPrefetched"] is not None and s["aneVfgPrefetched"]["waitingReal"] is not None:
                return [f"INV-H7: stranded waitingReal when idle: {s['aneVfgPrefetched']}", *trace]

        nexts = []
        if s["nextFrame"] <= max_frames:
            nexts.append(step_rvfc(s, hard_bypass=False))
            if allow_bypass and s["bypasses"] < 2:
                if s["vfgPhase"] != "idle":
                    nexts.append(step_rvfc(s, hard_bypass=True, stay_idle=False))
                nexts.append(step_rvfc(s, hard_bypass=True, stay_idle=True))
        for d3 in range(3):
            if s["aneInFlight"][d3] is not None:
                nexts.append(step_finish(s, d3))
        if s["rafArmed"] and s["aneVfgMidpoint"] is not None:
            if s["aneVfgMidpoint"]["aneReady"]:
                nexts.append(step_raf(s, "ontime"))
                nexts.append(step_raf(s, "late"))
            else:
                nexts.append(step_raf(s, "wait_timeout"))
        if s["flushes"] < max_flushes and (any_running or s["rafArmed"]):
            nexts.append(step_flush(s))

        for ns, errors, label in nexts:
            transitions += 1
            if errors:
                return [
                    f"Model 1B (maxInFlight={max_in_flight}, bypass={allow_bypass}) VIOLATION: {errors[0]}",
                    *trace,
                    label,
                ]
            k = state_key(ns)
            if k not in visited:
                visited.add(k)
                q.append((ns, trace + [label]))

    print(
        f"[PASS] Model 1B (Hybrid VFG+ANE, maxInFlight={max_in_flight}, bypass={allow_bypass}): "
        f"{states:,} states, {transitions:,} transitions verified"
    )
    return []


def main():
    failures = []
    for m in (1, 2, 3):
        err = check_vfg_off_ane(m, max_frames=5, max_flushes=2)
        if err:
            failures.append(err)
    for m in (1, 2, 3):
        err = check_hybrid_vfg_ane(m, max_frames=4, allow_bypass=True, max_flushes=1)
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
