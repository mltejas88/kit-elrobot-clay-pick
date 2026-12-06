"""Hybrid SmolVLA runner for the ElRobot: the VLA drives joints 1-7, grip_daemon.py drives the gripper by force.

The VLA's gripper output is only used as an OPEN/CLOSE intent (with hysteresis). After CLOSE the arm
waits (grasp gate) until the daemon reports a stable grip (HOLD), then the VLA continues (lift...).
If the daemon is missing, faults, gives up ownership, or the grip fails, the runner falls back to the
plain VLA (motor 8 from the model again, ramped from where the gripper is) for the rest of the run
(--grip auto), or stops with the arm holding (--grip force).

    # terminal 1 (system python):  /usr/bin/python3 ~/KIT/gripper_force/grip_daemon.py --live --units mv ...
    # terminal 2:
    cd ~/KIT/norma-core/software/ai/smolvla_py
    uv run python scripts/run_policy_hybrid.py --checkpoint checkpoints/elrobot-v1/step-016000 \
        --task 'pick up the clay undeformed and place it on the black box' --bus-serial 5B79016925 \
        --grip auto --max-delta-ticks 250 [--swap-cameras] [--auto --max-ticks 400] [--dry-run]

--grip vla   : plain VLA (same as run_policy.py, all 8 motors)
--grip force : force gripper required; any grip problem stops the run
--grip auto  : force gripper if healthy, else fall back to plain VLA (default)
--exec-steps N : execute the first N actions of each predicted 50-action chunk at 10 Hz (training rate)
                 before predicting again. 1 = old behaviour (only action 0). Recommended 10.
Per-tick CSV log in smolvla_py/logs/hybrid_<time>.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import socket
import sys
import termios
import time
import tty
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_policy as rp  # noqa: E402  (station client, frames, prediction, sync-write, camera swap)

GRIP_CMD_ADDR = ("127.0.0.1", 47011)
STATUS_PORT = 47012
ALL_IDS = [1, 2, 3, 4, 5, 6, 7, 8]
ARM_IDS = ALL_IDS[:7]
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
# collision guard: |current_ma| per motor that trips a SAFETY STOP. = max(3 x the highest value in the
# 28 recorded episodes, 60); recorded max: 7 75 80 36 9 24 6 17. Scale with --current-scale.
CURRENT_LIMIT_MA = {1: 60, 2: 225, 3: 240, 4: 110, 5: 60, 6: 75, 7: 60, 8: 60}


class SafetyStop(Exception):
    pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--server", default="localhost")
    p.add_argument("--bus-serial", required=True)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--max-delta-ticks", type=int, default=200,
                   help="Skip a tick if a SENT joint would jump more than this. 0 = off.")
    p.add_argument("--swap-cameras", action="store_true", help="see run_policy.py")
    p.add_argument("--auto", action="store_true")
    p.add_argument("--max-ticks", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="predict + decide, never send to the arm")
    p.add_argument("--grip", choices=["vla", "force", "auto"], default="auto")
    p.add_argument("--close-below", type=float, default=0.75,
                   help="VLA gripper goal_norm below this -> CLOSE intent (recordings: closed 0.36-0.60)")
    p.add_argument("--open-above", type=float, default=0.82,
                   help="VLA gripper goal_norm above this -> OPEN intent (recordings: open 0.86-0.97)")
    p.add_argument("--gate-timeout", type=float, default=12.0,
                   help="Seconds to wait for a stable grip after CLOSE (keep above grip_daemon close_timeout_s=8)")
    p.add_argument("--status-timeout-ms", type=float, default=150.0,
                   help="Daemon status older than this = daemon lost")
    p.add_argument("--fallback-grip-step", type=int, default=40,
                   help="After a fallback: max gripper move per tick (ticks), so it does not jump")
    p.add_argument("--table", action="store_true", help="print the full per-motor table each tick")
    p.add_argument("--exec-steps", type=int, default=1,
                   help="Actions executed per prediction, at --exec-hz (1 = only the first, old behaviour; "
                        "10 = 1 s of the chunk, like lerobot n_action_steps). Max 50")
    p.add_argument("--exec-hz", type=float, default=10.0, help="Rate for --exec-steps (recordings: 10 Hz)")
    p.add_argument("--max-step-ticks", type=int, default=0,
                   help="SLOW mode: each tick moves each joint at most this many ticks toward the prediction "
                        "(e.g. 30 ~ 2.6 deg per tick). 0 = off")
    p.add_argument("--current-scale", type=float, default=1.0,
                   help="Scale the collision current limits (0 = guard off). Trips after --current-trip-ticks")
    p.add_argument("--current-trip-ticks", type=int, default=2,
                   help="Consecutive ticks over the limit before SAFETY STOP (filters single spikes)")
    return p.parse_args()


@torch.no_grad()
def predict_chunk(frame, policy, stats, task, device):
    """Like run_policy.predict_commands, but returns the WHOLE chunk: goal_norm (50, 8) and raw ticks (50, 8)."""
    batch, ranges = rp.frame_to_batch(frame, stats, rp.IMAGE_KEYS, device)  # also applies --swap-cameras
    tokens, mask = policy.tokenize_task(task, device=device)
    batch["observation.language.tokens"] = tokens
    batch["observation.language.attention_mask"] = mask
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        pred = policy.predict_action_chunk(batch)[0]
    goal = rp.unnormalize_action(pred.float(), stats).cpu().clamp(0.0, 1.0).numpy()
    raws = [[max(rmin, min(rmax, int(round(rmin + float(g) * (rmax - rmin))))) for g, (rmin, rmax) in zip(row, ranges)]
            for row in goal]
    return goal, raws, ranges


class GripLink:
    """UDP link to grip_daemon.py: intents out (47011), status in (47012)."""

    def __init__(self):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.rx.bind(("127.0.0.1", STATUS_PORT))
        except OSError as e:
            raise SystemExit(f"cannot listen for grip status on UDP {STATUS_PORT} ({e}): another runner/lift test open?")
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.status: dict = {}
        self.t = 0.0

    def poll(self) -> dict:
        while True:
            try:
                data, _ = self.rx.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                self.status, self.t = json.loads(data), time.monotonic()
            except ValueError:
                pass
        return self.status

    def age_ms(self) -> float:
        return (time.monotonic() - self.t) * 1000.0 if self.t else float("inf")

    def send(self, **msg) -> None:
        self.tx.sendto(json.dumps(msg).encode(), GRIP_CMD_ADDR)

    def problem(self, timeout_ms: float) -> str | None:
        """None if the daemon is healthy and owns motor 8, else the reason."""
        self.poll()
        if self.age_ms() > timeout_ms:
            return "daemon_status_lost"
        if self.status.get("fault"):
            return "daemon_fault:" + str(self.status["fault"])
        if not self.status.get("owner"):
            return "daemon_not_owner"
        return None


class Hybrid:
    def __init__(self, args, client, policy, stats, device):
        self.a, self.client, self.policy, self.stats, self.device = args, client, policy, stats, device
        self.link = GripLink() if args.grip != "vla" else None
        self.mode = "vla"            # who drives motor 8 now: "force" (daemon) or "vla"
        self.fallback: str | None = None
        self.intent = "open"
        self.gate_t: float | None = None
        self.last_id = b""
        self.tick_n = self.sent = self.skipped = self.gated = 0
        self.over = {m: 0 for m in ALL_IDS}  # consecutive ticks over the current limit
        self.last_pos: list[int] = []
        self.stop_reason: str | None = None
        self.keys: asyncio.Queue | None = None  # set by main: a pending key interrupts a chunk
        self.chunk_steps = 0
        self.grips_ok = self.grips_failed = 0
        LOG_DIR.mkdir(exist_ok=True)
        self.log_path = LOG_DIR / f"hybrid_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        self._fh = self.log_path.open("w", newline="")
        self.log = csv.writer(self._fh)
        self.log.writerow(["t", "tick", "mode", "intent", "vla_grip_norm", "daemon_state", "force", "grip_ok",
                           "gate", "max_delta", "action", "fallback", "predict_ms"])

    async def start(self) -> None:
        if self.a.grip == "vla":
            print("grip: plain VLA (motor 8 from the model)")
            return
        t_end = time.monotonic() + 1.5
        while time.monotonic() < t_end and self.link.problem(self.a.status_timeout_ms):
            self.link.send(own=True)  # a daemon left in IDLE (after an earlier fallback) takes motor 8 again
            await asyncio.sleep(0.1)
        why = self.link.problem(self.a.status_timeout_ms)
        if why is None:
            self.mode = "force"
            self.link.send(intent="open")
            print(f"grip: FORCE (grip_daemon state {self.link.status.get('state')}, "
                  f"units {self.link.status.get('units', 'n')}) - VLA drives motors 1-7")
        elif self.a.grip == "force":
            raise SystemExit(f"--grip force but the grip daemon is not usable: {why}")
        else:
            self.do_fallback(f"at_start:{why}")

    def do_fallback(self, reason: str) -> None:
        if self.link:
            self.link.send(own=False)  # in case the daemon is alive: stop writing motor 8
        if self.a.grip == "force":
            self.close()
            raise SystemExit(f"\n!! grip problem ({reason}) with --grip force: stopped, arm holds its pose")
        self.mode, self.fallback, self.gate_t = "vla", reason, None
        print(f"\n!! FALLBACK to plain VLA gripper: {reason}\n")

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    async def tick(self) -> None:
        a = self.a
        self.tick_n += 1
        try:
            frame, self.last_id = await asyncio.wait_for(
                rp.fetch_fresh_frame(self.client, self.last_id, a.timeout), a.timeout)
        except asyncio.TimeoutError:
            # Station only makes frames while exactly one bus has torque (follower held, teleop off)
            print(f"tick {self.tick_n:4d}  !! no new camera frame for {a.timeout:.0f} s - follower torque off? "
                  "Station stopped? Nothing sent.")
            self.log.writerow([f"{time.time():.3f}", self.tick_n, self.mode, self.intent, "", "", "", "", "",
                               "", "no_frame", self.fallback or "", ""])
            self._fh.flush()
            return
        t0 = time.perf_counter()
        goal_chunk, raw_chunk, ranges = predict_chunk(frame, self.policy, self.stats, a.task, self.device)
        pred_norm, pred_raw = goal_chunk[0], raw_chunk[0]
        predict_ms = (time.perf_counter() - t0) * 1000
        pos = [int(j.get_position()) for j in frame.get_joints()]
        if len(pos) != 8:
            raise SystemExit(f"frame has {len(pos)} joints, expected 8 (is the gripper connected?)")
        raws = [int(r) for r in pred_raw]
        self.last_pos = pos
        now = time.monotonic()

        # 0. collision guard (motor 8 is the daemon's job in force mode: squeezing draws current)
        self.check_current(frame.get_joints())

        # 1. daemon health (force mode)
        st = {}
        if self.mode == "force":
            why = self.link.problem(a.status_timeout_ms)
            if why:
                self.do_fallback(why)
            st = self.link.status

        # 2. VLA gripper output -> intent (hysteresis)
        g = float(pred_norm[7])
        new = "close" if (self.intent == "open" and g < a.close_below) else \
              "open" if (self.intent == "close" and g > a.open_above) else self.intent
        if new != self.intent:
            self.intent = new
            print(f"  intent -> {new.upper()} (VLA gripper {g:.2f})")
            if self.mode == "force":
                self.gate_t = now if new == "close" else None
        if self.mode == "force":
            self.link.send(intent=self.intent)  # repeated every tick: survives a lost packet

        # 3. grasp gate: after CLOSE the arm waits for a stable grip
        action, gate = "", ""
        if self.mode == "force" and self.gate_t is not None:
            if st.get("grip_ok"):
                self.gate_t, gate = None, "passed"
                self.grips_ok += 1
                print(f"  grip OK at {st.get('force_n')} {st.get('units', 'n')} -> arm continues")
            elif st.get("result") in ("no_contact", "slip_limit") or now - self.gate_t > a.gate_timeout:
                self.grips_failed += 1
                self.do_fallback(f"grip_failed:{st.get('result') or 'timeout'}")
            else:
                gate, action = "waiting", "held_for_grip"
                self.gated += 1

        # 4. command
        send_ids = ARM_IDS if self.mode == "force" else ALL_IDS
        n = len(send_ids)
        raws = self.shape(raws, pos, frame.get_joints(), n)  # fallback ramp + calibrated range
        max_delta = max(abs(raws[i] - pos[i]) for i in range(n))
        if not action:
            if a.max_delta_ticks and max_delta > a.max_delta_ticks:
                action = "skipped_max_delta"
                self.skipped += 1
            elif a.dry_run:
                action = "dry_run"
                if a.max_step_ticks:
                    action += f" (slow: max {a.max_step_ticks}/tick)"
                if a.exec_steps > 1:
                    last = raw_chunk[min(a.exec_steps, len(raw_chunk)) - 1]
                    span = max(abs(int(last[i]) - pos[i]) for i in range(n))
                    action += f" (chunk: {a.exec_steps} steps would move up to {span} ticks)"
            else:
                if a.max_step_ticks:  # slow mode: only a small step toward the prediction
                    st_ = a.max_step_ticks
                    raws = [pos[i] + max(-st_, min(st_, raws[i] - pos[i])) for i in range(n)] + raws[n:]
                t_first = time.monotonic()
                await rp.send_commands(self.client, [rp.build_sync_write_command(a.bus_serial, send_ids, raws[:n])])
                action = "sent"
                self.sent += 1
                if a.exec_steps > 1 and not gate:
                    done, why = await self.exec_rest(goal_chunk, raw_chunk, t_first, send_ids)
                    self.chunk_steps += done
                    action = f"sent {done}/{a.exec_steps}" + (f" (stopped: {why})" if why else "")

        if a.table:
            rp.print_preview(ALL_IDS, frame, pred_norm, raws, ranges, header=f"tick {self.tick_n}")
        print(f"tick {self.tick_n:4d}  {self.mode:5} intent {self.intent:5} vla_grip {g:.2f}  "
              f"daemon {st.get('state', '-'):8} F {st.get('force_n', '-')}  gate {gate or '-':8} "
              f"max|Δ| {max_delta:4d}  {action}  ({predict_ms:.0f} ms)")
        self.log.writerow([f"{time.time():.3f}", self.tick_n, self.mode, self.intent, f"{g:.4f}",
                           st.get("state", ""), st.get("force_n", ""), st.get("grip_ok", ""), gate,
                           max_delta, action, self.fallback or "", f"{predict_ms:.0f}"])
        self._fh.flush()  # keep the log even if the run is killed
        if gate == "waiting":
            await asyncio.sleep(0.05)  # don't spin the GPU while the gripper works

    def check_current(self, joints) -> None:
        a = self.a
        if a.current_scale <= 0:
            return
        for i, j in enumerate(joints):
            m = ALL_IDS[i]
            if self.mode == "force" and m == 8:
                continue
            cur = abs(int(j.get_current_ma()))
            self.over[m] = self.over[m] + 1 if cur > CURRENT_LIMIT_MA[m] * a.current_scale else 0
            if self.over[m] >= a.current_trip_ticks:
                raise SafetyStop(f"motor {m} current {cur} mA > {CURRENT_LIMIT_MA[m] * a.current_scale:.0f} "
                                 f"for {self.over[m]} readings (collision / blocked?)")

    def shape(self, r: list[int], pos: list[int], joints, n: int) -> list[int]:
        """Same limits for every action sent: fallback gripper ramp, calibrated range, slow-mode step."""
        a = self.a
        r = list(r)
        if self.mode == "vla" and self.fallback:
            r[7] = pos[7] + max(-a.fallback_grip_step, min(a.fallback_grip_step, r[7] - pos[7]))
        for i, j in enumerate(joints[:n]):
            r[i] = max(int(j.get_range_min()), min(int(j.get_range_max()), r[i]))
        return r

    async def exec_rest(self, goals, raws, t_first: float, send_ids: list[int]) -> tuple[int, str]:
        """Actions 1..N-1 of the chunk at --exec-hz. Each one re-reads the arm and passes every safety check."""
        a, n, done = self.a, len(send_ids), 1
        for k in range(1, min(a.exec_steps, len(raws))):
            if self.keys is not None and not self.keys.empty():
                return done, "key"                     # s / q: let the main loop act now
            g = float(goals[k][7])
            if self.mode == "force" and ((self.intent == "open" and g < a.close_below)
                                         or (self.intent == "close" and g > a.open_above)):
                return done, "grip_change"             # next tick: intent + grasp gate
            if self.mode == "force" and self.link.problem(a.status_timeout_ms):
                return done, "daemon"                  # next tick handles the fallback
            await asyncio.sleep(max(0.0, t_first + k / a.exec_hz - time.monotonic()))
            try:
                frame = await asyncio.wait_for(rp.fetch_frame(self.client, 0.5), 0.6)
            except (asyncio.TimeoutError, RuntimeError):
                return done, "no_frame"
            joints = frame.get_joints()
            pos = [int(j.get_position()) for j in joints]
            self.check_current(joints)                 # raises SafetyStop
            r = self.shape([int(x) for x in raws[k]], pos, joints, n)
            md = max(abs(r[i] - pos[i]) for i in range(n))
            if a.max_delta_ticks and md > a.max_delta_ticks:
                return done, f"max_delta {md}"
            if a.max_step_ticks:
                r = [pos[i] + max(-a.max_step_ticks, min(a.max_step_ticks, r[i] - pos[i])) for i in range(n)] + r[n:]
            await rp.send_commands(self.client, [rp.build_sync_write_command(a.bus_serial, send_ids, r[:n])])
            self.sent += 1
            self.last_pos = pos
            done += 1
        return done, ""

    async def freeze(self) -> None:
        """Stop where we are: goal = current position for the motors this runner drives."""
        if self.a.dry_run or not self.sent or not self.last_pos:
            return
        ids = ARM_IDS if self.mode == "force" else ALL_IDS
        try:
            frame = await asyncio.wait_for(rp.fetch_frame(self.client, 1.0), 1.5)
            pos = [int(j.get_position()) for j in frame.get_joints()]
        except Exception:  # noqa: BLE001 - fall back to the last known position
            pos = self.last_pos
        await rp.send_commands(self.client, [rp.build_sync_write_command(self.a.bus_serial, ids, pos[:len(ids)])])
        print(f"FROZEN: motors {ids[0]}-{ids[-1]} hold their current position (torque stays on)")

    def summary(self) -> None:
        print(f"\nsummary: {self.tick_n} ticks, {self.sent} sent, {self.skipped} skipped (max delta), "
              f"{self.gated} held for grip; grips ok {self.grips_ok}, failed {self.grips_failed}; "
              f"gripper by {'daemon' if self.mode == 'force' else 'VLA'} at the end"
              + (f"; FALLBACK: {self.fallback}" if self.fallback else "")
              + (f"\n!! SAFETY STOP: {self.stop_reason}" if self.stop_reason else ""))
        print(f"log: {self.log_path}")


async def main_async() -> None:
    a = parse_args()
    rp.SWAP_CAMERAS = a.swap_cameras
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = {k: v.to(device) for k, v in rp.load_stats(a.checkpoint / "stats.safetensors").items()}
    print(f"loading {a.checkpoint} on {device} ...")
    policy = rp.SmolVLAPolicy.from_pretrained(a.checkpoint, config_overrides={"load_vlm_weights": False},
                                              strict=False).to(device)
    policy.eval()
    print(f"task: {a.task!r}  bus: {a.bus_serial}  cameras: {'SWAPPED' if a.swap_cameras else 'as delivered'}  "
          f"max_delta: {a.max_delta_ticks}  {'DRY RUN (nothing sent)' if a.dry_run else 'LIVE'}")
    import logging  # noqa: PLC0415

    client = await rp.new_station_client(a.server, logging.getLogger("hybrid"))
    h = Hybrid(a, client, policy, stats, device)
    await h.start()
    keys: asyncio.Queue = asyncio.Queue()
    fd, old = sys.stdin.fileno(), None
    if sys.stdin.isatty():
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # single keys, no Enter; Ctrl-C still works
        asyncio.get_running_loop().add_reader(fd, lambda: keys.put_nowait(sys.stdin.read(1)))
    h.keys = keys
    if a.exec_steps > 1:
        print(f"chunk execution: {a.exec_steps} actions per prediction at {a.exec_hz:.0f} Hz "
              f"(~{a.exec_steps / a.exec_hz:.1f} s per {'SPACE' if not a.auto else 'tick'})")
    print("keys: s or ESC = SAFETY STOP (freeze arm)  |  q = quit (freeze arm)"
          + ("" if a.auto else "  |  SPACE = one tick") + "  |  Ctrl-C = same as q\n")
    try:
        while True:
            while not keys.empty():
                ch = keys.get_nowait()
                if ch in ("s", "S", "\x1b"):
                    raise SafetyStop("STOP key")
                if ch in ("q", "Q", "\x04"):
                    raise KeyboardInterrupt
                if ch == " " and not a.auto:
                    await h.tick()
            if a.auto:
                if a.max_ticks and h.tick_n >= a.max_ticks:
                    print(f"reached --max-ticks {a.max_ticks}")
                    break
                await h.tick()
            else:
                await asyncio.sleep(0.02)
    except SafetyStop as e:
        h.stop_reason = str(e)
        print(f"\n!! SAFETY STOP: {e}")
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nquit")
    finally:
        if old is not None:
            asyncio.get_running_loop().remove_reader(fd)
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        await h.freeze()
        h.summary()
        h.close()


def main() -> None:
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
