#!/usr/bin/env python3
# Tests of patch 0002 (llama-server's snapshots and checkpoints on storage) against a CPU build of the patched
# llama-server and a tiny random hybrid model (recurrent layers, so checkpoints are made, as with the phone's).
# See tests/README.md for the build and the models. Usage:
#   snapshots_test.py <dir with llama-server> <model a.gguf> <model b.gguf> <work dir> [case ...]
# Each case starts its own server on a fresh snapshot folder; prints PASS/FAIL per case, exits with the failures.
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

BIN, MODEL_A, MODEL_B, WORK = (os.path.abspath(a) for a in sys.argv[1:5])
ONLY = sys.argv[5:]
PORT = 18090
ARCH_CTX = "qwen35moe.context_length=int:65536"  # the random model says 256


def conv(k, n):
    """n tokens of conversation k, different from the first token on for every k"""
    return [(k * 31 + i * 7 + (i * i) % 13) % 124 + 3 for i in range(n)]


class Server:
    def __init__(self, name, model, snap, ctx=16384, env=None, args=()):
        self.log = os.path.join(WORK, name + ".log")
        e = dict(os.environ)
        e["LD_LIBRARY_PATH"] = BIN
        e["LLAMA_SERVER_SNAPSHOT_DIR"] = snap
        e.update(env or {})
        cmd = [os.path.join(BIN, "llama-server"), "-m", model, "-c", str(ctx), "-np", "1", "--port", str(PORT),
               "--override-kv", ARCH_CTX, "-b", "512", "-ub", "512", "-cms", "512", "--metrics",
               "--cache-ram", "0", "--no-kv-unified", *args]  # as the phone runs it (serve.sh)
        self.f = open(self.log, "ab")
        self.p = subprocess.Popen(cmd, env=e, stdout=self.f, stderr=subprocess.STDOUT)
        t = time.time()
        while time.time() - t < 30:
            if self.p.poll() is not None:
                raise RuntimeError("llama-server exited at start, see " + self.log)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("llama-server did not start, see " + self.log)

    def complete(self, tokens, n_predict=4, timeout=120):
        body = json.dumps({"prompt": tokens, "n_predict": n_predict, "cache_prompt": True, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body, headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        return r["timings"]["prompt_n"]

    def metrics(self):
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10).read()

    def alive(self):
        return self.p.poll() is None

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.f.close()

    def text(self):
        with open(self.log, "rb") as f:
            return f.read().decode("utf-8", "replace")


def fresh(name):
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    log = os.path.join(WORK, name + ".log")
    if os.path.exists(log):
        os.remove(log)
    return d


def snaps(d):
    return sorted(f for f in os.listdir(d) if f.endswith(".snap"))


def grow(s, k, cut, n):
    """conversation k read to cut tokens first, then to n: a raw prompt gets checkpoints only near its end, so this
    leaves one at cut, where another prompt can part from it"""
    s.complete(conv(k, cut + 4))
    s.complete(conv(k, n))


def write_four(s):
    """four conversations A..D of 5000 tokens, A the least recently used"""
    for k in range(4):
        s.complete(conv(k, 5000))
        s.metrics()  # an idle pass
        time.sleep(0.05)


CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


@case
def min_zero_keeps_the_real_snapshots(name):
    """llama-server-1: LLAMA_SERVER_SNAPSHOT_MIN=0 and an empty slot at every idle pass"""
    d = fresh(name)
    s = Server(name, MODEL_A, d, env={"LLAMA_SERVER_SNAPSHOT_MIN": "0"})
    write_four(s)
    s.stop()
    before = snaps(d)
    s = Server(name, MODEL_A, d, env={"LLAMA_SERVER_SNAPSHOT_MIN": "0"})  # starts empty
    for _ in range(6):
        s.metrics()
        time.sleep(0.05)
    s.stop()
    after = snaps(d)
    ok = len(before) == 4 and after == before and "wrote 0 tokens" not in s.text()
    return ok, f"4 written: {before}; after six idle passes on an empty slot: {after}"


@case
def junk_env_keeps_the_default(name):
    """llama-server-1: a value that is no number is not read as 0"""
    d = fresh(name)
    s = Server(name, MODEL_A, d, env={"LLAMA_SERVER_SNAPSHOT_MIN": "abc", "LLAMA_SERVER_SNAPSHOT_TOKENS": "-5"})
    s.stop()
    t = s.text()
    ok = "from 4096 tokens" in t and "written every 8192 new tokens" in t
    return ok, [l for l in t.splitlines() if "snapshots:" in l][:3]


@case
def switch_save_keeps_the_snapshot_to_load(name):
    """llama-server-2: the slot's conversation saved before a switch must not evict the snapshot about to be loaded"""
    d = fresh(name)
    s = Server(name, MODEL_A, d)
    # D is 8000 tokens so that E, which shares its first 3000, is another conversation
    for k in range(3):
        s.complete(conv(k, 5000))
        s.metrics()
        time.sleep(0.05)
    grow(s, 3, 3000, 8000)
    s.metrics()
    # E reads under 4096 tokens (D's checkpoint at <= 3000 serves the rest), so it gets no snapshot of its own yet
    e = conv(3, 3000) + conv(9, 2000)
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("e", s.complete(e, n_predict=3000)))
    t.start()
    time.sleep(0.3)
    # A's next turn arrives while E answers: it waits, and starts before any idle pass
    a = conv(0, 5000) + conv(8, 50)
    res["a"] = s.complete(a)
    t.join()
    s.stop()
    txt = s.text()
    ok = res["a"] < 1000 and "snapshots: read 5000 tokens" in txt
    return ok, f"E read {res.get('e')} prompt tokens; A's turn read {res['a']} (the snapshot spares 5000)"


@case
def too_large_for_the_context_is_kept(name):
    """llama-server-3: a snapshot over the context is skipped, not deleted, and loads again at the larger context"""
    d = fresh(name)
    s = Server(name, MODEL_A, d, ctx=16384)
    grow(s, 0, 3000, 10000)
    s.stop()
    big = snaps(d)
    s = Server(name, MODEL_A, d, ctx=8192)
    # a new session that shares the big one's opening: its checkpoints would serve it
    n1 = s.complete(conv(0, 3000) + conv(7, 1000))
    s.stop()
    kept = snaps(d)
    s = Server(name, MODEL_A, d, ctx=16384)
    n2 = s.complete(conv(0, 10000) + conv(6, 100))
    s.stop()
    txt = s.text()
    ok = len(big) == 1 and big[0] in kept and n2 < 1000
    return ok, f"at 8K context the new session read {n1}; snapshot {big} kept: {big[0] in kept if big else None}; back at 16K the long one read {n2}"


@case
def missing_checkpoint_file_rereads(name):
    """llama-server-4: a checkpoint of this run whose file is gone: the prompt is read again, the server lives"""
    d = fresh(name)
    s = Server(name, MODEL_A, d)
    grow(s, 0, 4000, 5000)
    for f in os.listdir(os.path.join(d, "ckpt")):
        os.remove(os.path.join(d, "ckpt", f))
    try:
        n = s.complete(conv(0, 4000) + conv(5, 500))
    except Exception as ex:  # noqa: BLE001
        n = f"no answer ({type(ex).__name__})"
    alive = s.alive()
    s.stop()
    ok = alive and n == 4500
    return ok, f"rolled back to a removed checkpoint: read {n} tokens, server alive: {alive}"


@case
def short_state_file_dropped_at_start(name):
    """llama-server-6: an index whose state file is not the size written is dropped at startup"""
    d = fresh(name)
    s = Server(name, MODEL_A, d)
    s.complete(conv(0, 5000))
    s.stop()
    (snap,) = snaps(d)
    p = os.path.join(d, snap)
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) // 2)
    s = Server(name, MODEL_A, d)
    s.stop()
    lines = [l for l in s.text().splitlines() if "snapshots:" in l]
    listed = [l for l in lines if " in '" in l][-1]
    ok = "snapshots: 0 in" in listed and any("not the size written" in l for l in lines)
    return ok, lines[-3:]


@case
def replaced_model_drops_its_snapshots(name):
    """llama-server-7: a GGUF replaced under its name (same shapes, other weights) does not continue the old state"""
    d = fresh(name)
    m = os.path.join(WORK, name + ".gguf")
    shutil.copy(MODEL_A, m)
    s = Server(name, m, d)
    s.complete(conv(0, 5000))
    s.stop()
    time.sleep(0.01)
    shutil.copy(MODEL_B, m)
    s = Server(name, m, d)
    n = s.complete(conv(0, 5000) + conv(4, 50))
    s.stop()
    os.remove(m)
    ok = n > 5000 and "another model file" in s.text()
    return ok, f"after the model file was replaced the next turn read {n} prompt tokens (5050 = not from the old state)"


@case
def replaced_model_while_asleep(name):
    """llama-server-7: the same when the file is replaced while the server sleeps"""
    d = fresh(name)
    m = os.path.join(WORK, name + ".gguf")
    shutil.copy(MODEL_A, m)
    s = Server(name, m, d, args=("--sleep-idle-seconds", "2"))
    s.complete(conv(0, 5000))
    time.sleep(4)  # asleep
    shutil.copy(MODEL_B, m)
    n = s.complete(conv(0, 5000) + conv(4, 50))
    s.stop()
    os.remove(m)
    ok = n > 5000 and "not the one loaded before" in s.text()
    return ok, f"replaced while asleep: the next turn read {n} prompt tokens"


@case
def checkpoint_name_outside_the_folder(name):
    """llama-server-8: an index naming a checkpoint outside ckpt/ is refused, and that file is never removed"""
    d = fresh(name)
    s = Server(name, MODEL_A, d)
    s.complete(conv(0, 5000))
    s.stop()
    (snap,) = snaps(d)
    meta = os.path.join(d, snap + ".meta")
    with open(meta, "rb") as f:
        b = f.read()
    ckpts = sorted(os.listdir(os.path.join(d, "ckpt")))
    first = ckpts[0].encode()
    evil = b"../../victim" + b"0" * (len(first) - len(b"../../victim.ckpt")) + b".ckpt"
    assert len(evil) == len(first) and first in b
    with open(meta, "wb") as f:
        f.write(b.replace(first, evil, 1))
    victim = os.path.join(WORK, evil.decode()[6:])
    with open(victim, "w") as f:
        f.write("not the server's")
    # one snapshot kept: a new conversation evicts the hostile one
    s = Server(name, MODEL_A, d, env={"LLAMA_SERVER_SNAPSHOT_MAX": "1"})
    s.complete(conv(1, 5000))
    s.metrics()
    s.stop()
    there = os.path.exists(victim)
    if there:
        os.remove(victim)
    ok = there and "not a file in" in s.text()
    return ok, f"the file the index named outside ckpt/ is still there: {there}"


def main():
    os.makedirs(WORK, exist_ok=True)
    fails = 0
    for n, fn in CASES.items():
        if ONLY and n not in ONLY:
            continue
        try:
            ok, detail = fn(n)
        except Exception as ex:  # noqa: BLE001
            ok, detail = False, f"error: {ex}"
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {n}: {fn.__doc__.strip()}\n     {detail}", flush=True)
    print(f"{fails} failed")
    return fails


if __name__ == "__main__":
    sys.exit(main())
