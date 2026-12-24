import multiprocessing as mp, os, pickle, sys, tempfile, traceback

import h5py
import torch
import tensordict
from tensordict import lazy_stack, MemoryMappedTensor, PersistentTensorDict, TensorDict


def show(name, fn):
    try:
        out = fn()
        print(f"{name:58}", tuple(out.shape) if hasattr(out, "shape") else out, flush=True)
    except BaseException as e:
        print(f"{name:58}", type(e).__name__, [c.__name__ for c in type(e).__mro__[1:3]], "errno", getattr(e, "errno", None), "winerror", getattr(e, "winerror", None), "|", str(e).split("\n")[0][:170], flush=True)


def hold(path, mode, q1, q2):
    f = h5py.File(path, mode)
    q1.put(f["a"][()].tolist())
    q2.get(timeout=60)
    try:
        q1.put(("holder reads", f["a"][()].tolist()))
    except BaseException as e:
        q1.put(("holder reads", repr(e)[:200]))
    try:
        f.close(); q1.put("closed")
    except BaseException as e:
        q1.put(("close", repr(e)[:200]))


def second_open(hold_mode, how):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        path = os.path.join(d, "s.h5")
        td = PersistentTensorDict(filename=path, mode="w", batch_size=[3]); td["a"] = torch.arange(3.0)
        payload = pickle.dumps(td); td.close(); before = os.path.getsize(path)
        q1, q2 = mp.Queue(), mp.Queue()
        p = mp.Process(target=hold, args=(path, hold_mode, q1, q2)); p.start()
        print("  holder", hold_mode, q1.get(timeout=60), "size", before)
        show(f"  second open: {how}", (lambda: pickle.loads(payload)["a"].tolist()) if how == "pickle.loads" else (lambda: h5py.File(path, how).keys()))
        print("  size after the second open:", os.path.getsize(path))
        q2.put(1); print("  ", q1.get(timeout=60), q1.get(timeout=60)); p.join(60)
        def reread():
            with h5py.File(path, "r") as f: return f["a"][()].tolist()
        show("  the file afterwards", reread)


if __name__ == "__main__":
    print("torch", torch.__version__, "tensordict", tensordict.__version__, "h5py", h5py.__version__, "hdf5", h5py.version.hdf5_version, "python", sys.version.split()[0], sys.platform)
    z = torch.tensor(5.0)
    show("0-d.expand(-1)", lambda: z.expand(-1)); show("0-d.expand(-1, -1)", lambda: z.expand(-1, -1)); show("0-d.expand(2, -1, -1)", lambda: z.expand(2, -1, -1)); show("0-d.expand(-2)", lambda: z.expand(-2))
    show("0-d.expand(-1).numel()", lambda: z.expand(-1).numel()); show("0-d.expand(-1) + 1", lambda: z.expand(-1) + 1); show("0-d.broadcast_to((-1,))", lambda: z.broadcast_to((-1,)))
    show("1-d.expand(-1, -1)", lambda: torch.ones(1).expand(-1, -1)); show("torch.empty(-1)", lambda: torch.empty(-1)); show("torch.zeros(3).view(-1, -1)", lambda: torch.zeros(3).view(-1, -1))
    ls = lazy_stack([TensorDict(a=torch.zeros(1, 2), batch_size=[1, 2]), TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])])
    show("update_at_(0-d value, slice(None)) on two ragged dims", lambda: [m["a"].tolist() for m in ls.update_at_(TensorDict(a=torch.tensor(5.0)), slice(None)).tensordicts])
    ls = lazy_stack([TensorDict(a=torch.zeros(n), batch_size=[n]) for n in (1, 2)])
    show("ls[:] = TensorDict(a=5.0) on one ragged dim", lambda: (ls.__setitem__(slice(None), TensorDict(a=torch.tensor(5.0))), [m["a"].tolist() for m in ls.tensordicts])[1])
    show("TensorDict(a=0-d).expand(-1)", lambda: TensorDict(a=z).expand(-1))
    show("TensorDict(a=0-d).expand(-1)['a']", lambda: TensorDict(a=z).expand(-1)["a"])
    q = torch.quantize_per_tensor(torch.arange(4.0), 0.1, 0, torch.qint8)
    show("MemoryMappedTensor.from_tensor(quantized)", lambda: MemoryMappedTensor.from_tensor(q))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        show("MemoryMappedTensor.from_tensor(quantized, filename)", lambda: MemoryMappedTensor.from_tensor(q, filename=os.path.join(d, "q.memmap")))
        show("MemoryMappedTensor.from_tensor(empty)", lambda: MemoryMappedTensor.from_tensor(torch.empty(0)))
    for m in ("r+", "r"):
        for how in ("pickle.loads", "r+", "w", "r"):
            print(f"--- held with {m}, opened again with {how}")
            try: second_open(m, how)
            except BaseException: traceback.print_exc()
