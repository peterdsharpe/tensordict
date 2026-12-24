import multiprocessing as mp
import os
import tempfile

import torch
from tensordict import PersistentTensorDict

if os.environ.get("CANDIDATE"):
    # a candidate for _reopen: any failure to lock the file stops mode="w"
    import tensordict.persistent as P

    def _reopen(open_with, mode):
        if mode in ("w", "w-", "x"):
            try:
                return open_with("r+")
            except OSError as err:
                if mode == "w" and (isinstance(err, BlockingIOError) or "unable to lock file" in str(err)):
                    raise
            except Exception:
                pass
        return open_with(mode)

    P._reopen = _reopen


def work(td):
    print("worker:", td["a"].tolist(), flush=True)


def identity(batch):
    return batch


if __name__ == "__main__":
    for mode in ("w", "a", "r+"):
        path = os.path.join(tempfile.mkdtemp(), "data.h5")
        if mode == "r+":
            PersistentTensorDict(filename=path, mode="w", batch_size=[3]).set("a", torch.arange(3.0)).close()
        td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
        if mode != "r+":
            td["a"] = torch.arange(3.0)
        td.file.flush()
        before = os.path.getsize(path)
        p = mp.get_context("spawn").Process(target=work, args=(td,))
        p.start()
        p.join()
        print(f"mode={mode!r}: parent reads {td['a'].tolist()}, file size {before} -> {os.path.getsize(path)}, exit code {p.exitcode}", flush=True)
        td.close()
        try:
            r = PersistentTensorDict(filename=path, mode="r", batch_size=[3])["a"].tolist()
        except Exception as e:
            r = f"{type(e).__name__}: {str(e)[:120]}"
        print(f"    opened again: {r}", flush=True)
    path = os.path.join(tempfile.mkdtemp(), "data.h5")
    td = PersistentTensorDict(filename=path, mode="w", batch_size=[4])
    td["a"] = torch.arange(4.0)
    loader = torch.utils.data.DataLoader(td, batch_size=2, num_workers=1, collate_fn=identity, multiprocessing_context="spawn")
    try:
        next(iter(loader))
        r = "returns"
    except Exception as e:
        r = type(e).__name__ + ": " + str(e).split("\n")[0][:100]
    print("DataLoader with one worker:", r, "| parent reads", td["a"].tolist(), "| file size", os.path.getsize(path), flush=True)
