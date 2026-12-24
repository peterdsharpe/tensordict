import multiprocessing as mp
import os
import tempfile

import torch
from tensordict import PersistentTensorDict


def work(td):
    print("worker:", td["a"].tolist(), flush=True)


def identity(batch):
    return batch


if __name__ == "__main__":
    path = os.path.join(tempfile.mkdtemp(), "data.h5")
    td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
    td["a"] = torch.arange(3.0)
    td.close()
    td = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
    process = mp.get_context("spawn").Process(target=work, args=(td,))
    process.start()
    process.join()
    print("after:", td["a"].tolist(), os.path.getsize(path), "bytes, exit code", process.exitcode, flush=True)
    loader = torch.utils.data.DataLoader(td, batch_size=2, num_workers=2, collate_fn=identity, multiprocessing_context="spawn")
    print("DataLoader:", [b["a"].tolist() for b in loader], flush=True)
    td.close()
