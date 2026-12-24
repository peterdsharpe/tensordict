import multiprocessing as mp
import os
import tempfile

import torch
from tensordict import PersistentTensorDict


def work(td):
    print("worker:", td["a"].tolist())


if __name__ == "__main__":
    path = os.path.join(tempfile.mkdtemp(), "data.h5")
    td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
    td["a"] = torch.arange(3.0)
    td.file.flush()
    print("before:", td["a"].tolist(), os.path.getsize(path), "bytes")
    process = mp.get_context("spawn").Process(target=work, args=(td,))
    process.start()
    process.join()
    print("after: ", td["a"].tolist(), os.path.getsize(path), "bytes")
