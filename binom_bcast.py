import os
import socket
import time
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


# helper function to find a free port
# avoids errors from ports already being in use
def find_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])

def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes // (1024 * 1024)}MB"
    if num_bytes >= 1024:
        return f"{num_bytes // 1024}KB"
    return f"{num_bytes}B"

# Broadcast tensor from src to all ranks using a binomial tree.
def binomial_tree_broadcast(tensor: torch.Tensor, src: int = 0) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size == 1:
        return

    rel_rank = (rank - src) % world_size
    send_reqs = []

    stride = 1
    while stride < world_size:
        if rel_rank < stride:
            dst_rel = rel_rank + stride
            if dst_rel < world_size:
                dst = (dst_rel + src) % world_size
                req = dist.isend(tensor, dst=dst, tag=stride)
                send_reqs.append(req)
        elif rel_rank < 2 * stride:
            src_rel = rel_rank - stride
            sender = (src_rel + src) % world_size
            req = dist.irecv(tensor, src=sender, tag=stride)
            # Must finish receiving before forwarding in later rounds
            req.wait()

        stride <<= 1

    for req in send_reqs:
        req.wait()


def verify_correctness(src: int = 0) -> None:
    rank = dist.get_rank()
    num_floats = 1024
    if rank == src:
        tensor = torch.arange(num_floats, dtype=torch.float32)
    else:
        tensor = torch.empty(num_floats, dtype=torch.float32)

    binomial_tree_broadcast(tensor, src=src)
    expected = torch.arange(num_floats, dtype=torch.float32)
    assert torch.equal(tensor, expected), f"Rank {rank} received wrong data!"


def benchmark_size(msg_bytes: int, trials: int = 10, warmup: int = 2, src: int = 0) -> float:
    rank = dist.get_rank()
    num_elements = max(1, msg_bytes // 4)  # float32 = 4 bytes

    if rank == src:
        tensor = torch.ones(num_elements, dtype=torch.float32)
    else:
        tensor = torch.empty(num_elements, dtype=torch.float32)

    for _ in range(warmup):
        binomial_tree_broadcast(tensor, src=src)

    times = []
    for _ in range(trials):
        dist.barrier()
        start = time.perf_counter()
        binomial_tree_broadcast(tensor, src=src)
        elapsed = time.perf_counter() - start

        t = torch.tensor([elapsed], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        times.append(t.item())

    return sum(times) / len(times)


def worker(rank: int, world_size: int, port: str, msg_sizes: list[int], out_queue: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        verify_correctness(src=0)

        results = {}
        for size in msg_sizes:
            results[size] = benchmark_size(size)

        if rank == 0:
            out_queue.put((world_size, results))
    finally:
        dist.destroy_process_group()


def run_experiment(world_size: int, msg_sizes: list[int], port: str | None = None):
    if port is None:
        port = find_free_port()
    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    mp.spawn(
        worker,
        args=(world_size, port, msg_sizes, out_queue),
        nprocs=world_size,
        join=True,
    )
    return out_queue.get()

# plot results for test w/ varied msg size and fixed world size
def plot_varying_message_size(
    size_results: dict[int, float],
    world_size: int,
    output_path: str = "binomial_broadcast_vs_msg_size.png",
    log_y: bool = False,
) -> None:
    sizes = sorted(size_results.keys())
    times_ms = [size_results[s] * 1e3 for s in sizes]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, times_ms, marker="o", linewidth=2, label="Binomial Tree Broadcast")

    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")

    # Show every other power-of-2 tick if there are many sizes so labels stay readable
    tick_sizes = sizes[::2] if len(sizes) > 10 else sizes
    ax.set_xticks(tick_sizes)
    ax.set_xticklabels([format_bytes(s) for s in tick_sizes], rotation=30, ha="right")

    ax.set_xlabel("Message Size")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(f"Binomial Tree Broadcast: Message Size vs. Completion Time (Rank = {world_size})")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {output_path}")

# plot results for test w/ varies world size and fixed msg size
def plot_varying_world_size(
    rank_results: dict[int, float],
    msg_size: int,
    output_path: str = "binomial_broadcast_vs_ranks.png",
) -> None:
    ranks = sorted(rank_results.keys())
    times_ms = [rank_results[r] * 1e3 for r in ranks]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ranks, times_ms, marker="o", linewidth=2, label="Binomial Tree Broadcast")

    ax.set_xticks(ranks)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of Processes (World Size)")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(
        f"Binomial Tree Broadcast: Rank vs. Completion Time (Message Size = {format_bytes(msg_size)})"
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    # tests with fixed world_size=8 and varied message size
    fixed_world_size = 8
    sizes = [1024 * (2 ** k) for k in range(17)]  # 1 KB .. 64 MB
    ws, size_results = run_experiment(world_size=fixed_world_size, msg_sizes=sizes)
    print(f"Tests with fixed world_size={ws}")
    for sz, sec in size_results.items():
        print(f"{format_bytes(sz):>6} ({sz:>8} B) : {sec * 1e3:.3f} ms")
    # plot output
    plot_varying_message_size(size_results, world_size=ws)

    # tests with fixed message size and varied world_size
    fixed_size = 4 * 1024 * 1024
    world_sizes = [2, 4, 6, 8]
    rank_results = {}
    print(f"\nTests with fixed msg_size={format_bytes(fixed_size)}")
    for w in world_sizes:
        _, res = run_experiment(world_size=w, msg_sizes=[fixed_size])
        rank_results[w] = res[fixed_size]
        print(f"world_size={w:>2} : {res[fixed_size] * 1e3:.3f} ms")
    # plot output
    plot_varying_world_size(rank_results, msg_size=fixed_size)
