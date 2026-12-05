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
                send_reqs.append(dist.isend(tensor, dst=dst, tag=stride))
        elif rel_rank < 2 * stride:
            src_rel = rel_rank - stride
            sender = (src_rel + src) % world_size
            req = dist.irecv(tensor, src=sender, tag=stride)
            # Must finish receiving before forwarding in later rounds
            req.wait() 

        stride <<= 1

    for req in send_reqs:
        req.wait()

# Broadcast tensor from src to all ranks using a binary tree.
def binary_tree_broadcast(tensor: torch.Tensor, src: int = 0) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size == 1:
        return

    rel_rank = (rank - src) % world_size

    # Receive from parent first so tensor is ready before forwarding to children
    if rel_rank > 0:
        parent_rel = (rel_rank - 1) // 2
        parent = (parent_rel + src) % world_size
        req = dist.irecv(tensor, src=parent, tag=0)
        req.wait()

    send_reqs = []
    for child_rel in (2 * rel_rank + 1, 2 * rel_rank + 2):
        if child_rel < world_size:
            child = (child_rel + src) % world_size
            send_reqs.append(dist.isend(tensor, dst=child, tag=0))

    for req in send_reqs:
        req.wait()


ALGORITHMS = {
    "Binomial Tree": binomial_tree_broadcast,
    "Binary Tree": binary_tree_broadcast,
}


def verify_correctness(algo_fn, src: int = 0) -> None:
    rank = dist.get_rank()
    num_floats = 1024
    if rank == src:
        tensor = torch.arange(num_floats, dtype=torch.float32)
    else:
        tensor = torch.empty(num_floats, dtype=torch.float32)

    algo_fn(tensor, src=src)
    expected = torch.arange(num_floats, dtype=torch.float32)
    assert torch.equal(tensor, expected), f"Rank {rank} received wrong data!"


def benchmark_size(
    algo_fn, msg_bytes: int, trials: int = 10, warmup: int = 2, src: int = 0
) -> float:
    rank = dist.get_rank()
    num_elements = max(1, msg_bytes // 4)  # float32 = 4 bytes

    if rank == src:
        tensor = torch.ones(num_elements, dtype=torch.float32)
    else:
        tensor = torch.empty(num_elements, dtype=torch.float32)

    for _ in range(warmup):
        algo_fn(tensor, src=src)

    times = []
    for _ in range(trials):
        dist.barrier()
        start = time.perf_counter()
        algo_fn(tensor, src=src)
        elapsed = time.perf_counter() - start

        t = torch.tensor([elapsed], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        times.append(t.item())

    return sum(times) / len(times)


def worker(
    rank: int,
    world_size: int,
    port: str,
    algo_name: str,
    msg_sizes: list[int],
    out_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port

    algo_fn = ALGORITHMS[algo_name]
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        verify_correctness(algo_fn, src=0)

        results = {}
        for size in msg_sizes:
            results[size] = benchmark_size(algo_fn, size)

        if rank == 0:
            out_queue.put((world_size, results))
    finally:
        dist.destroy_process_group()


def run_experiment(
    algo_name: str, world_size: int, msg_sizes: list[int], port: str | None = None
):
    if port is None:
        port = find_free_port()
    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    mp.spawn(
        worker,
        args=(world_size, port, algo_name, msg_sizes, out_queue),
        nprocs=world_size,
        join=True,
    )
    return out_queue.get()


def plot_varying_message_size(
    results_by_algo: dict[str, dict[int, float]],
    world_size: int,
    output_path: str = "broadcast_msg_size_vs_time.png",
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]

    all_sizes = []
    for idx, (algo_name, size_results) in enumerate(results_by_algo.items()):
        sizes = sorted(size_results.keys())
        all_sizes = sizes
        times_ms = [size_results[s] * 1e3 for s in sizes]
        ax.plot(
            sizes,
            times_ms,
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=algo_name,
        )

    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")

    tick_sizes = all_sizes[::2] if len(all_sizes) > 10 else all_sizes
    ax.set_xticks(tick_sizes)
    ax.set_xticklabels([format_bytes(s) for s in tick_sizes], rotation=30, ha="right")

    ax.set_xlabel("Message Size")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(f"Broadcast: Message Size vs. Completion Time (Rank = {world_size})")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def plot_varying_world_size(
    results_by_algo: dict[str, dict[int, float]],
    msg_size: int,
    output_path: str = "broadcast_rank_vs_time.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]

    all_ranks = []
    for idx, (algo_name, rank_results) in enumerate(results_by_algo.items()):
        ranks = sorted(rank_results.keys())
        all_ranks = ranks
        times_ms = [rank_results[r] * 1e3 for r in ranks]
        ax.plot(
            ranks,
            times_ms,
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=algo_name,
        )

    ax.set_xticks(all_ranks)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of Processes (Rank)")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(
        f"Broadcast: Rank vs. Completion Time (Message Size = {format_bytes(msg_size)})"
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    # 1) tests with fixed world_size=8 and varied message size
    fixed_world_size = 8
    sizes = [1024 * (2 ** k) for k in range(17)]  # 1 KB .. 64 MB
    msg_size_results = {}

    for algo_name in ALGORITHMS:
        ws, res = run_experiment(algo_name, world_size=fixed_world_size, msg_sizes=sizes)
        msg_size_results[algo_name] = res
        print(f"\nTesting {algo_name} with fixed world_size={ws}")
        for sz, sec in res.items():
            print(f"{format_bytes(sz):>6} ({sz:>8} B) : {sec * 1e3:.3f} ms")

    plot_varying_message_size(msg_size_results, world_size=fixed_world_size)

    # tests with fixed message size and varied world_size
    fixed_size = 4 * 1024 * 1024
    world_sizes = [2, 4, 6, 8]
    rank_sweep_results = {}

    for algo_name in ALGORITHMS:
        rank_sweep_results[algo_name] = {}
        print(f"\nTesting {algo_name} with fixed msg_size={format_bytes(fixed_size)}")
        for w in world_sizes:
            _, res = run_experiment(algo_name, world_size=w, msg_sizes=[fixed_size])
            rank_sweep_results[algo_name][w] = res[fixed_size]
            print(f"world_size={w:>2} : {res[fixed_size] * 1e3:.3f} ms")

    plot_varying_world_size(rank_sweep_results, msg_size=fixed_size)
