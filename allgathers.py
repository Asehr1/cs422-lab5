import os
import time
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import math

from broadcasts import find_free_port, format_bytes


# AllGather using a ring.
# `output` is a flat tensor of world_size equal chunks; on entry each rank's own
# chunk (index = rank) holds its contribution. On exit every chunk is filled.
# In step i, each rank sends chunk (rank - i) to its right neighbor and receives
# chunk (rank - i - 1) from its left neighbor, so after world_size - 1 steps
# every chunk has gone all the way around the ring.
def ring_allgather(output: torch.Tensor) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size == 1:
        return

    chunks = output.chunk(world_size)
    right = (rank + 1) % world_size
    left = (rank - 1) % world_size

    for step in range(world_size - 1):
        send_idx = (rank - step) % world_size
        recv_idx = (rank - step - 1) % world_size
        # Post send and recv together so neighbors don't deadlock waiting on each other
        send_req = dist.isend(chunks[send_idx], dst=right, tag=step)
        recv_req = dist.irecv(chunks[recv_idx], src=left, tag=step)
        recv_req.wait()  # must have this chunk before forwarding it next step
        send_req.wait()


# AllGather using recursive doubling.
# In step k (distance d = 2^k) each rank swaps everything it has gathered so far
# with partner rank ^ d, so the gathered block doubles every step: log2(p) steps.
#
# Non-power-of-two world sizes: let p2 = largest power of two <= p and
# r = p - p2. The r "extra" ranks (rank >= p2) first hand their chunk to
# rank - p2, the p2 "core" ranks run recursive doubling (each core rank v < r
# carries chunk v + p2 along with chunk v), then core ranks send the finished
# result back to their extra rank.
def recursive_doubling_allgather(output: torch.Tensor) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size == 1:
        return

    chunk = output.numel() // world_size
    p2 = 1 << (world_size.bit_length() - 1)
    r = world_size - p2

    def chunk_slices(start: int, count: int) -> list[torch.Tensor]:
        # Chunks held by core ranks [start, start+count): their own chunks plus
        # the chunks of their extra ranks. Both are contiguous ranges.
        slices = [output[start * chunk:(start + count) * chunk]]
        extra_hi = min(start + count, r)
        if start < extra_hi:
            slices.append(output[(start + p2) * chunk:(extra_hi + p2) * chunk])
        return slices

    # Extra ranks: hand chunk to core partner, then wait for the full result
    if rank >= p2:
        core = rank - p2
        dist.isend(output[rank * chunk:(rank + 1) * chunk], dst=core, tag=0).wait()
        dist.irecv(output, src=core, tag=1).wait()
        return

    if rank < r:
        extra = rank + p2
        dist.irecv(output[extra * chunk:(extra + 1) * chunk], src=extra, tag=0).wait()

    # Recursive doubling among the p2 core ranks
    d = 1
    step = 0
    while d < p2:
        partner = rank ^ d
        my_start = rank & ~(d - 1)  # start of the block of core ranks I hold
        partner_start = partner & ~(d - 1)
        reqs = []
        for i, s in enumerate(chunk_slices(my_start, d)):
            reqs.append(dist.isend(s, dst=partner, tag=2 + 2 * step + i))
        for i, s in enumerate(chunk_slices(partner_start, d)):
            reqs.append(dist.irecv(s, src=partner, tag=2 + 2 * step + i))
        for req in reqs:
            req.wait()
        d <<= 1
        step += 1

    if rank < r:
        dist.isend(output, dst=rank + p2, tag=1).wait()


# AllGather using swing algorithm
def swing_allgather(output: torch.Tensor) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size == 1:
        return

    chunks = output.chunk(world_size)

    # Gets the chunks that will be received; see formula for swing allgather
    # https://www.youtube.com/watch?v=mu4mS5idI-c - should implement this
    def chunk_slices(start: int, a_steps: int, l_steps: int) -> None:
        if l_steps == 0:
            to_rec.append(start)
            return
        else:
            x = 0
            count = 0
            while x <= a_steps:
                count += (-2) ** x
                x += 1
            if start % 2 == 0:
                chunk_slices((start + count) % world_size, a_steps, l_steps - 1)
                chunk_slices(start, a_steps, l_steps - 1)
            else:
                chunk_slices((start - count) % world_size, a_steps, l_steps - 1)
                chunk_slices(start, a_steps, l_steps - 1)
            return

    # Core
    step = 1
    to_send = [rank]
    to_rec = []
    while step <= math.log(world_size,2):
        st = round(math.log(world_size,2) - step)
        p_st = 0;
        x = 0

        #Calculate partner node according to swing allgather algorithm
        #This may also be the bugged part (partner calculation); is my math wrong?
        while x <= st:
            p_st += (-2) ** x
            x += 1
        partner = -1
        if rank % 2 == 0:
            partner = (rank + p_st) % world_size
        else:
            partner = (rank - p_st) % world_size

        #if rank == 0 or rank == 1:
            #print(f"{rank} {st} {p_st}")

        #Gets the chunks that will be received (in theory; likely currently bugged, see below comment)
        if step < 3:
            # Clear to_rec for chunk_slices
            to_rec.clear()
            chunk_slices(partner, round(math.log(world_size,2) - 1), step - 1)
        else:
            for i in range(world_size):
                if i not in to_send:
                    to_rec.insert(0, i)

        to_rec.sort()
        to_send.sort()
        for i, s in enumerate(to_send):
            #Needs to be done in one loop (instead of two) to avoid deadlock; see allgather ring above
            #print(f"\n{i}:{s}:{len(to_rec)}")
            #if rank == 0 or rank == 1 or rank == 2:
                #print(f"\n{rank}: Sending {s} to {partner}, receiving {to_rec[i]} from {partner} - ")
                #for j in to_rec:
                    #print(f"{j} ")
            send_req = (dist.isend(chunks[s], dst=partner, tag=2 + 2 * step + i))
            rec_req = (dist.irecv(chunks[to_rec[i]], src=partner, tag=2 + 2 * step + i))
            rec_req.wait()  # must have this chunk before forwarding it next step
            send_req.wait()

        for r in to_rec:
            to_send.append(r)
        #next step
        step += 1


ALGORITHMS = {
    "Ring": ring_allgather,
    "Recursive Doubling": recursive_doubling_allgather,
    "Swing": swing_allgather,
}


def make_output(msg_bytes: int, world_size: int, rank: int) -> torch.Tensor:
    # msg_bytes = total size of the gathered result; each rank contributes 1/world_size
    chunk_elems = max(1, msg_bytes // 4 // world_size)  # float32 = 4 bytes
    output = torch.empty(chunk_elems * world_size, dtype=torch.float32)
    output.chunk(world_size)[rank].fill_(float(rank))
    return output


def verify_correctness(algo_fn) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    chunk_elems = 256

    output = torch.empty(chunk_elems * world_size, dtype=torch.float32)
    output.chunk(world_size)[rank].copy_(
        torch.arange(chunk_elems, dtype=torch.float32) + rank * chunk_elems
    )

    algo_fn(output)
    expected = torch.arange(chunk_elems * world_size, dtype=torch.float32)
    assert torch.equal(output, expected), f"Rank {rank} gathered wrong data!"


def benchmark_size(algo_fn, msg_bytes: int, trials: int = 10, warmup: int = 2) -> float:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    output = make_output(msg_bytes, world_size, rank)

    for _ in range(warmup):
        algo_fn(output)

    times = []
    for _ in range(trials):
        dist.barrier()
        start = time.perf_counter()
        algo_fn(output)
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
        verify_correctness(algo_fn)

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
    output_path: str = "allgather_msg_size_vs_time.png",
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]

    all_sizes = []
    for idx, (algo_name, size_results) in enumerate(results_by_algo.items()):
        sizes = sorted(size_results.keys())
        all_sizes = sizes
        times_ms = [size_results[s] * 1e3 for s in sizes]
        ax.plot(sizes, times_ms, marker=markers[idx % len(markers)], linewidth=2, label=algo_name)

    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")

    tick_sizes = all_sizes[::2] if len(all_sizes) > 10 else all_sizes
    ax.set_xticks(tick_sizes)
    ax.set_xticklabels([format_bytes(s) for s in tick_sizes], rotation=30, ha="right")

    ax.set_xlabel("Message Size (total gathered)")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(f"AllGather: Message Size vs. Completion Time (Rank = {world_size})")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def plot_varying_world_size(
    results_by_algo: dict[str, dict[int, float]],
    msg_size: int,
    output_path: str = "allgather_rank_vs_time.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]

    all_ranks = []
    for idx, (algo_name, rank_results) in enumerate(results_by_algo.items()):
        ranks = sorted(rank_results.keys())
        all_ranks = ranks
        times_ms = [rank_results[r] * 1e3 for r in ranks]
        ax.plot(ranks, times_ms, marker=markers[idx % len(markers)], linewidth=2, label=algo_name)

    ax.set_xticks(all_ranks)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of Processes (Rank)")
    ax.set_ylabel("Completion Time (ms)")
    ax.set_title(
        f"AllGather: Rank vs. Completion Time (Message Size = {format_bytes(msg_size)})"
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
