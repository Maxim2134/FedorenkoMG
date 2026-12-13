import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI
from heat_common import (
    A_DOM, B_DOM, T0, T_END, EPS,
    u_init, u_left, u_right, get_decomposition, step_explicit_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=200)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--halo", type=int, default=16, help="Ширина граничного слоя K (обмен раз в K шагов)")
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    numprocs = comm.Get_size()

    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    left, right = comm_cart.Shift(direction=0, disp=1)

    N, M = args.N, args.M
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M
    c_diff = EPS * tau / (h * h)
    c_adv = tau / (2.0 * h)

    # Ограничиваем K минимальным размером блока, чтобы обмениваться только с ближайшими соседями
    rcounts_base, _, _, _ = get_decomposition(N + 1, numprocs, halo=0)
    K = 0 if numprocs == 1 else min(args.halo, int(np.min(rcounts_base)))

    rcounts, displs, rcounts_aux, displs_aux = get_decomposition(N + 1, numprocs, halo=K)
    has_left = rank_cart > 0
    has_right = rank_cart < numprocs - 1
    left_h = K if has_left else 0
    n_own = int(rcounts[rank_cart])
    n_aux = int(rcounts_aux[rank_cart])
    own_start = left_h
    own_end = left_h + n_own

    if rank_cart == 0:
        u_global = u_init(x).astype(np.float64)
        u_global[0] = u_left(T0)
        u_global[-1] = u_right(T0)
    else:
        u_global = None

    u_curr = np.empty(n_aux, dtype=np.float64)
    u_next = np.empty(n_aux, dtype=np.float64)
    dummy_buf = np.empty(max(1, K), dtype=np.float64)

    comm_cart.Barrier()
    t0 = MPI.Wtime()

    tc = MPI.Wtime()
    comm_cart.Scatterv(
        [u_global, rcounts_aux, displs_aux, MPI.DOUBLE] if rank_cart == 0 else None,
        [u_curr, n_aux, MPI.DOUBLE],
        root=0,
    )
    t_comm = MPI.Wtime() - tc

    step_chunk = M if numprocs == 1 else K
    m = 0
    while m < M:
        steps = min(step_chunk, M - m)
        for s in range(steps):
            lo = (1 + s) if has_left else 1
            hi = (n_aux - 1 - s) if has_right else (n_aux - 1)
            step_explicit_vec(u_curr, u_next, c_diff, c_adv, tau, lo=lo, hi=hi)
            t_next = T0 + (m + s + 1) * tau
            if not has_left:
                u_next[0] = u_left(t_next)
            if not has_right:
                u_next[-1] = u_right(t_next)
            u_curr, u_next = u_next, u_curr

        m += steps

        if m < M and numprocs > 1:
            tc = MPI.Wtime()
            send_r = u_curr[own_end - K:own_end]
            recv_l = u_curr[0:K] if has_left else dummy_buf
            comm_cart.Sendrecv(
                [send_r, K, MPI.DOUBLE], dest=right, sendtag=10,
                recvbuf=[recv_l, K, MPI.DOUBLE], source=left, recvtag=10,
            )

            send_l = u_curr[own_start:own_start + K]
            recv_r = u_curr[own_end:own_end + K] if has_right else dummy_buf
            comm_cart.Sendrecv(
                [send_l, K, MPI.DOUBLE], dest=left, sendtag=11,
                recvbuf=[recv_r, K, MPI.DOUBLE], source=right, recvtag=11,
            )
            t_comm += MPI.Wtime() - tc

    tc = MPI.Wtime()
    comm_cart.Gatherv(
        [u_curr[own_start:own_end], n_own, MPI.DOUBLE],
        [u_global, rcounts, displs, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )
    t_comm += MPI.Wtime() - tc

    comm_cart.Barrier()
    t_total = MPI.Wtime() - t0
    t_comm_max = comm_cart.reduce(t_comm, op=MPI.MAX, root=0)

    if rank_cart == 0:
        t_comp = max(0.0, t_total - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{N}_{M}.npy"
        if ref_path.exists():
            u_ref = np.load(ref_path)
            max_err = float(np.max(np.abs(u_global - u_ref)))
        else:
            max_err = -1.0
        print(
            f"[Sendrecv (K={K:2d})  | N={N} M={M} | p={numprocs:2d}] "
            f"total={t_total:.4f}s | comp={t_comp:.4f}s | comm={t_comm_max:.4f}s | max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                N, M, f"sendrecv_k{K}", numprocs, K,
                f"{t_total:.6f}", f"{t_comp:.6f}", f"{t_comm_max:.6f}", f"{max_err:.3e}"
            ])

    comm_cart.Free()


if __name__ == "__main__":
    main()