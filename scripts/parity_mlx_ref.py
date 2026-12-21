#!/usr/bin/env python3
"""Parity reference: Burger Factory Metal `bf16_mma_gemm` vs MLX `mx.matmul`.

Run this on mac-studio with oMLX's Python/MLX environment. It generates
deterministic random BF16 matrices A[M, K] and B[N, K], computes the MLX
references, dumps raw binaries to a temporary directory, invokes the built
`bf mma-dump` and `bf parity` binaries, and prints pass/fail plus exact error
metrics.

Example:
    python3 scripts/parity_mlx_ref.py
    python3 scripts/parity_mlx_ref.py --m 32 --n 4096 --k 2048 \
        --bf-bin target/release/bf
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, default=32, help="M dimension (default: 32)")
    ap.add_argument("--n", type=int, default=4096, help="N dimension (default: 4096)")
    ap.add_argument("--k", type=int, default=2048, help="K dimension (default: 2048)")
    ap.add_argument("--seed", type=int, default=42, help="MLX RNG seed (default: 42)")
    ap.add_argument(
        "--bf-bin",
        type=Path,
        default=None,
        help="Path to the `bf` binary (default: $BF_BIN or target/release/bf)",
    )
    ap.add_argument(
        "--tol-max",
        type=float,
        default=1e-3,
        help="Absolute max-diff tolerance passed to `bf parity` (default: 1e-3)",
    )
    ap.add_argument(
        "--tol-rms",
        type=float,
        default=1e-4,
        help="RMS-error tolerance passed to `bf parity` (default: 1e-4)",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Optional persistent directory for generated binaries (default: temp dir)",
    )
    return ap.parse_args()


def resolve_bf_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.is_file():
            return p
        raise SystemExit(f"bf binary not found at {p}")

    env = os.environ.get("BF_BIN")
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_file():
            return p
        raise SystemExit(f"BF_BIN points to missing file: {p}")

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "target" / "release" / "bf",
        repo_root / "target" / "debug" / "bf",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise SystemExit(
        "Could not find the `bf` binary. Build it with `cargo build --release` "
        "or pass --bf-bin /path/to/bf."
    )


def bf16_to_raw_bytes(arr) -> bytes:
    """Return raw little-endian BF16 bytes for an MLX bfloat16 array."""
    import mlx.core as mx
    import numpy as np

    f32 = np.array(arr.astype(mx.float32), dtype=np.float32)
    f32 = np.ascontiguousarray(f32, dtype="<f4")
    # Every BF16 value is exactly representable in FP32 with zero low 16 bits,
    # so shifting right by 16 recovers the exact BF16 bit pattern.
    bits = (f32.view("<u4") >> 16).astype("<u2")
    return bits.tobytes()


def f32_to_raw_bytes(arr) -> bytes:
    """Return raw little-endian FP32 bytes for an MLX array."""
    import mlx.core as mx
    import numpy as np

    f32 = np.array(arr.astype(mx.float32), dtype=np.float32)
    f32 = np.ascontiguousarray(f32, dtype="<f4")
    return f32.tobytes()


def run_command(
    cmd: list[str], *, check: bool, show_stderr: bool = True
) -> subprocess.CompletedProcess[str]:
    print("$ " + " ".join(cmd), flush=True)
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="" if res.stdout.endswith("\n") else "\n")
    if show_stderr and res.stderr:
        print(res.stderr, end="" if res.stderr.endswith("\n") else "\n", file=sys.stderr)
    if check and res.returncode != 0:
        raise SystemExit(f"command failed with exit code {res.returncode}: {' '.join(cmd)}")
    return res


def parse_report(stdout: str) -> dict | None:
    try:
        return json.loads(stdout)
    except Exception:
        return None


def main() -> int:
    args = parse_args()

    if args.m <= 0 or args.n <= 0 or args.k <= 0:
        raise SystemExit("M, N, K must all be positive")
    if args.m % 32 != 0 and args.m % 16 != 0:
        print(f"warning: M={args.m} is not a multiple of 16/32; kernel still supports it", file=sys.stderr)
    if args.n % 32 != 0 or args.k % 32 != 0:
        print(
            f"warning: N={args.n} / K={args.k} are not multiples of 32; kernel still supports it",
            file=sys.stderr,
        )

    try:
        import mlx.core as mx
    except Exception as exc:  # pragma: no cover - only run on mac-studio
        raise SystemExit(
            f"failed to import mlx.core ({exc}); run with oMLX's Python/MLX environment"
        ) from exc

    bf_bin = resolve_bf_bin(args.bf_bin)

    # Deterministic random BF16 inputs. Scale both operands by K^-0.25 so the
    # output entries are O(1), which makes the absolute tolerances meaningful.
    mx.random.seed(args.seed)
    scale = float(args.k) ** -0.25
    a = (mx.random.normal((args.m, args.k)) * scale).astype(mx.bfloat16)
    b = (mx.random.normal((args.n, args.k)) * scale).astype(mx.bfloat16)
    mx.eval(a, b)

    # FP32 reference (exact products of the BF16 inputs, FP32 accumulation).
    a32 = a.astype(mx.float32)
    b32 = b.astype(mx.float32)
    c_ref = mx.matmul(a32, b32.T)
    # BF16 matmul reference (MLX's own bfloat16 path).
    c_bf16 = mx.matmul(a, b.T).astype(mx.float32)
    mx.eval(c_ref, c_bf16)

    if args.workdir is not None:
        workdir = args.workdir.expanduser().resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        ctx = None
    else:
        ctx = tempfile.TemporaryDirectory(prefix="bf_parity_")
        workdir = Path(ctx.name)

    try:
        a_path = workdir / "A.bin"
        b_path = workdir / "B.bin"
        c_ref_path = workdir / "C_ref.bin"
        c_bf16_path = workdir / "C_bf16_ref.bin"
        c_metal_path = workdir / "C_metal.bin"

        a_path.write_bytes(bf16_to_raw_bytes(a))
        b_path.write_bytes(bf16_to_raw_bytes(b))
        c_ref_path.write_bytes(f32_to_raw_bytes(c_ref))
        c_bf16_path.write_bytes(f32_to_raw_bytes(c_bf16))

        print(
            f"Generated deterministic BF16 matrices: "
            f"M={args.m}, N={args.n}, K={args.k}, seed={args.seed}, scale={scale:.6g}"
        )
        print(f"Workdir: {workdir}")

        dump = run_command(
            [
                str(bf_bin),
                "mma-dump",
                "--a",
                str(a_path),
                "--b",
                str(b_path),
                "--out",
                str(c_metal_path),
                "-m",
                str(args.m),
                "-n",
                str(args.n),
                "-k",
                str(args.k),
            ],
            check=False,
        )
        if dump.returncode != 0 or not c_metal_path.is_file():
            print("bf mma-dump: FAIL")
            return 1
        if c_metal_path.stat().st_size != args.m * args.n * 4:
            print(
                f"bf mma-dump output size mismatch: got {c_metal_path.stat().st_size} bytes, "
                f"expected {args.m * args.n * 4}"
            )
            return 1

        parity_common = [
            "--tol-max",
            str(args.tol_max),
            "--tol-rms",
            str(args.tol_rms),
        ]

        res_fp32 = run_command(
            [
                str(bf_bin),
                "parity",
                "--ref-bin",
                str(c_ref_path),
                "--actual-bin",
                str(c_metal_path),
                *parity_common,
            ],
            check=False,
        )
        rep_fp32 = parse_report(res_fp32.stdout)
        passed_fp32 = res_fp32.returncode == 0

        # MLX's BF16 matmul returns BF16-rounded outputs, so comparing our
        # FP32 output against it is informational (it differs by up to BF16
        # quantization error). The FP32 matmul check above is the strict gate.
        res_bf16 = run_command(
            [
                str(bf_bin),
                "parity",
                "--ref-bin",
                str(c_bf16_path),
                "--actual-bin",
                str(c_metal_path),
                *parity_common,
            ],
            check=False,
            show_stderr=False,
        )
        rep_bf16 = parse_report(res_bf16.stdout)

        print()
        print("=== parity_mlx_ref summary ===")
        print(f"shape: M={args.m}, N={args.n}, K={args.k}, seed={args.seed}")
        print(f"bf binary: {bf_bin}")
        print(f"bf mma-dump: PASS")
        print(f"Metal vs MLX FP32 matmul: {'PASS' if passed_fp32 else 'FAIL'}")
        if rep_fp32 is not None:
            print(
                "  max_abs_diff={max_abs_diff} rms_err={rms_err} "
                "cosine_sim={cosine_sim} worst_index={worst_index}".format(**rep_fp32)
            )
        print("Metal vs MLX BF16 matmul (informational; MLX output is BF16-rounded):")
        if rep_bf16 is not None:
            print(
                "  max_abs_diff={max_abs_diff} rms_err={rms_err} "
                "cosine_sim={cosine_sim} worst_index={worst_index}".format(**rep_bf16)
            )
        else:
            print("  (no JSON report)")

        overall = passed_fp32
        print(
            f"overall: {'PASS' if overall else 'FAIL'} "
            f"(criterion: Metal FP32 output vs MLX FP32 matmul, "
            f"tol_max={args.tol_max}, tol_rms={args.tol_rms})"
        )
        return 0 if overall else 1
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
