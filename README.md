# corrosion

GPU programming in Rust, from first kernel to tensor cores.

A ten-stage learning path through CUDA, written entirely in Rust with
NVIDIA's cuda-oxide: the classic parallel algorithms, kernel
optimization, and a small autograd engine at the end. Each stage is
its own crate in this workspace, with Programming Massively Parallel
Processors (PMPP) as the theory track.

| Stage | Project                                | Stack               |
|-------|----------------------------------------|---------------------|
| 0     | Hello, buffer                          | cuda-oxide          |
| 1     | Naive matmul                           | cuda-oxide          |
| 2     | Grayscale image                        | cuda-oxide + image  |
| 3     | Bandwidth benchmark, histogram         | cuda-oxide          |
| 4     | Reduction, scan, radix sort            | cuda-oxide          |
| 5     | N-body                                 | cuda-oxide + image  |
| 6     | Tiled matmul                           | cuda-oxide          |
| 7     | The CUDA ladder                        | cuda-oxide + Nsight |
| 8     | Baby PyTorch                           | cuda-oxide          |
| 9     | Reading PTX, the compiler, drivers     | —                   |

Side projects, between stages:

| Crate         | What it does                                                  | After      |
|---------------|---------------------------------------------------------------|------------|
| `filler-ch4`  | Device query (SM count, the four per-SM pools) and the PMPP   | PMPP ch. 4 |
|               | ch. 4 arithmetic: blocks, warps, waves, occupancy, data edge  |            |
| `filler-ch5`  | Tiled matmul played out on the CPU (no GPU): counts global    | PMPP ch. 5 |
|               | memory reads, naive vs tiled, with boundary checks and FLOP/B |            |

Requires an NVIDIA GPU, CUDA toolkit 13.0+, clang-21 and cargo-oxide.
The pinned nightly toolchain is set in `rust-toolchain.toml`; run
`cargo oxide doctor` to check your setup. `filler-ch5` is plain Rust
and runs with `cargo run`.

## License

MIT OR Apache-2.0