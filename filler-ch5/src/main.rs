//! filler-ch5: tiled matrix multiply, played out on the CPU
//!
//! What are we achieving in this file?
//! Chapter 5 says tiling cuts global memory reads by the tile width. Here we
//! check that claim by counting. We write matmul twice in plain Rust: once
//! the naive way (every term of every dot product reads A and B from "global
//! memory"), and once tiled (each block copies tiles into "shared memory"
//! first). Both return C plus a read counter. If C matches exactly and the
//! counters come out 2x / 16x / 1.5x apart, the chapter's arithmetic holds.
//!
//! Why the CPU and not the GPU?
//! cuda-oxide's shared memory and barrier APIs aren't verified yet, and the
//! real tiled kernel is Stage 6. On the CPU we can play every thread
//! ourselves, one after another, and add a counter wherever a thread would
//! touch global memory. Nothing here is fast; it's a bookkeeping model.
//!
//! How it sits in memory
//! A, B and C are flat Vec<f32>s, row after row: spot (row, col) is at
//! row * width + col, the same layout as the GPU stages. In this file the
//! Vecs stand in for global memory.
//!
//! What gets counted
//! One "read" = one f32 fetched from A or B in global memory. Reads from
//! the tile arrays (shared memory) and from running totals (registers) are
//! not counted, because they never leave the chip.

/// Build a width x width matrix with small whole-number values.
/// Values are i % modulo (0, 1, 2, ... repeating), so every product and sum
/// is a small whole number, which f32 stores exactly. That means the naive
/// and tiled results can be compared with ==, with no rounding worries.
fn make_matrix(width: usize, modulo: usize) -> Vec<f32> {
    // usize = Rust's type for sizes and indices (64-bit on your machine).
    // On the CPU we index Vecs with it directly, so no `as` casts needed.

    // Vec::new() = an empty, growable list. `mut` because we add to it.
    let mut m = Vec::new();
    for i in 0..width * width {
        // push = add one value to the end of the Vec.
        m.push((i % modulo) as f32);
    }
    // Last line with no semicolon = the function's return value
    // (same idea as `if` used as an expression).
    m
}

/// Naive matmul: one "thread" per spot of C, reading straight from global
/// memory every time. Returns (C, number of global reads).
fn matmul_naive(a: &[f32], b: &[f32], width: usize) -> (Vec<f32>, usize) {
    // vec![value; count] = a Vec holding `count` copies of `value`.
    // C starts as all zeros and gets each spot written once.
    let mut c = vec![0.0f32; width * width];
    let mut reads = 0;

    // The two outer loops visit every spot of C: this is "one thread each".
    for row in 0..width {
        for col in 0..width {
            // The thread's running total: on the GPU this lives in a register.
            let mut total = 0.0;
            // Dot product: row `row` of A with column `col` of B.
            for k in 0..width {
                total += a[row * width + k] * b[k * width + col];
                // One value from A + one value from B, both from global memory.
                reads += 2;
            }
            // Write the spot of C once, at the end.
            c[row * width + col] = total;
        }
    }
    // Return both results as a tuple.
    (c, reads)
}

/// Tiled matmul: blocks of tile x tile threads, each block copying one pair
/// of tiles into "shared memory" per phase. Returns (C, number of global reads).
fn matmul_tiled(a: &[f32], b: &[f32], width: usize, tile: usize) -> (Vec<f32>, usize) {
    let mut c = vec![0.0f32; width * width];
    let mut reads = 0;

    // Blocks per side of C. Also the number of phases: each phase covers
    // `tile` terms of the dot product, and there are `width` terms in total.
    // div_ceil rounds up, so a width that isn't a multiple of tile still
    // gets covered (the last block / phase sticks out past the edge).
    let blocks = width.div_ceil(tile);

    // Every block of the grid. On the GPU these run at the same time;
    // here one after another. (by, bx) = block's (row, col) in the grid.
    for by in 0..blocks {
        for bx in 0..blocks {
            // The block's "shared memory": one A tile and one B tile,
            // tile * tile slots each, stored flat: slot (ty, tx) is at
            // ty * tile + tx. Fresh for every block, like a real block's
            // private slice.
            let mut a_tile = vec![0.0f32; tile * tile];
            let mut b_tile = vec![0.0f32; tile * tile];

            // Each thread's running total. On the GPU each lives in its own
            // thread's register; here we keep them in one Vec, one slot per
            // thread, indexed the same way as the tiles.
            let mut totals = vec![0.0f32; tile * tile];

            for ph in 0..blocks {
                // ---- LOAD: every thread copies one A value and one B value ----
                // (ty, tx) = the thread's (row, col) inside the block.
                for ty in 0..tile {
                    for tx in 0..tile {
                        // A: rows fixed by the block (by), columns slide with
                        // the phase (ph). The tile moves right along A.
                        let a_row = by * tile + ty;
                        let a_col = ph * tile + tx;
                        // Only read it if it's really inside A.
                        // && = "and": both must be true.
                        if a_row < width && a_col < width {
                            a_tile[ty * tile + tx] = a[a_row * width + a_col];
                            reads += 1; // one real global read
                        } else {
                            // Outside A: put 0.0 in the slot instead.
                            // 0 adds nothing to a dot product, so the totals
                            // stay correct. Not a read: we never touched A.
                            // It must still be written: otherwise the slot
                            // keeps the previous phase's value.
                            a_tile[ty * tile + tx] = 0.0;
                        }

                        // B: columns fixed by the block (bx), rows slide with
                        // the phase. The tile moves down B. Same check.
                        let b_row = ph * tile + ty;
                        let b_col = bx * tile + tx;
                        if b_row < width && b_col < width {
                            b_tile[ty * tile + tx] = b[b_row * width + b_col];
                            reads += 1;
                        } else {
                            b_tile[ty * tile + tx] = 0.0;
                        }
                    }
                }
                // "Barrier 1": the load loop is finished, so every slot is
                // filled before anyone computes.

                // ---- COMPUTE: every thread uses its row of a_tile and its
                // column of b_tile (mostly values OTHER threads loaded) ----
                for ty in 0..tile {
                    for tx in 0..tile {
                        for k in 0..tile {
                            // Same k trick as the naive version, inside the
                            // tile: k = column in a_tile, row in b_tile.
                            // Shared memory reads: not counted.
                            totals[ty * tile + tx] +=
                                a_tile[ty * tile + k] * b_tile[k * tile + tx];
                        }
                    }
                }
                // "Barrier 2": the compute loop is finished, so nobody is
                // still reading the tiles when the next phase overwrites them.
            }

            // ---- WRITE: each thread writes its spot of C once ----
            for ty in 0..tile {
                for tx in 0..tile {
                    let row = by * tile + ty;
                    let col = bx * tile + tx;
                    // Threads outside C did their share of the loading
                    // (real values or 0s for the others), but have no
                    // spot of C to write.
                    if row < width && col < width {
                        c[row * width + col] = totals[ty * tile + tx];
                    }
                }
            }
        }
    }
    (c, reads)
}

fn main() {
    // 1. The cases to run: (width, tile width, expected naive reads,
    //    expected tiled reads). Numbers worked out in the plan.
    //    _ inside a number is just a separator for reading: 524_288 = 524288.
    let cases = [
        (4, 2, 128, 64),           // fits exactly: saving = tile width (2x)
        (64, 16, 524_288, 32_768), // fits exactly: 16x
        (3, 2, 54, 36),            // sticks out: saving below tile width (1.5x)
    ];

    // 2. Run each case. `for (a, b, c, d) in cases` unpacks each tuple
    //    into four names in one go, so we don't write cases[i].0 etc.
    for (width, tile, naive_expected, tiled_expected) in cases {
        println!("--- width {width}, tile width {tile} ---");

        // 3. Build the inputs.
        let a = make_matrix(width, 7);
        let b = make_matrix(width, 5);

        // 4. Both versions.
        let (c_naive, reads_naive) = matmul_naive(&a, &b, width);
        let (c_tiled, reads_tiled) = matmul_tiled(&a, &b, width, tile);

        // 5. Same answer, and the read counts we predicted.
        assert_eq!(c_tiled, c_naive);
        assert_eq!(reads_naive, naive_expected);
        assert_eq!(reads_tiled, tiled_expected);

        let saving = reads_naive as f32 / reads_tiled as f32;
        println!("reads: naive {reads_naive}, tiled {reads_tiled}, saving {saving:.1}x");

        // 6. Stretch: compute-to-global-memory-access ratio (FLOP/B).
        //    FLOPs: width * width spots, width terms each, 2 ops per term
        //    (one multiply, one add) = 2 * width^3. Same for both versions.
        //    Bytes: reads * 4 (one f32 = 4 bytes).
        let flops = (2 * width * width * width) as f32;
        let ratio_naive = flops / (reads_naive * 4) as f32;
        let ratio_tiled = flops / (reads_tiled * 4) as f32;
        println!("FLOP/B: naive {ratio_naive:.2}, tiled {ratio_tiled:.2}");
    }

    // 7. Only reached if every assert passed.
    println!("all cases match");
}
