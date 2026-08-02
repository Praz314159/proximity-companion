# s4_n128 — the S4 campaign binary (frozen provenance)

Standalone rust MITM enumerator that produced the S4 result
(2026-07-28): predicted N(128) = 3,758,482,820 = pod-measured ground
truth EXACTLY (262s, 252-core pod; gate at level 32 = 26,084 exact;
three-prime unanimity). Raw results live in
`experiments/data/s4-n128-census/`.

FROZEN: this crate is kept as the campaign's provenance, byte-for-byte
what ran on the pod. The living copy of the kernel is
`vanish::census::skeleton` (`skeleton_totals` / `skeleton_census`, python
bindings of the same names, golden pins from this run) — use that for
any new work; do not extend this crate.

Run recipe (matches the pod run):

    cargo build --release
    ./target/release/s4_n128 32 a8_32.txt <threads> samples_32.txt   # gate
    ./target/release/s4_n128 64 a8_64.txt <threads> samples_64.txt
