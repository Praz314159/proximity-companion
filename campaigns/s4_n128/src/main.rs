//! S4 of the N(128) out-of-sample check: EXACT count of the
//! G1-criterion census at level L via meet-in-the-middle.
//!
//! Skeleton slots e = 1..half-1 choose {skip, pair, half-slot},
//! plus sigma (the half exponent) and parity pi. The join splits
//! the slots into two halves; each half-enumeration is keyed on
//! (T mod L, |P| mod 2, vsum, used, m8 mod 8) where m8 = 8x the
//! linear fold-lattice address carried additively via the integer
//! alpha table. A hash-free sorted-array join per passing final
//! state yields exactly the budget+M1 pairs; the box (M2) and the
//! realization count (M3, verified mod three independent primes
//! with 64th roots of unity) finish the criterion. Counting ALL
//! realizations per pair gives the predicted census N.
//!
//! Gates: DP totals (window/pairs/skeletons) reproduced in-process;
//! at L = 32 the total must equal 26,084 exactly (stage-67-certified
//! counting instrument) before any level-64 run is trusted.
//!
//! Usage: s4_n128 <level> <a8_file> [threads] [sample_out]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const MAXK: usize = 15;
const PRIMES: [u64; 3] = [2_130_706_433, 2_013_265_921, 2_281_701_377];
const SAMPLE_CAP: usize = 100_000;

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

fn pow_mod(mut b: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    b %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b, p);
        }
        b = mul_mod(b, b, p);
        e >>= 1;
    }
    r
}

fn prime_factors(p: u64) -> Vec<u64> {
    match p {
        2_130_706_433 => vec![2, 127],
        2_013_265_921 => vec![2, 3, 5],
        2_281_701_377 => vec![2, 17],
        _ => unreachable!(),
    }
}

fn root_of_order(l: u64, p: u64) -> u64 {
    let fs = prime_factors(p);
    let mut g = 2u64;
    while !fs.iter().all(|&q| pow_mod(g, (p - 1) / q, p) != 1) {
        g += 1;
    }
    pow_mod(g, (p - 1) / l, p)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct Par {
    l: usize,
    half: usize,
    quarter: usize,
    lg: i32,
    k: usize,
    a8: Vec<[i16; MAXK]>,      // row j-1 = 8*alpha_j, j = 1..l-1
    pow_w: [Vec<u64>; 3],      // w^e per prime, e = 0..l-1
    one_minus: [Vec<u64>; 3],  // (1 - w^e) mod p, e = 0..l-1
}

impl Par {
    fn new(l: usize, a8_path: &str) -> Par {
        let lg = (l as f64).log2() as i32;
        let k = l / 4 - 1;
        let txt = fs::read_to_string(a8_path).expect("a8 file");
        let mut a8 = Vec::new();
        for line in txt.lines() {
            let mut row = [0i16; MAXK];
            for (c, tok) in line.split_whitespace().enumerate() {
                row[c] = tok.parse().unwrap();
            }
            a8.push(row);
        }
        assert_eq!(a8.len(), l - 1, "a8 rows");
        let mut pow_w: [Vec<u64>; 3] = Default::default();
        let mut one_minus: [Vec<u64>; 3] = Default::default();
        for (i, &p) in PRIMES.iter().enumerate() {
            let w = root_of_order(l as u64, p);
            assert_eq!(pow_mod(w, l as u64, p), 1);
            assert_ne!(pow_mod(w, l as u64 / 2, p), 1);
            let mut pw = vec![1u64; l];
            for e in 1..l {
                pw[e] = mul_mod(pw[e - 1], w, p);
            }
            one_minus[i] = pw.iter().map(|&x| (1 + p - x) % p).collect();
            pow_w[i] = pw;
        }
        Par { l, half: l / 2, quarter: l / 4, lg, k, a8, pow_w, one_minus }
    }
}

// ------------------------------------------------------------------ DP
fn dp_pins(par: &Par) -> (u128, u128, u128) {
    let (l, half) = (par.l, par.half);
    let vmax: usize = (1..half).map(|e| 2 * gcd(e, l)).sum();
    let nu = half + 1;
    let dim = l * 2 * (vmax + 1) * nu;
    let idx = |t: usize, pb: usize, vs: usize, u: usize| {
        ((t * 2 + pb) * (vmax + 1) + vs) * nu + u
    };
    let mut f = vec![0u64; dim];
    f[idx(0, 0, 0, 0)] = 1;
    for e in 1..half {
        let v = gcd(e, l);
        let mut g = f.clone();
        for t in 0..l {
            for pb in 0..2 {
                for vs in 0..=vmax {
                    for u in 0..=half {
                        let w = f[idx(t, pb, vs, u)];
                        if w == 0 {
                            continue;
                        }
                        if vs + 2 * v <= vmax && u + 2 <= half {
                            g[idx((t + 2 * e) % l, 1 - pb, vs + 2 * v, u + 2)] += w;
                        }
                        if vs + v <= vmax && u + 1 <= half {
                            g[idx((t + e) % l, pb, vs + v, u + 1)] += w;
                        }
                    }
                }
            }
        }
        f = g;
    }
    let mut window = 0u128;
    for sp in 0..2usize {
        for t in 0..l {
            for pb in 0..2 {
                for vs in 0..=vmax {
                    window += f[idx(t, pb, vs, half - sp)] as u128;
                }
            }
        }
    }
    let mut pairs = 0u128;
    let mut groups: HashMap<(usize, usize, usize, usize), u64> = HashMap::new();
    for c in build_combos(par) {
        if c.vs < 0 || c.vs as usize > vmax {
            continue;
        }
        let w = f[idx(c.t, c.pbar as usize, c.vs as usize, c.used as usize)];
        if w > 0 {
            pairs += w as u128;
            groups.insert((c.sp as usize, c.t, c.pbar as usize, c.vs as usize), w);
        }
    }
    let skels: u128 = groups.values().map(|&w| w as u128).sum();
    (window, pairs, skels)
}

// -------------------------------------------------------------- combos
#[derive(Clone)]
struct Combo {
    sp: u32,
    pi: u32,
    t: usize,
    pbar: u32,
    vs: i64,
    used: i64,
    leaf: [i16; MAXK],
}

fn build_combos(par: &Par) -> Vec<Combo> {
    let (l, half) = (par.l, par.half);
    let mut out = Vec::new();
    for sp in 0..2u32 {
        let used = (half - sp as usize) as i64;
        for pi in 0..2u32 {
            for t in 0..l {
                for pbar in 0..2u32 {
                    let eps_neg = (pbar + sp + pi) % 2 == 1;
                    let t2 = if eps_neg { t } else { (t + half) % l };
                    if t2 == 0 {
                        continue;
                    }
                    let vs = (half as i64) * (par.lg as i64 - 2)
                        + gcd(t2, l) as i64
                        - (half as i64) * sp as i64;
                    if vs < 0 {
                        continue;
                    }
                    let mut leaf = [0i16; MAXK];
                    let scale = par.lg as i16 - 2 - sp as i16;
                    for c in 0..par.k {
                        leaf[c] = scale * par.a8[half - 1][c] + par.a8[t2 - 1][c];
                    }
                    out.push(Combo { sp, pi, t, pbar, vs, used, leaf });
                }
            }
        }
    }
    out
}

// ------------------------------------------------------- side machinery
fn pack_key(t: usize, pbar: u32, vs: i64, used: i64, m8mod: &[u8]) -> u128 {
    let mut key = (t as u128)
        | ((pbar as u128) << 6)
        | (((vs as u128) & 0x1ff) << 7)
        | (((used as u128) & 0x3f) << 16);
    let mut sh = 22;
    for &m in m8mod {
        key |= (m as u128) << sh;
        sh += 3;
    }
    key
}

struct AEntry {
    key: u128,
    m8: [i16; MAXK],
    hmask: u64,
    pmask: u64,
}

struct SideState {
    t: usize,
    pbar: u32,
    vs: i64,
    used: i64,
    m8: [i16; MAXK],
    hmask: u64,
    pmask: u64,
}

fn eval_side(par: &Par, slots: &[usize], code: usize) -> SideState {
    let l = par.l;
    let mut s = SideState {
        t: 0, pbar: 0, vs: 0, used: 0,
        m8: [0i16; MAXK], hmask: 0, pmask: 0,
    };
    let mut c = code;
    for &e in slots {
        let ch = c % 3;
        c /= 3;
        match ch {
            1 => {
                // pair: {e, e+half}
                s.t = (s.t + 2 * e) % l;
                s.pbar ^= 1;
                s.vs += 2 * gcd(e, l) as i64;
                s.used += 2;
                s.pmask |= 1 << e;
                let j = (2 * e) % l;
                for i in 0..par.k {
                    s.m8[i] -= par.a8[j - 1][i];
                }
            }
            2 => {
                // half-slot: one of {e, e+half}
                s.t = (s.t + e) % l;
                s.vs += gcd(e, l) as i64;
                s.used += 1;
                s.hmask |= 1 << e;
                for i in 0..par.k {
                    s.m8[i] -= par.a8[e - 1][i];
                }
            }
            _ => {}
        }
    }
    s
}

fn build_a_table(par: &Par, slots: &[usize]) -> Vec<AEntry> {
    let n: usize = 3usize.pow(slots.len() as u32);
    let mut tab = Vec::with_capacity(n);
    for code in 0..n {
        let s = eval_side(par, slots, code);
        let mut m8mod = [0u8; MAXK];
        for i in 0..par.k {
            m8mod[i] = (s.m8[i].rem_euclid(8)) as u8;
        }
        tab.push(AEntry {
            key: pack_key(s.t, s.pbar, s.vs, s.used, &m8mod[..par.k]),
            m8: s.m8,
            hmask: s.hmask,
            pmask: s.pmask,
        });
    }
    tab.sort_unstable_by_key(|e| e.key);
    tab
}

// -------------------------------------------------------- realizations
struct Opt {
    f: [u64; 3],
    sum: usize,
    par: u32,
    exps: [u16; 2],
    nexp: u8,
}

#[derive(Default)]
struct Stats {
    m1: u64,
    m2: u64,
    solvable: u64,
    sols: u64,
    mismatch: u64,
}

#[allow(clippy::too_many_arguments)]
fn count_real(
    par: &Par,
    combo: &Combo,
    hmask: u64,
    pmask: u64,
    m: &[i32],
    stats: &mut Stats,
    samples: &mut Vec<Vec<u16>>,
    sample_cap: usize,
) -> u64 {
    let (l, half, quarter) = (par.l, par.half, par.quarter);
    // base: pairs and sigma
    let mut base_prod = [1u64; 3];
    let mut base_sum = 0usize;
    let mut base_exps: Vec<u16> = Vec::with_capacity(half);
    for e in 1..half {
        if pmask >> e & 1 == 1 {
            for (i, &p) in PRIMES.iter().enumerate() {
                base_prod[i] = mul_mod(base_prod[i], par.one_minus[i][e], p);
                base_prod[i] = mul_mod(base_prod[i], par.one_minus[i][e + half], p);
            }
            base_sum += 2 * e + half;
            base_exps.push(e as u16);
            base_exps.push((e + half) as u16);
        }
    }
    if combo.sp == 1 {
        for (i, &p) in PRIMES.iter().enumerate() {
            base_prod[i] = mul_mod(base_prod[i], par.one_minus[i][half], p);
        }
        base_sum += half;
        base_exps.push(half as u16);
    }
    // option groups over half-slot pairs (c, half-c) and the torsion slot
    let mut groups: Vec<Vec<Opt>> = Vec::new();
    for c in 1..quarter {
        let inc = hmask >> c & 1 == 1;
        let incc = hmask >> (half - c) & 1 == 1;
        if !inc && !incc {
            continue;
        }
        let mv = m[c - 1];
        let mut opts = Vec::new();
        let xcs: &[i32] = if inc { &[0, 1] } else { &[-1] };
        let xccs: &[i32] = if incc { &[0, 1] } else { &[-1] };
        for &xc in xcs {
            for &xcc in xccs {
                let tot = xc.max(0) - xcc.max(0);
                if tot != mv {
                    continue;
                }
                let mut o = Opt {
                    f: [1; 3], sum: 0, par: 0, exps: [0; 2], nexp: 0,
                };
                if inc {
                    let e = c + half * xc as usize;
                    for (i, &p) in PRIMES.iter().enumerate() {
                        o.f[i] = mul_mod(o.f[i], par.one_minus[i][e], p);
                    }
                    o.sum += e;
                    o.par ^= xc as u32 & 1;
                    o.exps[o.nexp as usize] = e as u16;
                    o.nexp += 1;
                }
                if incc {
                    let e = (half - c) + half * xcc as usize;
                    for (i, &p) in PRIMES.iter().enumerate() {
                        o.f[i] = mul_mod(o.f[i], par.one_minus[i][e], p);
                    }
                    o.sum += e;
                    o.par ^= xcc as u32 & 1;
                    o.exps[o.nexp as usize] = e as u16;
                    o.nexp += 1;
                }
                opts.push(o);
            }
        }
        if opts.is_empty() {
            return 0;
        }
        groups.push(opts);
    }
    if hmask >> quarter & 1 == 1 {
        let mut opts = Vec::new();
        for x in 0..2usize {
            let e = quarter + half * x;
            let mut o = Opt { f: [1; 3], sum: e, par: x as u32, exps: [e as u16, 0], nexp: 1 };
            for (i, &p) in PRIMES.iter().enumerate() {
                o.f[i] = mul_mod(o.f[i], par.one_minus[i][e], p);
            }
            opts.push(o);
        }
        groups.push(opts);
    }
    // DFS over groups
    let lq = (l / 4) as u64;
    let mut count = 0u64;
    let mut stack: Vec<u16> = Vec::with_capacity(half);
    dfs(par, combo, &groups, 0, base_prod, base_sum, 0,
        &mut stack, &mut count, stats, samples, sample_cap, lq, &base_exps);
    count
}

#[allow(clippy::too_many_arguments)]
fn dfs(
    par: &Par,
    combo: &Combo,
    groups: &[Vec<Opt>],
    depth: usize,
    prod: [u64; 3],
    sum: usize,
    parity: u32,
    stack: &mut Vec<u16>,
    count: &mut u64,
    stats: &mut Stats,
    samples: &mut Vec<Vec<u16>>,
    sample_cap: usize,
    lq: u64,
    base_exps: &[u16],
) {
    if depth == groups.len() {
        if parity != combo.pi {
            return;
        }
        let s = sum % par.l;
        let mut eq = 0;
        for (i, &p) in PRIMES.iter().enumerate() {
            let rhs = mul_mod(lq % p, (1 + par.pow_w[i][s]) % p, p);
            if prod[i] == rhs {
                eq += 1;
            }
        }
        if eq == 3 {
            *count += 1;
            if samples.len() < sample_cap {
                let mut e_full: Vec<u16> = base_exps.to_vec();
                e_full.extend_from_slice(stack);
                e_full.sort_unstable();
                samples.push(e_full);
            }
        } else if eq > 0 {
            stats.mismatch += 1;
        }
        return;
    }
    for o in &groups[depth] {
        let mut np = prod;
        for (i, &p) in PRIMES.iter().enumerate() {
            np[i] = mul_mod(np[i], o.f[i], p);
        }
        let n0 = stack.len();
        for j in 0..o.nexp as usize {
            stack.push(o.exps[j]);
        }
        dfs(par, combo, groups, depth + 1, np, sum + o.sum,
            parity ^ o.par, stack, count, stats, samples, sample_cap,
            lq, base_exps);
        stack.truncate(n0);
    }
}

// ----------------------------------------------------------------- main
fn main() {
    let args: Vec<String> = env::args().collect();
    let level: usize = args[1].parse().unwrap();
    let a8_path = &args[2];
    let nthreads: usize = args
        .get(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or_else(|| std::thread::available_parallelism().unwrap().get());
    let sample_out = args.get(4).cloned();

    let t0 = Instant::now();
    let par = Par::new(level, a8_path);
    println!("s4_n128 level {} threads {}", level, nthreads);

    let (window, pairs, skels) = dp_pins(&par);
    println!("DP pins: window {} pairs {} skeletons {}", window, pairs, skels);
    match level {
        32 => assert_eq!(
            (window, pairs, skels),
            (3_492_117, 356_588, 178_304),
            "DP pins vs S3-certified level-32 totals"
        ),
        64 => assert_eq!(
            (window, pairs, skels),
            (106_495_542_464_222, 3_049_510_275_016, 1_524_755_137_544),
            "DP pins vs S2/S3-certified level-64 totals"
        ),
        _ => {}
    }

    let combos = build_combos(&par);
    println!("combos: {}", combos.len());

    let na = (par.half - 1) / 2;
    let a_slots: Vec<usize> = (1..=na).collect();
    let b_slots: Vec<usize> = (na + 1..par.half).collect();
    let atab = build_a_table(&par, &a_slots);
    println!(
        "A side: {} slots, {} entries, built+sorted in {:.1}s",
        na, atab.len(), t0.elapsed().as_secs_f64()
    );
    let max_vs_a: i64 = a_slots.iter().map(|&e| 2 * gcd(e, par.l) as i64).sum();
    let max_used_a: i64 = 2 * na as i64;

    let nb_codes: usize = 3usize.pow(b_slots.len() as u32);
    let chunk = 8192usize;
    let nchunks = nb_codes.div_ceil(chunk);
    let next_chunk = AtomicUsize::new(0);
    let global = Mutex::new((Stats::default(), Vec::<Vec<u16>>::new()));
    let per_thread_cap = SAMPLE_CAP / nthreads + 1;

    std::thread::scope(|scope| {
        for _ in 0..nthreads {
            scope.spawn(|| {
                let mut st = Stats::default();
                let mut samples: Vec<Vec<u16>> = Vec::new();
                loop {
                    let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if ci >= nchunks {
                        break;
                    }
                    let lo = ci * chunk;
                    let hi = (lo + chunk).min(nb_codes);
                    for code in lo..hi {
                        let b = eval_side(&par, &b_slots, code);
                        for c in combos.iter() {
                            let vs_a = c.vs - b.vs;
                            if vs_a < 0 || vs_a > max_vs_a {
                                continue;
                            }
                            let used_a = c.used - b.used;
                            if used_a < 0 || used_a > max_used_a {
                                continue;
                            }
                            let t_a = (c.t + par.l - b.t) % par.l;
                            let pbar_a = c.pbar ^ b.pbar;
                            let mut req = [0u8; MAXK];
                            for i in 0..par.k {
                                let v = -(b.m8[i] as i32 + c.leaf[i] as i32);
                                req[i] = v.rem_euclid(8) as u8;
                            }
                            let key = pack_key(t_a, pbar_a, vs_a, used_a,
                                               &req[..par.k]);
                            let mut ix = atab.partition_point(|e| e.key < key);
                            while ix < atab.len() && atab[ix].key == key {
                                let a = &atab[ix];
                                ix += 1;
                                st.m1 += 1;
                                let mut m = [0i32; MAXK];
                                for i in 0..par.k {
                                    let tot = a.m8[i] as i32 + b.m8[i] as i32
                                        + c.leaf[i] as i32;
                                    debug_assert_eq!(tot.rem_euclid(8), 0);
                                    m[i] = tot / 8;
                                }
                                let hmask = a.hmask | b.hmask;
                                let pmask = a.pmask | b.pmask;
                                let mut inbox = true;
                                for cc in 1..par.quarter {
                                    let lo_b = -((hmask >> (par.half - cc) & 1) as i32);
                                    let hi_b = (hmask >> cc & 1) as i32;
                                    if m[cc - 1] < lo_b || m[cc - 1] > hi_b {
                                        inbox = false;
                                        break;
                                    }
                                }
                                if !inbox {
                                    continue;
                                }
                                st.m2 += 1;
                                let x = count_real(&par, c, hmask, pmask,
                                                   &m[..par.k], &mut st,
                                                   &mut samples, per_thread_cap);
                                if x > 0 {
                                    st.solvable += 1;
                                    st.sols += x;
                                }
                            }
                        }
                    }
                }
                let mut g = global.lock().unwrap();
                g.0.m1 += st.m1;
                g.0.m2 += st.m2;
                g.0.solvable += st.solvable;
                g.0.sols += st.sols;
                g.0.mismatch += st.mismatch;
                g.1.append(&mut samples);
            });
        }
    });

    let (st, samples) = global.into_inner().unwrap();
    println!(
        "join done in {:.1}s: m1 pairs {} m2 pairs {} solvable pairs {} \
         SOLUTIONS {} prime-mismatch {}",
        t0.elapsed().as_secs_f64(),
        st.m1, st.m2, st.solvable, st.sols, st.mismatch
    );
    assert_eq!(st.mismatch, 0, "three-prime verification must be unanimous");

    if let Some(path) = sample_out {
        let mut fh = fs::File::create(&path).unwrap();
        for e in &samples {
            let strs: Vec<String> = e.iter().map(|x| x.to_string()).collect();
            writeln!(fh, "{}", strs.join(" ")).unwrap();
        }
        println!("samples: {} -> {}", samples.len(), path);
    }

    match level {
        32 => {
            println!("GATE level 32: SOLUTIONS {} expect 26084 -> {}",
                     st.sols, if st.sols == 26_084 { "PASS" } else { "FAIL" });
            assert_eq!(st.sols, 26_084);
        }
        64 => {
            let gt = 3_758_482_820u64;
            println!("S4 VERDICT level 64: predicted N(128) = {} \
                      ground truth {} -> {}",
                     st.sols, gt,
                     if st.sols == gt { "EXACT MATCH" } else { "MISMATCH" });
        }
        _ => {}
    }
}
