# Pod campaign checklist

Accumulated quirks and the bootstrap recipe (rung-4 lessons, 2026-07;
issue #24). The goal: zero rediscovery next campaign.

## Access
- The working ssh key is `~/.runpod/ssh/runpodctl-ssh-key` — NOT
  `~/.ssh/id_ed25519`, whatever the pod page says.
- Direct TCP (root@ip -p PORT) is the reliable channel; the proxy
  (`ssh.runpod.io`) drops long-running interactive sessions.
- Launch long jobs `nohup ... &`, capture the pid, disconnect; the ssh
  session WILL time out and the job must survive it.

## Python environment
- `pip install <anything> --break-system-packages` (PEP-668 pods).
- `experiments/analysis/toolkit.py` is deliberately numpy-only: scp it
  and you have the exact kernels with no toolchain at all.

## vanish on the pod (two routes)
1. Build on the pod (fewest assumptions, ~3 min):
   `curl https://sh.rustup.rs -sSf | sh -s -- -y`
   `. "$HOME/.cargo/env" && pip install maturin --break-system-packages`
   scp the repo (or a git archive), then
   `pip install . --break-system-packages` from the repo root.
2. Cross-build locally, scp the wheel:
   `pip install 'maturin[zig]' && rustup target add x86_64-unknown-linux-gnu`
   `maturin build --release --zig --target x86_64-unknown-linux-gnu`
   then `pip install vanish-*.whl --break-system-packages` on the pod.

## Discipline
- EVERY campaign job carries a verification gate: reproduce a known
  smaller instance exactly before the big run (rung 4 gated on exact
  rung-3 reproduction; keep that habit).
- Multi-prime verification for any MITM join (triple-prime keyed join
  pattern: two primes packed in the key, third verifies).
- Results come home as: log + raw payload + card in
  experiments/data/<dataset>/ (data doctrine) before the pod is
  stopped. Pods are ephemeral; anything not scp'd home is gone.
