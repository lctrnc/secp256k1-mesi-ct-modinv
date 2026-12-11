# Hardened Constant-Time Secp256k1 Modular Inversion & MESI-Hybrid Hedged ECDSA Nonce Pipeline

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE.txt)
[![AI Training: Disallowed (EU CDSM Art. 4(3) & EU AI Act)](https://img.shields.io/badge/AI%20Training-Disallowed%20(EU%20CDSM%204(3))-red.svg)](NOTICE)

**Author:** Andrés Sebastián Pirolo (ORCID: [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))  
**Contact & Commercial Licensing:** `lctrnc1@gmail.com` / `andrespirolo@gmail.com`  
**Supersedes:** April 2026 preprint `doi:10.5281/zenodo.19645514` (forensic erratum & full constant-time replacement)  
**Target Venue:** *Journal of Cryptographic Engineering* (Springer) / Zenodo Archival Release  

---

## Overview

This repository provides a **zero-dependency C++17/20** dual-modulus ($\mathbb{F}_p$ and $\mathbb{F}_n$) modular inversion and hedged ECDSA nonce-derivation engine for `secp256k1`, accompanied by a reproducible multi-compiler (`GCC` / `Clang`), dual-architecture (`x86-64` / `ARM64`), and formal taint-tracking (`Valgrind / ctgrind`) audit suite.

### Key Contributions
1. **Forensic Audit & Replacement of April 2026 Preprint (`10.5281/zenodo.19645514`):** Documents two silent 256-bit arithmetic bugs in the legacy Binary GCD prototype (0/1,000 accuracy on random inputs), modulus conflation ($p$ vs. $n$), and severe timing leakage ($\max|t| > 2400$).
2. **Compiler-Induced Side-Channel Discovery (GCC 12 `-O3`):** Demonstrates in assembly and via `dudect` that `borrow = (ai < bi) ? 1 : 0` inside constant-modulus `sub_256` compiles to secret-dependent `jc` jumps ($\max|t| = 1270.95$ in Fermat $mod n$; $51.03$ in SafeGCD $mod n$). Replacing it with arithmetic sign-bit extraction plus a value barrier (`ct_barrier_u64(diff >> 127)`) eliminates all conditional jumps (`0` jumps in `-O3` and `-O3 -march=native`) and collapses `dudect` to $\max|t| \le 1.33$.
3. **Zero-Dependency Wuille Half-Delta `SafeGCD-62-CT` ($\mathbb{F}_p$ & $\mathbb{F}_n$):** Achieves single-thread parity with `bitcoin-core/libsecp256k1 modinv64` (`3.853 µs` vs. `3.754 µs` $mod p$; `3.435 µs` vs. `3.751 µs` $mod n$) and **10.4× speedup over OpenSSL `BN_mod_inverse` CT** (`40.226 µs`), reaching **3.77M inv/s** on 8-core mobile ARM64.
4. **Formal Taint-Tracking Verification (`Valgrind / ctgrind`):** Passes with `exit = 0` (0 secret-dependent branches or memory addresses) under **both `g++ -O3` and `clang++ -O3`**, producing bit-exact outputs (`sink = e082012e12d94e66`).
5. **Honest Hybrid OS + MESI Seeder & NIST SP 800-90B Audit:** Quantifies raw MESI cache-coherence min-entropy using the official NIST `ea_non_iid` estimator over $10^6$ samples (`H_min = 0.037891 bits/sample` in a 2-vCPU VM vs. `30,091 / 32,768 = 91.8%` real cross-thread handoffs on 8-core bare-metal ARM64), establishing a defense-in-depth hybrid threat model (`/dev/urandom` + MESI + SP 800-90B RCT/APT + RFC 6979/BIP340-style hedged SHAKE-256 nonce derivation).

---

## Verified Benchmark & Audit Summary

### 1. Single-Thread Head-to-Head (Same x86-64 CPU, `GCC -O3 -march=native`, `N = 50,000`)

| Implementation | 1-Thread (inv/s) | Latency ($\mu$s/inv) | vs. `libsecp256k1` |
|---|---:|---:|---:|
| **Ours `SafeGCD-62-CT` ($mod p$)** | **259,555** | **3.853** | **97.4%** |
| `bitcoin-core/libsecp256k1 modinv64` ($mod p$) | 266,413 | 3.754 | 100.0% |
| `OpenSSL BN_mod_inverse CT` ($mod p$) | 24,860 | 40.226 | 9.3% (10.4× slower) |
| **Ours `SafeGCD-62-CT` ($mod n$)** | **291,114** | **3.435** | **109.2%** |
| `bitcoin-core/libsecp256k1 modinv64` ($mod n$) | 266,595 | 3.751 | 100.0% |

### 2. Dual-Architecture End-to-End Hedged Pipeline (`secp256k1_mesi_ecdsa_inv.cpp` v2.0)

| Audit / Metric | x86-64 (EPYC VM, 2T, GCC 12 `-O3`) | ARM64 (Cxxdroid, 8T, `19.200 MHz`) |
|---|---|---|
| NIST FIPS 202 SHAKE-256 KATs (0–137 B + 200 B) | 6/6 PASS | 6/6 PASS |
| SafeGCD-62 Half-Delta Convergence ($mod p$ & $mod n$) | `max = 9/10` ($\le 558$ divsteps) | `max = 9/10` ($\le 558$ divsteps) |
| MESI Cross-Thread Handoffs | 4 / 8,192 (VM) | **30,091 / 32,768 (91.8% physical)** |
| SP 800-90B RCT / APT ($W=512$) | `14` / `328` (PASS) | `25` / `322` (PASS) |
| End-to-End Hedged Verification `(k · k^-1) mod n == 1` | 20,000 / 20,000 (100%) | 20,000 / 20,000 (100%) |
| Full Pipeline 1-Thread Throughput | 426,835/s (`2.343 µs/op`) | **646,713/s (`1.546 µs/op`)** |
| Full Pipeline Multi-Thread Throughput | 848,333/s (2T) | **2,948,086/s (8T)** |
| `dudect` Fixed-vs-Rand / Null (`N=20k, b=4, 1k perms`) | `0.84` / `1.33` (PASS CT) | `0.84` / `2.20` (PASS CT) |
| Valgrind `ctgrind` (`g++ -O3` & `clang++ -O3`) | `exit=0` PASS (2/2) | — |

---

## Build & Run

```bash
# End-to-end MESI-Hybrid + SHAKE-256 + SafeGCD-62-CT pipeline
g++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread -o mesi_ecdsa secp256k1_mesi_ecdsa_inv.cpp
./mesi_ecdsa

# 6-kernel comparative suite (BinaryGCD-VT positive control vs. Fermat-CT vs. SafeGCD-62-CT)
g++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread -o modinv_suite secp256k1_modinv_ct_suite.cpp
./modinv_suite
```

To reproduce the `GCC` vs. `Clang` assembly audit, `Valgrind / ctgrind` formal taint-tracking test, `libsecp256k1` / `OpenSSL` 1-thread benchmark, and NIST SP 800-90B `ea_non_iid` assessment, run `Secp256k1_MESI_TCHES_Audit_Colab.ipynb` in Google Colab.

---

## Licensing & Reservation of Rights (No AI Training / EU TDM Opt-Out)

- **Software License:** All source code and scripts are governed strictly by the **PolyForm Noncommercial License 1.0.0** (see [`LICENSE.txt`](LICENSE.txt)). Commercial, corporate, financial, or revenue-generating use requires a written commercial license (`lctrnc1@gmail.com`).
- **Forensic Detection Protocol:** See [`DISCLAIMER_FORENSIC.txt`](DISCLAIMER_FORENSIC.txt).
- **EU Text & Data Mining (TDM) / AI Training Opt-Out:** Pursuant to **Article 4(3) of Directive (EU) 2019/790 (CDSM Directive)** and **Article 53(1)(c) of Regulation (EU) 2024/1689 (EU AI Act)**, the author expressly reserves all rights against commercial TDM and AI/ML model training. See [`NOTICE`](NOTICE), [`.well-known/tdmrep.json`](.well-known/tdmrep.json), and [`ai.txt`](ai.txt).


### NIST SP 800-90B Bare-Metal ARM64 Ablation (`K=1` vs `K=64` Batched MESI)

| Environment & Configuration (1,000,000 raw 8-bit samples) | Distinct Symbols | Peak Mode | MCV (8-bit) | Collision (1-bit) | $H_{\min}$ SP 800-90B (bits/byte) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2-vCPU Cloud VM x86-64 (`K=1`) | — | — | — | — | 0.0379 |
| Bare-Metal 8-Core ARM64 (`K=1`, naive single handoff) | 176 / 256 | 68.31% (`0x00`) | 0.547 | 0.058 | 0.0085 |
| **Bare-Metal 8-Core ARM64 (`K=64`, batched MESI, v2.1)** | **256 / 256** | **1.00% (`141`)** | **6.608** | **1.000** | **0.3002** |

At `0.3002` conservative bits/sample, `4,096` batched MESI samples in v2.1 deliver **~1,229.6 bits** of NIST SP 800-90B min-entropy (`> 2.4x` the 512-bit 2x full-entropy threshold for 256-bit SHAKE-256 conditioning) on bare-metal multi-core hardware, while OS CSPRNG + `sk || msg_hash` hedging guarantees fail-closed security on virtualized 1–2 vCPU cloud nodes.
