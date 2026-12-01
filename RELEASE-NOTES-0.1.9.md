# spark-attic 0.1.9

> Licence: `MIT OR Apache-2.0`.

A documentation release: KindlingAI's tessera engine now borrows from atticd natively. The daemon, installer, client
and plugins are the same code as in 0.1.8; only the version stamp changes.

## In this round

- **tessera borrows from atticd.** tessera has its own atticd client since kindlingai/tessera #714 (merged
  2026-11-26 Pacific time, commit `4bb35109`; first release v0.4.5). One setting turns it on: `--attic` on
  `tesserax serve`, `tessera-serve` or `tesserax size`, or `TESSERA_ATTIC=1`. It reads atticd's default socket and
  key file, borrows the free carveout into the KV cache arena, and fails open with one log line. README has a new
  "tessera" section with the settings and the GB10 measurements; INSTALL.md section 6 and AGENTS.md name the
  settings too.
- **Credits.** tessera is the KindlingAI team's engine: Matt Mastracci (@mmastrac), Chuck (@ck2084) and Steve
  (@coffeedev).

## Tested

- Docs and the version stamp only. The host suite (`make check`) passes on the build host.
- tessera v0.4.17 (the newest release on 2026-11-30) against this release's atticd, with the no-GPU fake RM shim and
  fake `libcuda`: 62 MiB lent into an 80 MiB arena and back (`lent_mib` 0 -> 62 -> 0, `clients` 0 -> 1 -> 0), reads
  and writes matched at both edges of the carveout and the device tail, and a wrong key failed open with one log line.
- tessera #714 on one DGX Spark (GB10, stock DGX OS, driver 580.178.04, atticd 0.1.7 in heap mode), 2026-11-26:
  Qwen3-0.6B, four boots off / attic / attic / off. atticd lent 2,044 MiB while tessera served and had all of it back
  after stop; MemAvailable at ready rose by 2,085 MiB; `tesserax size --boot` fit 56 % more KV tokens below the
  off run's peak host use; greedy replies byte-identical 8/8 on every boot; decode within 0.5 % (167.81 -> 168.61
  tok/s at 1 stream, 553.36 -> 555.94 at 4). A missing socket and a wrong key each failed open on the same Spark.

## Known limits

- The GB10 measurement ran on the #714 branch before it merged, not on a tessera release; a node run on a tessera
  release has yet to be done.
- NVIDIA's October 2026 DGX Spark firmware adds a UEFI option that shrinks the display carveout to 512 MB on a box
  with no display, and the July 2026 firmware lets the carveout be set to 4 GB. atticd reads the carveout's size from
  the driver rather than assuming 2 GiB (the host tests use a 64 MiB one), but neither size has been tested on a node
  yet.
- Otherwise unchanged from 0.1.8.
