# Lab quickstart: one 8-GPU server, start to report

For a lab that tests used NVIDIA GPU servers before they ship. It takes one server with NVLink (an HGX or DGX board with SXM cards) through two runs and ends with one report file to hand to the buyer. Everything here runs offline: nothing is uploaded and no account is needed.

gpucheck is an open-source project. It sits on top of your own testing and does not replace it. Read [What this does not cover](#what-this-does-not-cover) before relying on a result.

## What you need

- Linux with the NVIDIA driver installed (`nvidia-smi` lists every GPU).
- Python 3.10 or newer and PyTorch with CUDA. gpucheck uses PyTorch to generate the load and to copy data between cards.
- No other job on the GPUs. gpucheck refuses a card that is busy and records it as not tested.
- `CUDA_VISIBLE_DEVICES` not set (`unset CUDA_VISIBLE_DEVICES`). gpucheck refuses to run on a multi-GPU machine while it is set, because PyTorch and the driver would then number the cards differently.
- A shell that survives a dropped connection: `tmux`, `screen` or `nohup`. The first run takes about two hours.
- Root is not needed. It works in a container that has the GPUs passed through.

## Install

```
pip install "gpucheck-cli[load]"
```

`[load]` installs PyTorch. If the machine already has a CUDA build of PyTorch, `pip install gpucheck-cli` is enough. Check before the first run:

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"   # True 8
nvidia-smi nvlink -s | grep -c GB/s                                                      # links that are up
```

## The two runs

Run both. They answer different questions, and the report puts them side by side for each card.

**1. Each GPU on its own**, one after another:

```
gpucheck --gpus all --thorough --offline --lot-dir ./server-each --label "SN12345 each"
```

Each card gets a 60 s idle baseline and a 10 minute load while the other seven sit idle, then a check of computed results (about 1 minute), a memory pattern test (seconds) and a reading of its NVLink links and their error counters. Before each card after the first, gpucheck waits for that card's idle temperature to stop falling (30 s to 5 minutes).

**2. All GPUs at the same time**, with the NVLink copies:

```
gpucheck --gpus all --together --links --offline --lot-dir ./server-all --label "SN12345 all"
```

Every card idles for 60 s, then all eight are loaded together for 10 minutes, so the power supplies and cooling carry the whole server. After the load gpucheck:

- copies 256 MiB of test data between every pair of cards that the driver reports as NVLink peers (28 pairs on 8 cards), there and back, and checks it came back unchanged;
- times larger copies each way for every pair and reports GiB/s per pair and direction, with the lowest, median and highest for the server;
- starts the load on every card again and times the same copies a second time, so there is one figure with the cards hot and idle and one with all of them computing;
- reads each card's NVLink data counters around the copies. Only when a card's counter rose by the amount it sent does the result call the figure NVLink speed.

Add `--include-serial` to either command to record each card's serial number. Without it no serial number is read, and the cards are identified by a salted hash of their UUID.

`--label` is free text (up to 80 characters) that appears in the report; use it for your own server or order number.

## How long it takes

Measured on rented 8-GPU A100 SXM4 servers on 17 December 2026 (details in [smoke-rented-gpu.md](smoke-rented-gpu.md)); an 8-GPU H200 server took 32 and 4 minutes for the two `--quick` runs:

| Run | Time for 8 GPUs |
| --- | --- |
| Each GPU on its own, `--thorough` | 1 hour 42 minutes |
| All together, `--links` | 12 minutes |
| The same two with `--quick` (30 s idle, 150 s load): a first pass, not for a report | 31 minutes and 4.5 minutes |
| The NVLink copies and both speed measurements, inside the second run | about 75 seconds |

Other card models will differ a little: the waits between cards depend on how fast a card cools.

## What gpucheck does to the machine

- It reads from the GPUs through the driver's monitoring library (NVML): temperature, power, clocks, throttle reasons, memory-error counters, firmware version, PCIe link, NVLink state and counters. With `--thorough` it also registers with the driver to be told about error events (Xid) during the run.
- It loads the GPUs: matrix multiplications in PyTorch at full power, then (with the flags above) known-answer products, a memory pattern test over about 90% of each card's free memory, and copies between cards.
- It changes no setting: no power limit, no clock, no fan, no ECC or persistence mode, no firmware. It does not reset counters.
- It writes only into the lot directory you name.
- It stops a card's load by itself if the card reaches its temperature limit and records that run as stopped early.

Expect each loaded card at its power limit (400 W for an A100 SXM4, 700 W for an H200) for the length of the load, and all of them at once in the second run.

## Stopping it

- **Ctrl-C** (or `kill -INT <pid>`). In the first run the cards already finished are kept and the rest are recorded as interrupted. In the second run every card stops at its next sample and what was measured is kept as a run that was stopped early. Exit code 130. A second Ctrl-C quits at once.
- If the session drops or the process is killed, the first run keeps every card that had finished: results are written card by card. The second run writes its card files when all cards have finished their loads, before the copies between cards begin: killed during the load it leaves no results, killed during the copies it keeps every card's measurements without the copy results. Either way, start it again in a new directory.
- GPU memory is released when the process ends. `nvidia-smi` should show no gpucheck process afterwards.

A lot directory is used once. To repeat a run, give a new `--lot-dir`.

## Where the files are

```
server-each/
  lot.json      one line per position: tested, not tested (and why), findings
  gpu0.json ... gpu7.json   one result per card that was tested
server-all/
  lot.json
  gpu0.json ... gpu7.json
```

`lot.json` is readable only by the user who ran the test. The files stay on the machine. Nothing is sent anywhere with `--offline`.

## Make the report

```
gpucheck --export ./server-each ./server-all --out report.html
```

This reads the two directories and writes one HTML file. It needs no GPU, so it can also be done on another machine after copying the directories there (`pip install gpucheck-cli` is enough). Open `report.html` in a browser; print it from there to get a PDF.

The report has a summary of every position, then one section per card with both runs side by side (alone, and loaded together with the other seven), the difference between them in throughput and temperature, the findings, what each extra check counted, the NVLink speeds per pair, and the SHA-256 of every result file. It shows no grade and no pass or fail of its own.

If the buyer runs gpucheck on a card after it arrives, either side can put that result next to yours:

```
gpucheck --export ./server-each ./server-all ./buyer-result.json --out comparison.html
```

Cards are matched by their identifier, so the buyer's run appears as a third run of that card.

## Reading the result

- **Findings** are listed per card in plain words, each with a severity. `MEMORY_ERRORS`, for example, is reported when a card has remapped memory rows or has logged uncorrected memory errors: check it against `nvidia-smi -q -d ECC,ROW_REMAPPER`. Rows remapped after correctable errors only are a warning (the card repaired itself with spare rows); anything else is reported as bad.
- **"Not tested"** with a reason (busy, could not be read, interrupted) is not a result for that card.
- **The speeds are measurements.** gpucheck applies no threshold to them and reports no finding for a slow link. On 17 December 2026 every pair of two A100 SXM4 servers measured between 249 and 260 GiB/s, and every pair of an H200 server between 366 and 369 GiB/s, idle and under load alike. Those are three healthy servers, so they say nothing yet about what a faulty link looks like. Compare the pairs of one server with each other: one pair or one card well below the rest is worth a look with your own tools.
- A copy that comes back changed is a finding (`LINK_TRANSFER_MISMATCH`) on both cards of the pair.

## What this does not cover

A run is a check, not proof of health. Every result carries its own "Not covered" note; these are the main limits:

- It does not measure collective communication (NCCL), NVSwitch health on its own, InfiniBand or Ethernet cards, storage, CPUs or system memory. NVIDIA's `nvbandwidth` and `nccl-tests` and your own burn-in cover what it does not.
- The NVLink copies are short. They show that every pair moved data unchanged at the measured speed for about a second; they do not show how a link behaves over hours of traffic. The error counters are read before and after the run.
- The memory test reaches about 90% of each card's free memory with six patterns. The known-answer check can catch some silent data corruption and cannot rule it out.
- Ten minutes of load does not find faults that need hours. `--burn-in HOURS` runs a longer load.
- It has been run on real hardware on the machines listed in the README under "Full servers (HGX) and NVLink". Models that are not listed there have not been run.
- It cannot see physical damage.

## If something goes wrong

- `CUDA_VISIBLE_DEVICES is set`: unset it and choose cards with `--gpus`.
- `a multi-GPU run needs the load generator`: PyTorch with CUDA is missing; install `gpucheck-cli[load]`.
- A card recorded as "GPU busy": something else holds it. Stop that job and run that card again with `--gpus N --lot-dir ./server-gpuN`.
- A finding on a card you believe is good: keep the result file and compare with `nvidia-smi -q`. If gpucheck is wrong, open an issue at github.com/narek-keshishyan/gpucheck with the file.
