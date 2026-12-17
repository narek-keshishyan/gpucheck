# Smoke test on a rented GPU

Manual gate before any launch. Unit tests use a fake adapter; this checks the real `NvmlAdapter` and `TorchGemmLoad` on real hardware. Budget about one hour and a few dollars.

Re-run the single-card sections (1-6) with every new version, not only the multi-GPU section: the manifest queries (VBIOS, PCIe link, lifetime memory-error counts) now run on every plain run, so a plain `gpucheck` on one card exercises new NVML calls too.

## 1. Rent a GPU

1. Pick a cheap marketplace GPU on Vast.ai or RunPod (roughly $0.30-2/hr). An RTX 3090/4090 or A-series card is fine; prefer a model listed in `specs.py`.
2. Choose a PyTorch template (CUDA-enabled image) with SSH access.
3. SSH in and confirm the GPU is idle: `nvidia-smi` should show no other processes.

## 2. Install

```
git clone https://github.com/narek-keshishyan/gpucheck.git gpucheck
cd gpucheck
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"   # must print True
pip install torch                                            # only if the line above fails
```

Alternative without a clone: `pip install git+https://github.com/narek-keshishyan/gpucheck.git`, or `pip install "gpucheck-cli[load]"` once the PyPI release is out.

## 3. Quick offline run

```
gpucheck --quick --offline
echo $?
```

Expect exit code 0, a printed report, and `./gpucheck-result.json`.

## 4. Full run with a local server

On your own machine, start the server:

```
cd gpucheck-server
DATABASE_URL=sqlite:///./smoke.db uv run uvicorn gpucheck_server.app:app --port 8000
```

That is enough for the single-card run in this section. A server refuses a lot upload that carries no account key (401), so for the lot uploads under "Multi-GPU machine" (steps 13 and 15) start this local test server with `ALLOW_ANONYMOUS_LOTS=1` in front of the command instead. Never set that on the production server.

Expose it to the rented box with a reverse SSH tunnel (or use ngrok and pass its https URL instead):

```
ssh -R 8000:localhost:8000 <user>@<rented-host> -p <port>
```

On the rented box:

```
gpucheck --server http://localhost:8000
```

Answer `y` to the upload prompt. Note the page URL and the delete token.

## 5. Verify

- Sample counts are about 60 baseline and 600 load (check `samples` in `gpucheck-result.json`).
- Throttle flags look plausible: none on a cool, well-fed card; thermal or power flags only if `nvidia-smi -q -d PERFORMANCE` agrees.
- Sustained TFLOPs is within 2x of the datasheet figure for that model.
- Open `<server>/r/<run_id>` on a phone (via the tunnel or ngrok URL): layout fits the screen, charts render, text is readable.
- The page says "insufficient reference (n=0)" (fresh DB) or a grade, and shows "graded against n=..." when graded.
- Load-phase telemetry matches an independent reading. During the load phase run `nvidia-smi --query-gpu=power.draw,temperature.gpu --format=csv -l 1` in a second terminal: the `power_w` and `temp_c` of the load samples in `gpucheck-result.json` should agree with it (on an A100, near the power limit). Samples that read idle power under load mean the telemetry is being taken in the pause between load bursts.
- Delete works:
  `curl -i -X DELETE -H "X-Delete-Token: <token>" http://localhost:8000/v1/runs/<run_id>` returns 204, and the page then returns 404.

## 6. Record for reference seeding

Keep for each GPU tested: the exact model name as reported, driver version, power limit, and the `gpucheck-result.json` file (and a screenshot of the page). Save results under a dated folder so they can be used to seed the reference set.

## Safety notes

- gpucheck only reads from the GPU and runs a compute load; it changes no settings.
- It refuses to run if the GPU is already in use.
- Ctrl-C stops a single-card run (load is cleaned up); no result.json is written for an interrupted single-card run. A multi-GPU run keeps the cards that finished (see below).
- Destroy the rented instance when finished so it stops billing.

## Multi-GPU machine

This section was first run on real hardware on 2026-11-12 (four RTX 3090s). Run it again on real hardware before relying on `--gpus all` after a change to the run loop, the load or the lot code. Budget up to two hours for an 8-GPU machine at the standard length; use `--quick` for a first pass.

1. Rent a machine with at least two GPUs (four or more for step 6), ideally A100 or H100, and install gpucheck as in section 2. Record the PyTorch and CUDA versions:

   ```
   python -c "import torch; print(torch.__version__, torch.version.cuda)"
   ```

2. Check the GPU numbering environment. `echo $CUDA_VISIBLE_DEVICES` must print nothing; if it prints a value, `unset CUDA_VISIBLE_DEVICES`. Confirm the tool refuses while it is set: `CUDA_VISIBLE_DEVICES=1 gpucheck --gpus all --offline` must exit 1 with "CUDA_VISIBLE_DEVICES is set, so PyTorch and NVML would number the GPUs differently". Also run `CUDA_DEVICE_ORDER=FASTEST_FIRST gpucheck --quick --offline --gpus 1` and confirm the "overriding CUDA_DEVICE_ORDER=FASTEST_FIRST with PCI_BUS_ID" line is printed.
3. Run the lot inside `tmux` (or `screen`) so a dropped SSH session does not stop it: `gpucheck --gpus all --include-serial --offline --lot-dir ./smoke-lot`. In a second terminal run `watch -n 1 nvidia-smi` and confirm:
   - exactly one card is loaded at a time, and it is the card gpucheck says it is testing;
   - no other card shows a gpucheck (python) process before its own turn; the tool must not appear on a card before that card's busy check;
   - after each card finishes, its memory use falls to a few hundred MB, not to zero, and the gpucheck process stays listed on that card for the rest of the lot. That is the CUDA context of the still-running process, not a leak.
4. Confirm the right card was loaded from the files, since watching `nvidia-smi` for two hours is not reliable. In each `gpu<N>.json`, the load-phase samples' `power_w` should sit near the card's power limit, and `metrics.steady_temp_c` should be clearly above `metrics.idle_temp_c`. A card whose load-phase power stays near idle was not the one loaded.
5. Confirm no card is refused as busy (check the lot summary table and `outcome` in `lot.json`), and that `lot.json` has `"finished": true`.
6. Subset runs. Run `gpucheck --quick --offline --gpus 1` and, on four or more cards, `gpucheck --quick --offline --gpus 1,3 --lot-dir ./smoke-subset`. With `watch -n 1 nvidia-smi` open, confirm GPU 0 shows no gpucheck process at any point, and that only the selected cards are loaded (check `power_w` in their files as in step 4).
7. Busy card. Hold a small CUDA process on one card, for example `python -c "import torch, time; x = torch.ones(1, device='cuda:1'); time.sleep(3600)"`, then run `gpucheck --quick --offline --gpus all --lot-dir ./smoke-busy`. Confirm that card is recorded as not tested with a "GPU busy" reason while the others run. Inside a container the process list can be hidden from NVML; note what the tool says for the busy card there (it may not see the other process at all).
8. Ctrl-C mid-lot. Start `gpucheck --quick --offline --gpus all --lot-dir ./smoke-ctrlc` and press Ctrl-C during the second card. Confirm exit code 130 (`echo $?`), `gpu0.json` and `lot.json` present, `"finished": true`, and the remaining cards recorded as interrupted.
9. Killed run. Start `gpucheck --quick --offline --gpus all --lot-dir ./smoke-killed`, and during the second card run `kill -9 <pid>` from another terminal. Confirm the finished cards' `gpu<N>.json` files are present, `lot.json` has `"finished": false` with the rest "not reached", and no temporary files are left. Then `gpucheck --upload-saved ./smoke-killed --server http://localhost:8000` (server and tunnel from section 4) must upload, printing "note: this lot did not finish".
10. Compare each `gpu<N>.json` manifest against `nvidia-smi -q` for serial, VBIOS version and PCIe link, and against `nvidia-smi -q -d ECC,ROW_REMAPPER` for the memory counters. The current PCIe link in the file is read under load (`pcie_link_under_load` is true), so compare it with `nvidia-smi` while a run is loading the card, not at idle, where the link drops to a lower speed.
11. Record `timing.settle_s` for every card and each card's `metrics.idle_temp_c`; note whether cards 2..N read hotter at idle than card 1. These numbers decide the settle defaults.
12. Repeat steps 3 and 5 on a consumer card (or run `--gpus 0` on one) and confirm the manifest fields that card does not support are simply absent and the run completes.
13. Upload the lot to a local server, using the tunnel from section 4 and the server started with `ALLOW_ANONYMOUS_LOTS=1` as described there:

   ```
   gpucheck --upload-saved ./smoke-lot --server http://localhost:8000
   ```

   Without that setting the upload is refused: gpucheck exits 1, leaves `smoke-lot` unchanged, and prints that the server takes a lot only with an account key, with the command to run once `GPUCHECK_API_KEY` is set. Seeing that message once is a useful check in itself. The alternative to the setting is a key (`python -m gpucheck_server.admin create NAME` on the local server, then `GPUCHECK_API_KEY` on the rented box), but an account upload returns no delete tokens, so the token check in step 15 would not apply.

   Open the lot page and each card page, and the card history page printed for each card. Confirm the lot page lists every position, including any card that was not tested, and that the serials recorded in `smoke-lot/lot.json` appear on the card pages (that run used `--include-serial`).
14. Run a short lot without the flag, `gpucheck --quick --offline --gpus 0,1 --lot-dir ./smoke-noserial`, and confirm no serial is in its files: no `gpu<N>.json` contains a `serial` key (`grep -l serial smoke-noserial/gpu*.json` prints nothing), and every card's `serial` in `smoke-noserial/lot.json` is `null`.
15. Run the same `gpucheck --upload-saved ./smoke-lot --server http://localhost:8000` again and confirm nothing is duplicated (the same pages, no new runs) and the delete tokens in `smoke-lot/lot.json` are still there.
16. Save the lot directories under a dated folder for reference seeding.
17. One card as a lot. On any machine run `gpucheck --quick --offline --gpus 0 --label one-card --lot-dir ./smoke-one` and confirm a lot directory with `gpu0.json` and a `lot.json` of size 1 is written, not a plain `gpucheck-result.json`.
18. Progress in a log. Run a lot with its output redirected (`... > lot.log 2>&1 &`) and confirm `lot.log` gains a `Testing GPU N (card i of n)...` line as each card starts and a `GPU N: tested` line as it ends, not only at the end of the lot.

## Extra checks

First run on real hardware on 2026-11-14: two A100 SXM4 80GB cards with NVLink in a Vast.ai container (driver 595.91.07, CUDA 13.2, PyTorch 2.14.1, Python 3.12). Steps 1 to 9 below were run, except the second half of step 9; the results are under "Results of the first run" at the end of this section. Run the section again after a change to the checks, the run loop or the lot code, and before describing any of the following as working, because they have still never run on real hardware: a card that actually fails a check, a card without ECC, a card without NVLink (step 10), more than two cards at once, a burn-in longer than one hour, and a driver that refuses the event log.

The checks were developed on a machine with no NVIDIA GPU, against simulated cards and a small stand-in for PyTorch. Earlier real runs had found bugs that tests with fakes missed, and this one did too (three, listed in the results).

Nobody rents a machine without the owner's go-ahead. What each check needs, what a run costs and what each step is for:

### What needs which hardware

| Check | Hardware it needs | What only real hardware can show |
| --- | --- | --- |
| `--driver-errors` | Any NVIDIA card. Run it once inside a rented container (Vast.ai instances are containers) and, if possible, once on a bare-metal or VM host. | Whether the driver lets an unprivileged process in a container register for error events at all. If it refuses, the result must say "could not be started on this system" and the run must be otherwise unchanged. |
| `--answer-check` | Any card. One consumer card (RTX 3090 or 4090) and one datacenter card (A100 or H100). | That real PyTorch accepts every call, that all four number formats multiply, and above all that a working card gets zero wrong products. A single wrong product on a card that passes everything else means the check is wrong, not the card, until shown otherwise. |
| `--memtest` | Any card. One with ECC (A100, H100) and one without (RTX 3090 or 4090). | How long it takes, how much memory it really reaches, that the memory is released afterwards, and that a working card gets zero mismatches. |
| `--burn-in` | Any card. One hour is enough for everything except the 24-hour figure itself. | Memory use of the process over time, the progress lines, Ctrl-C, and the size of the result file. |
| `--together` | Two or more cards in one machine; four or more is better. | That the cards really are loaded at the same moment, and what loading them from one process costs each card in throughput compared with the same card tested alone. |
| `--links` | Cards with NVLink between them: SXM cards (A100 SXM4, H100 SXM5) in an HGX or DGX chassis. PCIe cards in an ordinary server have no NVLink, and consumer cards have at most an unused bridge connector. | Whether the link queries work in a container, whether the per-link error counters or only the card-wide totals answer, and whether the NVLink data counters rise when PyTorch copies between cards. |

### What to rent, and what it costs

One machine covers all six: **two A100 SXM4 80GB cards in one chassis**. On Vast.ai that was $2.1 per hour on 13 November 2026. Filter for "A100 SXM4", 2 GPUs, a PyTorch image, and check before renting that `nvidia-smi nvlink -s` is going to mean something: the listing should be an HGX or DGX host, not two PCIe A100s.

- Steps 1 to 9 below take about two hours including set-up when they are scripted: the first run took 1 hour 49 minutes and cost **$4.59** at $2.489 per hour, bandwidth included. Allow 2.5 to 3 hours, about $6 to $7, when doing them by hand.
- Optional second machine, for a card without ECC or NVLink and for four cards at once: four RTX 3090s, as rented on 12 November 2026, for about an hour. Use that day's price from the Vast.ai billing page; at the "$0.30 to $2 per hour" range in section 1 it is **$2 or less**.
- Optional, later: a full 24-hour burn-in on one cheap card. At $0.20 to $0.40 per hour for an RTX 3090 that is **$5 to $10**; it only adds the 24-hour memory and file-size figures, so it can wait until someone asks for burn-in.

So a full run is **about $5 to $7, or up to $9 with the second machine; allow $10**. Prices move; read the hourly price on the listing before renting and destroy the instance as soon as the steps are done.

Install as in section 2, from the `deeper-tests` branch. Some images have no `python` on the path outside a login shell: on Vast.ai's PyTorch image run `source /venv/main/bin/activate` first. In a container the kernel log cannot be read (`dmesg: Operation not permitted`), so step 5 can only compare against what the fault itself prints. Start the local server from the server's `deeper-tests` branch and open the tunnel as in section 4. A lot upload now needs an account key, so for the lot uploads in the steps below either start that local test server with `ALLOW_ANONYMOUS_LOTS=1` in front of the command (never on the production server), or create a key on it with the server's admin tool and set `GPUCHECK_API_KEY` on the rented machine. The first run, on 14 November 2026, used a server from before that requirement.

### Steps

1. **Check the PyTorch calls first** (two minutes, before any real run):

   ```
   python -m gpucheck.deepchecks --device cpu
   python -m gpucheck.deepchecks --device cuda:0 --seconds 20
   ```

   The `cuda:0` run must end with "self-test: every call was accepted and nothing differed" and exit 0. In its output check: `"skipped": []` (every number format multiplied), `"wrong_products": 0`, `"mismatched_words": 0`, that `bytes_tested` is close to 90% of the card's free memory, and that `seconds` for the memory test is recorded. The `cpu` run uses small sizes and is only a first look: if it lists `float16` or `bfloat16` under `skipped`, that PyTorch build cannot multiply half-precision matrices on a CPU, which says nothing about the GPU; any other failure there is a bug in the check. If a call is rejected or a format is skipped, stop and fix that before spending more time. While the memory test runs, `nvidia-smi` in a second terminal should show the card's memory nearly full; afterwards it should fall back to a few hundred MB.

2. **A plain run is unchanged.** `gpucheck --quick --offline --json plain.json`. The result must have no `checks` key and no `load_bucket_s`, and sustained throughput should match earlier runs of this model.

3. **Thorough run, one card.** `gpucheck --quick --offline --thorough --json thorough.json`, then the same without `--quick` and uploaded to the local server. Check:
   - the report has an "Extra checks" section with a line for the driver error log, the memory test, the answer check and NVLink, and no finding on a card that passes a plain run;
   - `metrics` in `thorough.json` are within noise of `plain.json` (the checks run after the load);
   - `checks.driver_errors.status` is `ran`. If it is `unavailable`, record the `reason` text exactly: it decides whether the event log works in containers at all;
   - `checks.answer`: `products` in the hundreds or thousands, `wrong_products` 0, `skipped` empty, `seconds` about 20 (60 without `--quick`). Record `products`;
   - `checks.memtest`: `bytes_tested` / `bytes_total`, `seconds`, `mismatched_words` 0, `max_temp_c`. Record them (an A100 80GB: 76 GB of 85 GB in 2.4 s);
   - `checks.nvlink.status` is `ran` with the link count `nvidia-smi nvlink -s -i 0` shows, and `errors` holds counters (if it is empty, the driver answered neither the per-link nor the card-wide query: record that);
   - the "Not covered" note no longer lists memory cells or silent data corruption and says "data transfer over links between GPUs";
   - on the result page: the "Extra checks in this run" block, the same note, a grade unchanged from a plain run, and the phone layout as in section 5.

4. **Compare the link readings with `nvidia-smi`.** `nvidia-smi nvlink -s` (state per link), `nvidia-smi nvlink -e` (error counters), `nvidia-smi topo -p2p n` (which pairs are NVLink peers). `checks.nvlink.links` and `active` must agree with the first; a counter that is non-zero in the second and does not move during a run must show as a rise of 0, not as its absolute value.

5. **Driver errors are actually delivered** (optional, and only an attempt). There is no safe way to make a sound card fault. During a run with `--driver-errors`, in a second terminal, a deliberate out-of-range index on the same card makes the driver log an application error, which on some drivers is an Xid:

   ```
   python -c "import torch; torch.zeros(4, device='cuda:0')[torch.tensor([10**6], device='cuda:0')].sum().item()"
   ```

   Then compare `sudo dmesg | grep -i xid` (if root is available) with `checks.driver_errors.events`. If `dmesg` shows an Xid and the result does not, record the Xid number: NVML only delivers the ones it classes as critical, and the README must then say which kinds it sees. If neither shows anything, this step proved nothing either way; say so.

6. **One after another, with checks.** `gpucheck --quick --offline --thorough --gpus all --lot-dir ./x-seq`. Each `gpu<N>.json` has its own `checks`; no `transfer` in `checks.nvlink` (copies run only with `--together`); `lot.json` has no `together` key. Keep each card's `metrics.sustained_tflops` for step 7.

7. **All cards at once.** `gpucheck --quick --offline --together --thorough --gpus all --lot-dir ./x-tog`, with `watch -n 1 nvidia-smi` in a second terminal. Check:
   - during the first 30 seconds no card shows a gpucheck process (every card idles through its baseline); then all cards go to full power within a second or two of each other, and stay there together;
   - no card is refused as busy;
   - each result has `checks.together.cards` equal to the number of cards, `preflight.mode` `measurements_only`, and load-phase `power_w` near the power limit on every card (step 4 of the multi-GPU section);
   - **throughput against step 6**: each card's `sustained_tflops` here against the same card tested alone. A few percent lower is the price of sharing power and cooling, or of driving all loads from one process; record the figures per card. If the cards are far lower, or uneven, the one-process design is costing throughput and needs changing before this mode is offered;
   - "Copying test data between N linked cards" is printed; each `checks.nvlink.transfer` has `mismatched_words` 0, and `nvlink_kib` greater than 0. **If `nvlink_kib` is 0 or missing**, PyTorch's copy did not show on the NVLink data counters: compare `nvidia-smi nvlink -gt d` before and after by hand and record what moved. The report must then say the counters did not show the copies, and the note must still list data transfer over links;
   - upload the lot to the local server: the lot page says the cards were loaded at the same time, every position shows "No grade: loaded together with other cards", and none of these runs is counted as a reference (upload a plain run of the same model afterwards and check the `n` it is graded against has not grown).

8. **Ctrl-C.** Start the step 7 command again and press Ctrl-C about a minute in. Expect "Interrupted: stopping every card at its next sample", exit code 130, a `gpu<N>.json` per card with `"aborted": "interrupted"`, `lot.json` with `"finished": true`, and every card's memory released in `nvidia-smi`.

9. **Burn-in, one hour, both cards at once.** In `tmux`: `gpucheck --burn-in 1 --together --thorough --gpus all --offline --lot-dir ./x-burn 2>&1 | tee burn.log`. Check:
   - a `GPU N burn-in: 0 h 10 min of 1 h 0 min of load done, ...` line every ten minutes for each card;
   - the process's memory stays modest (`ps -o rss= -p <pid>` at the start and near the end; expect growth of a few MB per card);
   - each result has `checks.burn_in.completed_s` 3600, `early_tflops` and `late_tflops` within a percent or two of each other (record them: they are the first real data for the 5% `THROUGHPUT_FELL` threshold), 3600 load samples and no `load_bucket_s` (one hour is still stored sample for sample);
   - the "Not covered" note says "faults that appear only after more than 1 hour of use".

   Then, on one card, `gpucheck --burn-in 1.5 --offline --json burn.json` and press Ctrl-C once after about 70 minutes: expect exit code 130, `burn.json` written with `"aborted": "interrupted"`, `samples.load_bucket_s` 2.0, about 2100 load samples and `checks.burn_in.completed_s` near 4200. Upload it with `--upload-saved` and check the chart captions say "Each point covers 2 seconds". (Skip this second part if time is short: it costs another 75 minutes, about $2.60.)

10. **Second machine (optional): four RTX 3090s.** Repeat steps 1, 3 and 7 with `--thorough`. What to look for that the A100s cannot show: the memory test on a card without ECC (zero mismatches, time and coverage on 24 GB); `checks.nvlink.status` `no_links` on every card, no NVLink finding, no "Copying test data" line, and the "Not covered" note still listing links between GPUs; four cards at once against the same four one after another (the multi-GPU section's 12 November figures are the baseline).

11. **Record** for each machine: model, driver, PyTorch and CUDA versions, whether it was a container, and every figure the steps above say to record. Save the result files under a dated folder. Then update the README: replace "not yet run on real hardware" for each check with what was actually run, and fill in the memory test's time.

### If something fails

A finding on a card that passes a plain run is the likeliest failure, and until proven otherwise it is a fault in the check. Keep the result file, note the driver and PyTorch versions, and do not upload it to the public server.

### Results of the first run (2026-11-14, two A100 SXM4 80GB)

Machine: Vast.ai instance in a Docker container, 2 of the 8 cards of an NVLink chassis (board MZ52-G41-00), 400 W power limit, ECC on, 12 NVLink links per card. Result files and notes: `gpucheck-results/2026-11-14-a100-sxm4-vast/`.

| Step | What was seen |
| --- | --- |
| 1 | CPU and `cuda:0` self-tests passed. Answer check: all four number formats multiplied, none skipped, none wrong. Memory test: 76.07 GB of 85.09 GB (89.4%), six patterns, 2.4 s, no mismatch; `nvidia-smi` showed 73.5 GiB in use during it and nothing afterwards. |
| 2 | Plain `--quick`: 267.83 TFLOPS (0.858 of the datasheet), no `checks` key, no `load_bucket_s`. |
| 3 | `--quick --thorough`: 267.93 TFLOPS; standard `--thorough`: 267.61 TFLOPS. Every check `ran`, no finding. The event log opened in the container without root. A thorough run took 22 s longer than the plain quick run; for a standard run the checks add about 65 s (the answer check's 60 s plus the rest; no plain standard run was done on this machine to compare). The result page showed the checks block and the narrowed note. |
| 4 | 12 links, all active, on both cards, as `nvidia-smi nvlink -s` shows; all four per-link error counters were readable and zero, as in `nvidia-smi nvlink -e`; `nvidia-smi topo -p2p n` reports the two cards as NVLink peers. Counters that are non-zero and do not move were not seen, so that case is still untested. |
| 5 | The deliberate out-of-range index in a second process was delivered as one event, Xid 43, in phase `load`, and became a `DRIVER_ERRORS` finding. Xid 43 is a program fault, which is why the finding no longer says "hardware". |
| 6 | One after another: 267.76 and 269.20 TFLOPS, each card with its own checks, no `transfer`, no `together` key in `lot.json`. |
| 7 | All at once: both cards went above 300 W in the same second and no gpucheck process held memory on either card before it; 266.89 and 270.02 TFLOPS, within 0.3% of step 6; `checks.together.cards` 2 and `measurements_only` on both. The copy of 256 MiB came back unchanged and `nvlink_kib` was 262143 on each card (256 MiB less 1 KiB). The lot page said the cards were loaded at the same time, showed no grade, and neither run was stored as a reference. |
| 8 | **Bug found:** Ctrl-C kept GPU 1 and lost GPU 0 ("did not stop after the interrupt"). Before Python 3.13 an interrupt inside `Thread.join()` can mark a running thread as finished. Fixed by waiting on per-card events; the repeat kept both cards (46 load samples each), exit code 130, memory released. |
| 9 | One hour, both cards at once, thorough: progress lines every ten minutes for each card; first ten minutes against the final part 267.66 and 267.62 TFLOPS on GPU 0, 271.05 and 271.00 on GPU 1 (a fall of 0.02%); 3600 load samples stored, no `load_bucket_s`, 585 KB per file; no finding. The process held 0.59 GB while idle, 0.98 GB under load (flat for the hour) and 1.46 GB during the checks at the end. A single-card `--burn-in 1` stopped with Ctrl-C was written as `"aborted": "interrupted"` with exit code 130. The 1.5-hour run was not done, so no real result has been stored as summaries yet. |

Two more things the run changed:

- **The answer check left the card nearly idle** (68 W) and compared only about 7 products a second: its bookkeeping ran as small CPU tensor operations, which took 10 to 25 ms each because PyTorch started a thread for each of the host's 128 cores in a container given 32. With the bookkeeping in plain Python it compared about 160 products a second on the same card (140 to 185 W). It is still not a full load.
- **Figures for the thresholds:** a working A100 lost 0.02% of its throughput over an hour, against the 5% at which `THROUGHPUT_FELL` is reported. One hour on two cards is not a calibration.

## Full 8-GPU server: export and transfer speed

First run on real hardware on 2026-12-17, for the export (`--export`) and the NVLink transfer speed of 0.4.0. Three rented Vast.ai machines, each a container with all eight cards of one NVLink server. Run it again after a change to the lot code, the transfer step or the export, and before describing any of these as working, because they have still never run on real hardware: an 8-GPU server of H100 cards, a standard-length run on H200, a slow or faulty NVLink link, a card that fails the copy, and more than eight cards.

### Steps

Install the working tree as in section 2 (copy it over; `pip install -e .`) and use `--offline` throughout. Before anything else: `nvidia-smi` must list 8 idle cards, `nvidia-smi nvlink -s` must show the links up, and `nvidia-smi topo -p2p n` should show `OK` for every pair.

1. `python -m gpucheck.deepchecks --device cpu` and `--device cuda:0 --seconds 20`, as in "Extra checks" step 1.
2. `gpucheck --gpus all --quick --thorough --offline --lot-dir ./x-seq`. Every card tested, each with its own checks, no `transfer`. Record the time for the whole lot and each card's `timing.settle_s`.
3. Save `nvidia-smi nvlink -gt d` and `nvidia-smi nvlink -e`, run `gpucheck --gpus all --quick --together --links --offline --lot-dir ./x-tog`, and save both again. Check:
   - "Copying test data between 8 linked cards (28 pairs)" and then "Timing copies again while 8 cards run a load";
   - every `checks.nvlink.transfer` has `peers` 7 and `mismatched_words` 0, and a `speed` and a `speed_under_load` block with seven pairs each;
   - `transfer.nvlink_kib` times 1024 equals `speed.sent_bytes` to within a few KiB, and the same for `speed_under_load`. The sum of the two `nvlink_kib` values must equal the rise of that card's `Data Tx` over all its links in `nvidia-smi nvlink -gt d`;
   - `speed_under_load.load_tflops` is a little below the card's `sustained_tflops`: the load was running while the copies were timed;
   - the speeds of the two passes agree. **If the pass under load is several times slower, suspect the timing before the hardware** (see the first bug below);
   - `nvidia-smi` shows no memory in use on any card afterwards.
4. Interruptions, on all eight cards. Send the signal to the Python process with `kill -INT <pid>` (a background job started by a script ignores SIGINT unless the default handler is restored, so start gpucheck from an interactive shell or restore it):
   - Ctrl-C during the second card of a one-after-another lot: exit code 130, `gpu0.json` kept, the rest "interrupted", `"finished": true`;
   - `kill -9` at the same point: `gpu0.json` kept, the rest "not reached", `"finished": false`;
   - Ctrl-C under load in a `--together` run: all eight kept as stopped early, exit code 130;
   - Ctrl-C during the idle baseline of a `--together` run: all eight "not tested (interrupted)", no card file;
   - Ctrl-C after "Timing copies again": the line "Interrupted: the speed under load is not reported; everything measured before it is kept", every card tested with its copy and its `speed`, no `speed_under_load`, exit code 130;
   - `kill -9` after "Timing copies again": only `lot.json`, with `"finished": false` (an all-at-once lot writes its card files at the end);
   - a busy card (`python -c "import torch, time; x = torch.ones(1, device='cuda:3'); time.sleep(3600)"`): that card "GPU busy", the other seven run, 21 pairs are copied and timed.
   After each, `nvidia-smi` must show no gpucheck process and no memory in use.
5. `gpucheck --export ./x-seq ./x-tog --out report.html` on the server, and again on a machine without a GPU after copying the two directories there. Print the HTML to PDF (`chrome --headless=new --no-pdf-header-footer --print-to-pdf=report.pdf file:///.../report.html`) and read every page: each card has its two runs side by side, the speed tables are whole, and no path from the machine that made it appears anywhere (`grep -c "$HOME" report.html` prints 0). Run the export on every directory step 4 left behind as well.
6. `gpucheck --gpus 0,1 --quick --offline --include-serial --lot-dir ./x-serial`: the serials in `lot.json` match `nvidia-smi -q`, and the lots from steps 2 and 3 contain none.
7. For a report to show: the two commands from `docs/lab-quickstart.md` at the standard length, without `--include-serial`.

### Results of the first run (2026-12-17)

Machine 1: Vast.ai container with all 8 cards of an A100 SXM4 40GB server, 400 W power limit, ECC on, 12 NVLink links per card, driver 595.71.05, VBIOS 92.00.45.00.03, CUDA 13.2, PyTorch 2.14.1, Python 3.12.16, kernel 5.15. Steps 1 to 6. Machine 2: all 8 cards of an A100 SXM4 80GB server (Supermicro X12DGO-6), 400 W power limit, driver 620.70.06, VBIOS 92.00.9E.00.01, CUDA 13.2, PyTorch 2.14.1, kernel 6.8. Steps 1 and 7. Machine 3: all 8 cards of an H200 server (Dell 0HVHKX board), 700 W power limit, 18 NVLink links per card, driver 595.91.07, VBIOS 96.00.DA.00.11, CUDA 13.2, PyTorch 2.14.1, kernel 6.8. Steps 1, 2, 3 and 5 only. Result files and notes: `gpucheck-results/2026-12-17-a100-sxm4-8gpu-vast/`.

| Step | What was seen |
| --- | --- |
| 1 | Both self-tests passed on both machines. On a 40GB card the memory test reached 35.1 GiB of 39.5 GiB (88.8%) in 1.4 s. |
| 2 | Eight cards one after another, `--quick --thorough`: 30 min 34 s. 264.5 to 271.5 TFLOPS, every check `ran` on every card, 2818 to 2865 known-answer products each in 20 s with none wrong, `settle_s` 30 on every card after the first. One finding, and a true one: GPU 3 has one remapped memory row, reported as `MEMORY_ERRORS` and shown by `nvidia-smi -q -d ECC,ROW_REMAPPER`. The connection to the machine dropped for about two minutes during the lot (its public address changed); the lot, started with `nohup`, carried on. |
| 3 | All 28 pairs found, copied and unchanged. Each card's NVLink data counter rose by exactly the bytes it sent in each pass, and the sum equalled the `Data Tx` rise in `nvidia-smi nvlink -gt d` to the KiB on all eight cards (about 1.8 TiB per card). `nvidia-smi nvlink -e` was unchanged. Speed after the load: 249.4 to 260.3 GiB/s over the 56 directions, median 259.9. With all eight cards loaded: 259.5 to 260.3, median 260.1, while each card's load achieved 226 to 233 TFLOPS (264 to 273 alone). Loaded together, each card's throughput was within 0.9% of the same card alone. The whole run took 4 min 16 s, of which the copies and both speed passes were about 75 s. No memory in use afterwards. |
| 4 | Every case behaved as listed in step 4, after the second bug below was fixed. The busy card was seen inside the container. |
| 5 | The export ran on the server and on a Mac with no GPU, from the same files, and the PDF from headless Chrome was read page by page. Two faults found and fixed (the third and fourth below). It also ran on all eight directories from step 4. |
| 6 | Two cards with `--include-serial`: 13-character serials in `lot.json` and the results, matching `nvidia-smi -q`; none in the other lots. |
| 7 | On machine 2, at the standard length and without `--include-serial`. Each alone with `--thorough`: 1 h 42 min for eight cards, 263.7 to 270.2 TFLOPS (0.845 to 0.866 of the datasheet), no finding, 10177 to 10377 known-answer products each in 60 s with none wrong, memory test 70.9 GiB (89%) in 2.3 s, `settle_s` 30 for five cards and 89 to 93 for two. All together with `--links`: 12 min 17 s, each card within 1.2% of its throughput alone, 28 pairs unchanged, counters equal to `nvidia-smi nvlink -gt d` to the KiB, 255.8 to 260.4 GiB/s after the load (median 260.2) and 259.3 to 260.4 with all eight loaded (median 260.2). The report made from the two directories is the sample in the results folder. |
| H200 | On machine 3, steps 1, 2, 3 and 5 at the quick length. Self-tests passed; the memory test reached 125.2 GiB of 139.8 GiB in 2.0 s. Each alone, `--quick --thorough`: 32 min 22 s, 687.6 to 694.4 TFLOPS, no finding, about 5200 known-answer products each with none wrong, 18 links per card all active, counters zero. "Throughput vs. datasheet" is blank and the model is reported as it is, because the H200 is not in `specs.py`. All together with `--links`: 4 min 16 s, 28 pairs unchanged, counters equal to `nvidia-smi nvlink -gt d` to the KiB, 368.1 to 368.5 GiB/s after the load and 365.6 to 368.5 with all eight loaded (their loads at 562 to 571 TFLOPS meanwhile). The export ran on the server and on the Mac. No bug found on this machine. |

Bugs found, all fixed and each with a test that fails without the fix:

1. **The speed under load was wrong by a factor of ten.** The first version waited for the whole card (`torch.cuda.synchronize(device)`) before starting and stopping the clock. With a load running on the card, that also waits for the load's kernels, and the copies queue behind them on the same stream: 19 to 45 GiB/s was reported where the copies really ran at 260. The copies now run on a CUDA stream of their own on each card, and only those streams are waited for. Simulated cards could not have shown this.
2. **4 GiB was too short a measurement**: 16 ms at 260 GiB/s. A second batch is now sized from the first to last about half a second (about 130 GiB each way on these cards); values then agreed to within 0.3% between passes, apart from a group of directions at 249 to 253 GiB/s after the load that read 260 under load.
3. **Ctrl-C during the second speed pass discarded the compared copies and the first speed pass**, which had both finished. They are now kept.
4. **The exported report printed the full path of each input**, with the user name of whoever made it. It now shows only the last part of each path.
5. The report said a card's identifier "could not be read" for cards an interrupted run never reached; it now says "not recorded".

What was not done: an 8-GPU server of H100 cards; a standard-length run or the interruption cases on H200; a link that is slow or faulty (the speed figures here are all from healthy links, so nothing is known about what a bad one looks like in them); a card that fails the copy; a burn-in on eight cards; an upload of any of these results (everything ran with `--offline`); printing the report from a browser other than Chrome. The standard run's wait between cards and the memory test's time on an 80GB card are in the table; the 40GB figures are the first for that card.

### Changed after this run (0.4.2, 17 December 2026)

Four changes were made after the machines were returned. They are covered by tests with simulated cards and have **not** been run on real hardware; check them on the next rented machine:

- An all-at-once lot with `--links` now writes its card files before the copies begin, so the `kill -9` case in step 4 should leave eight card files without copy results and `"finished": false`, not only `lot.json`.
- `MEMORY_ERRORS` is a warning, not bad, when the only evidence is rows remapped after correctable errors (the GPU 3 case in the table above). The result records how many remapped rows followed uncorrectable errors (`inventory.remapped_rows_uncorrectable`); compare it with `nvidia-smi -q -d ROW_REMAPPER`.
- A100 SXM4 40GB and H200 are in the model table, from NVIDIA's published power and throughput figures; their temperature limit and clock are taken from the 80GB A100 and the H100. On those cards "Throughput vs. datasheet" should now be filled in (about 0.86 and 0.70 by the figures above) with no new finding on a healthy card.
- A run's ID no longer covers the local-only version field, so the IDs in `lot.json` equal the IDs the server gives the same results. Lots written by 0.4.0 and 0.4.1 still read.
