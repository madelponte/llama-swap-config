# llama-swap-config
config for llama-swap on strix-halo 128G

## Measure model memory for `capacities.mem`

Run `measure_mem.py` with Python 3.9+ on the **Strix Halo host**, not on a
remote client. No extra packages are needed. Set `LLAMA_SWAP_API_KEY` to a key
with inference and operator access. `LLAMA_SWAP_URL` must point to the
llama-swap instance on this machine (default `http://127.0.0.1:8080`).

```sh
export LLAMA_SWAP_URL=https://api.ai.mdelponte.com
python3 measure_mem.py --list
python3 measure_mem.py --model Qwen3.8-27B
python3 measure_mem.py --model Ideogram-4.6-Dev --image photo.jpg
python3 measure_mem.py --all
```

Use an idle server. The script refuses to start with models loaded unless you
pass `--unload-existing`, which stops them **without restoring them**. It
profiles each local model separately, unloads it after the request, and prints
a suggested `mem` value without changing `config.yaml`. Failed requests do
not produce a recommendation; check the exit status after a batch.

By default it sends a short chat prompt (up to 128 output tokens), edits a
synthetic 1024×1024 PNG, or transcribes five seconds of silence. For realistic
peaks, pass `--prompt-file long.txt --max-tokens 1024`, `--image photo.jpg`
(also sent to vision-capable chat models), or `--audio speech.wav`. Use the
largest workloads you expect to serve; a short test won't exercise a full
context window. Only supply files you want sent to the selected models.

The script samples every 200 ms from before loading through inference. It
takes the larger of the peak GPU increase (VRAM + GTT) and peak drop in Linux
`MemAvailable`, adds 7% and rounds up to 500 MiB. These host-wide measurements
overlap on unified memory, so don't sum them. Other activity can skew the
results, and very short spikes can be missed.

