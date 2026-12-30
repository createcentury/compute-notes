"""Generate the static pages (hand-written text; numbers transcribed from private work logs)."""
import pathlib

HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>{title}</title>
<link rel="stylesheet" href="{root}style.css"></head><body>
<nav><a href="https://createcentury.github.io/">Soki Fukuda</a><a href="https://createcentury.github.io/experiment-notes/">Experiment notes</a><a href="https://createcentury.github.io/compute-notes/">Compute &amp; infra</a><a href="https://createcentury.github.io/rl-notes/">RL study notes</a></nav>
<main>
"""
FOOT = """<footer><p>Work-in-progress notes, not peer reviewed. Written up from my work logs with an AI coding
assistant (Claude Code). These are observations on my own two machines, not general compatibility statements.
Corrections welcome.</p></footer></main></body></html>
"""

def page(path, title, body, root="../"):
    p = pathlib.Path(path); p.parent.mkdir(exist_ok=True)
    p.write_text(HEAD.format(title=title, root=root) + body + FOOT)

BACK = '<p><a href="../">&larr; all notes</a></p>\n'

page("verl-wsl2/index.html", "verl on WSL2 vs native Ubuntu", BACK + """
<h1>verl failed on WSL2 and ran on native Ubuntu</h1>
<p class="meta">2026-12-19</p>
<p>One 96 GB RTX PRO 6000 (Blackwell). Task: verl PPO on GSM8K with Qwen2.5-0.5B-Instruct (actor and critic), in Docker.</p>
<p class="tldr"><strong>TL;DR.</strong> No configuration I tried completed a single training step on Windows 11 + WSL2.
After I replaced the OS with Ubuntu 24.04, all 58 steps ran. The driver version changed at the same time,
so this does not isolate WSL2 as the cause.</p>

<h2>What failed on WSL2</h2>
<table class="text">
<tr><th>Setup</th><th>Symptom</th><th>Workaround tried</th></tr>
<tr><td>verl v0.6.1, vLLM 0.11 image, driver 572.83</td><td><code>CUDA driver error: unknown error</code> in FSDP <code>lazy_init</code> when switching to rollout (0/58 steps)</td><td><code>free_cache_engine=False</code>, <code>CUDA_LAUNCH_BLOCKING=1</code>, <code>rollout.enforce_eager=True</code>: no change</td></tr>
<tr><td>Same, driver 581.57, <code>NCCL_CUMEM_ENABLE=0</code></td><td>Same error</td><td>&mdash;</td></tr>
<tr><td>verl main, vLLM 0.24 image</td><td><code>TransferQueue total_storage_size</code> is null</td><td>Set <code>++transfer_queue.backend.SimpleStorage.total_storage_size=4096</code>: fixed</td></tr>
<tr><td>same</td><td><code>ncclUnhandledCudaError</code></td><td><code>NCCL_CUMEM_ENABLE=0</code>: fixed</td></tr>
<tr><td>same</td><td><code>cuMemCreate</code> fails in vLLM sleep mode (<code>cumem_allocator.cpp:211</code>), reported as out of memory although it was not one</td><td><code>enable_sleep_mode=False</code>: gets further</td></tr>
<tr><td>verl <code>ce195c9</code>, vLLM 0.24 image</td><td><code>CUDA error: invalid resource handle</code> in the vLLM worker</td><td>none found</td></tr>
</table>

<h2>Isolating it</h2>
<p>In the vLLM 0.11 image, a standalone script (torch allocation, then vLLM generation in eager mode, with CUDA graphs and
with sleep mode, then torch allocation again) passed. The first error therefore appeared only on verl's in-process
FSDP + vLLM path, not with vLLM alone. I did not repeat this test with the vLLM 0.24 image.</p>
<p>My guess for the last error is CUDA IPC weight synchronisation under WSL2. I did not verify it.</p>

<h2>On native Ubuntu</h2>
<p>Same verl commit and image, driver 620.73.04. None of the WSL2 workarounds was set; only the
<code>total_storage_size</code> override stayed. Validation accuracy went from 0.000 (step 10) to 0.460 (step 58),
about 17 minutes of wall time. The PPO vs GRPO comparison run on this setup is in the
<a href="https://createcentury.github.io/experiment-notes/2026-12-19/">experiment note</a>.</p>
""")

page("fitting-in-vram/index.html", "What fitted on 16 GB and 96 GB", BACK + """
<h1>What fitted on 16 GB and on 96 GB</h1>
<p class="meta">2026-12-19 to 12-28</p>
<p class="tldr"><strong>TL;DR.</strong> verl PPO with a 0.5B model did not fit 16 GB VRAM and 30 GB host RAM in five attempts. On 96 GB, full-parameter 8B/12B training did not fit, but a 12B LoRA did (peak 67 GB).</p>
<p>RTX 5070 Ti (16 GB VRAM, about 30 GB host RAM) and RTX PRO 6000 (96 GB VRAM).</p>

<h2>16 GB: verl PPO, Qwen2.5-0.5B, did not fit</h2>
<p>Settings as on the 96 GB card (batch 256, response length 256), five 3-step attempts.</p>
<table class="text">
<tr><th>Change</th><th>Result</th></tr>
<tr><td>Default Ray worker counts</td><td>Killed for <em>host</em> RAM (28.5 of 29.9 GB); GPU peak only 8.6 GB</td></tr>
<tr><td>2 agent-loop, reward and storage workers</td><td>CUDA out of memory in <code>update_actor</code></td></tr>
<tr><td>Offload keys with a wrong critic path</td><td>Config error. The working keys are <code>critic.fsdp.param_offload</code> / <code>optimizer_offload</code></td></tr>
<tr><td>vLLM memory fraction 0.2 + offload</td><td>vLLM: no memory for KV cache blocks</td></tr>
<tr><td>Fraction 0.3 + offload</td><td>Stuck at step 0, Ray killing workers for host RAM</td></tr>
</table>
<p>Offload moved the problem from VRAM to host RAM. GRPO, smaller batches and LoRA were not tried in verl here.</p>

<h2>96 GB: larger models</h2>
<ul>
<li>verl GRPO with full-parameter 8B and 12B models ran out of memory (FSDP actor about 61 GB plus vLLM), also with <code>param_offload</code>.</li>
<li>Gemma-3-12B with LoRA (rank 32) ran, peak 67 GB, about 58 s per step in a 3-step smoke test.</li>
<li>A 27B critic model served next to a driving policy needed 53&ndash;70 GB. Two evaluation slots did not fit; with one slot a later run still ran out of memory until <code>PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True</code> was set.</li>
</ul>

<h2>Parallel small jobs were not faster</h2>
<p>Four JAX offline-RL trainings sharing the card (memory fraction 0.22 each, peak about 88 GB) took about 227 s,
against about 207 s estimated for the same work run one after another. One measurement, with a dataset download
running at the same time, and JIT compilation included.</p>
""")

page("pitfalls/index.html", "Setup and long-run pitfalls", BACK + """
<h1>Setup and long-run pitfalls</h1>
<p class="meta">2026-12-19 to 12-26</p>
<p class="tldr"><strong>TL;DR.</strong> Fixes for driver and OS breakage, and for ways an unattended run silently did the wrong thing: a wrong PID, an uncached file, a misleading exit code.</p>
<p>Things that cost me time, with the fix.</p>

<h2>Drivers and OS</h2>
<ul>
<li><strong>Blackwell needs a new enough torch build.</strong> A lock file pinned torch 2.7.1+cu126, which fails with <code>no kernel image is available</code>; 2.7.1+cu128 worked.</li>
<li><strong>A release upgrade (24.04 to 26.04) removed <code>nvidia-utils</code></strong> and broke a venv built on the system Python. Reinstalled the package and rebuilt the venv with a uv-managed Python.</li>
<li><strong>Slow desktop with the monitor on the NVIDIA port:</strong> the unused CPU iGPU logged <code>Not enough memory for command submission</code> every few seconds. Blacklisting <code>amdgpu</code> stopped it.</li>
<li><strong>Docker in WSL2:</strong> image pulls failed until <code>credsStore</code> was removed from <code>config.json</code>.</li>
</ul>

<h2>Unattended runs</h2>
<ul>
<li><strong>The PID file held the wrapper's PID.</strong> <code>kill</code> missed the server, the old critic model kept running, and the next evaluation used the wrong one. The three affected evaluation runs were invalid and had to be rerun.</li>
<li><strong>A hidden network dependency.</strong> One missing Hugging Face config file made every route fail once the network cable was unplugged. Cache everything and set <code>HF_HUB_OFFLINE=1</code> before the run.</li>
<li><strong><code>EXIT 0</code> that meant nothing:</strong> my wrapper printed the exit status of the preceding <code>echo</code>, not of the job.</li>
</ul>
""")

page("index.html", "Compute & infra notes", """
<h1>Compute &amp; infra notes</h1>
<p>Getting RL training and evaluation to run on two local GPU machines: what broke, how I narrowed it down, and what remains unexplained.</p>
<ul class="entries">
<li><a href="verl-wsl2/">2026-12-19</a> &mdash; verl failed on WSL2 and ran on native Ubuntu</li>
<li><a href="fitting-in-vram/">2026-12-19 to 12-28</a> &mdash; What fitted on 16 GB and on 96 GB</li>
<li><a href="pitfalls/">2026-12-19 to 12-26</a> &mdash; Setup and long-run pitfalls</li>
</ul>
""", root="")
