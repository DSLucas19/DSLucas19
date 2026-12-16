<img src="assets/lorenz.gif" width="100%" alt="HUY — LLM inference and memory systems. Animated ASCII Lorenz attractor.">

## Dương Quốc Huy

**LLM Inference Engineer** · **KV Cache Optimization Researcher** · **AI Systems Architect**

I study AI at VNU University of Engineering and Technology. I build small inference engines to understand where time and memory go during decoding.

**When VRAM fills up, which KV blocks should stay on the GPU?** A block that’s cheap to move can still be expensive to evict if the next token needs it back.

### `~/work`

**[AlloyKV](https://github.com/DSLucas19/AlloyKV)** · KV cache placement

I built a CPU simulator to replay cache access traces. My next experiment is to compare a policy based on reuse and transfer cost against one that evicts the least recently used block.

**[Mini Qwen](https://github.com/DSLucas19/mini-qwen-infer-engine)** · Inference in PyTorch

I implemented [attention with rotary embeddings](https://github.com/DSLucas19/mini-qwen-infer-engine/blob/master/attention.py) for Qwen2.5-0.5B. My [cache check](https://github.com/DSLucas19/mini-qwen-infer-engine/blob/master/test_cache.py) compares next-token logits from a full forward pass with those from prefill and a single decode step.

### `~/notes/kv-cache`

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json) stores **12 KiB per token** in a BF16 KV cache. At full context, one sequence needs **384 MiB** for keys and values alone.

```text
Tokens  KV cache · BF16
 2,048  █                  24 MiB
 4,096  ██                 48 MiB
 8,192  ████               96 MiB
16,384  ████████          192 MiB
32,768  ████████████████  384 MiB
```

<details>
<summary>How I calculated it</summary>

24 layers × 2 (K and V) × 2 KV heads × 64 elements × 2 bytes = 12,288 bytes per token. This estimate excludes model weights, allocator overhead and temporary buffers.

</details>

### `~/activity`

177 GitHub contributions · 14 Dec 2025 – 16 Dec 2026

<img src="assets/activity.svg" width="620" alt="Daily contribution heatmap and weekly sparkline. Peak week: 54 contributions.">

<sub>Daily counts: · 0   ░ 1   ▒ 2   ▓ 3   █ 4+ &nbsp; / &nbsp; Weekly totals on a square-root scale</sub>

---

I also co-founded [SIGMASAT](https://sigmasat1600.com), where I build tools for SAT practice.

<sub>ASCII Lorenz attractor by [bas3line](https://ascii.rest/lorenz/) · [MIT license](assets/LICENSE-ascii.rest.txt)</sub>
