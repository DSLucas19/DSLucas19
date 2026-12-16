<p align="center">
  <img width="540" src="assets/lorenz.gif" alt="HUY — LLM inference and memory systems. Animated ASCII Lorenz attractor.">
</p>
<h2 align="center">Dương Quốc Huy</h2>
<p align="center"><samp>AI @ VNU–UET &nbsp; / &nbsp; Co-founder @ <a href="https://sigmasat1600.com">SIGMASAT</a></samp></p>
<p align="center">I build LLM inference engines and study how to fit longer conversations into GPU memory.</p>

### Selected work

**[AlloyKV](https://github.com/DSLucas19/AlloyKV)** &nbsp; <samp>KV cache research</samp><br>
When GPU memory fills up, which blocks should stay? I built a CPU simulator to compare FIFO and LRU across GPU and host memory. [Read the experiment design →](https://github.com/DSLucas19/AlloyKV/blob/main/docs/M0.md)

**[Mini Qwen](https://github.com/DSLucas19/mini-qwen-infer-engine)** &nbsp; <samp>Inference engine · PyTorch</samp><br>
I implemented Qwen2.5 attention with rotary embeddings and a KV cache, then wrote a test comparing cached decoding with a full forward pass. [Inspect the logit comparison →](https://github.com/DSLucas19/mini-qwen-infer-engine/blob/master/test_cache.py)

### What fits in memory?

For Qwen2.5-0.5B, one 32,768-token sequence takes **384 MiB** of KV cache. Eight independent sequences take **3 GiB** before weights and runtime overhead.

<img src="assets/kv.svg" width="100%" alt="Estimated BF16 KV cache for Qwen2.5-0.5B. Rows show 1, 2, 4 and 8 independent sequences; columns span 2,048 to 32,768 tokens per sequence. Memory rises from 24 MiB to 3 GiB.">

<details>
<summary>How the estimate works</summary>

[Model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json) · 24 layers × 2 KV heads × 64 elements × 2 (key and value) × 2 bytes = **12 KiB per token**. Multiply by tokens per sequence and sequence count. Assumes BF16 with no prefix sharing. These are calculated sizes, not measured GPU usage.

</details>

<p align="center"><sub>ASCII Lorenz attractor by <a href="https://ascii.rest/lorenz/">bas3line</a> · <a href="assets/LICENSE-ascii.rest.txt">MIT</a></sub></p>