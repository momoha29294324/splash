# Mistral 5 Nano on a 24 GB Mac

This branch runs Mistral 5 Nano 95B with 1 to 2 bit routed experts streamed from the SSD: 34.0 tok/s and 677 tok/s of
prompt reading with 125K tokens of context filled, on a MacBook Pro M5 with 24 GB (temperature 0.8, one round of three
answers of 700 tokens).

The model files, the setup commands and all measurements are on the
[model page](https://huggingface.co/MoScale/Mistral-5-Nano-95B-Uncensored-24GB-Mac).

## What it adds

On top of the Nano support of [#1312](https://github.com/incoai/splash/pull/1312) by Dominic Vonk:

- IQ1, IQ2 and IQ3 GGUF experts streamed from the SSD, in slot pools sized per tensor type
- trunk tensors read in Q4_K and Q5_K
- experts already in memory run while the missing ones are read
- a draft depth chosen from measured pass times
- faster router and trunk kernels, and restore points during long prompts, ported from podarok's
  [#1483](https://github.com/incoai/splash/pull/1483)
- the model decides whether to think after a tool result, after lightrow's
  [splash-inference#10](https://github.com/DominicVonk/splash-inference/pull/10)

[#1483](https://github.com/incoai/splash/pull/1483) is where this work is being prepared for Splash itself. This branch
is a fixed version that is known to work with the files above, not a maintained fork.

## Memory

| Context | `--expert-memory` on 24 GB |
|---|---|
| 128K, browsers and chat apps closed | `11.5G` |
| 128K, with a browser open | `10G` |
| 256K, browsers and chat apps closed | `10.8G` |

`engine memory budget exceeded` means the value is too high for the context. Avoid `auto` on 24 GB: it underestimated
the memory needed.
