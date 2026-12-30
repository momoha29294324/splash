# Mistral 5 Nano 95B on a 24 GB Mac (experimental)

This branch is Splash 1.9.3 with changes to how streamed experts are cached, read and drafted for. It was tuned on one
machine, a MacBook Pro M5 with 24 GB, for one model: Mistral 5 Nano 95B at 2.8 bits per weight, with ISTA-DASLab's IQ2_S
experts. It is not part of Splash. Please do not report its problems to the Splash project.

The [model page](https://huggingface.co/MoScale/Mistral-5-Nano-95B-Uncensored-47tps-24GB-Mac-2.8bpw) has the files, a start script and
the measurements. The settings are environment variables. Unset, each one keeps the behavior of 1.9.3.

| Variable | Value used | What it does |
| --- | --- | --- |
| `SPLASH_SIZES` | `4` | Neighbouring expert layouts share slots, in at most this many sizes |
| `SPLASH_QUOTAS` | 28 numbers | Each MoE block's part of the slots; a full store gives up its coldest expert among the blocks above theirs |
| `SPLASH_HEAT` | `160,100` | How fast an expert's past uses fade, and what its latest use adds. Read with `SPLASH_QUOTAS` |
| `SPLASH_PACKED` | a path | A copy of the experts as the GPU reads them, 30 GB. Written on the first start; then experts are read straight into their slots. Needs `SPLASH_SIZES` and `SPLASH_QUOTAS`. Only its size is checked: **delete it when the model's files change** |
| `SPLASH_GUESSES` | `8` | Experts of the next block read ahead in a decode step |
| `SPLASH_PSPARES` | `24` | Slots of each size that a prompt's read-ahead may fill |
| `SPLASH_CYCLE_ROWS` | `8` | Rows staged in one round |
| `SPLASH_DRAFT_WORDS` | a path | Token ids (uint32, sorted) that the draft proposes from. Text that leaves them goes back to the whole head |
| `SPLASH_FLOOR` | `0.16` | The least chance at which a drafted token is verified, instead of the fitted one. One lane only |

The verification step is unchanged, so these settings are meant to change speed and not answers. Not tested: other Macs,
other models, more than one request at a time.
