# Probes: hedgehog (checkpoints/e1-hedgehog-w64-sink4-stage-a-early.stage-A.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.1312 | 0.6752 | 0.9594 |
| 64 | 64 | 12.9978 | 0.6067 | 0.9769 |
| 256 | 64 | 12.4525 | 12.1407 | 0.0048 |
| 511 | 64 | 12.3326 | 12.1606 | 0.0015 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.7500 |
| 8 | 8 | 32 | 0.8242 |
| 16 | 16 | 32 | 0.8145 |
| 32 | 32 | 32 | 0.3965 |
| 64 | 64 | 32 | 0.0586 |
| 128 | 64 | 32 | 0.0146 |
| 256 | 64 | 32 | 0.0039 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained |
|---|---|---|
| 0-63 | 4.4341 | -0.0000 |
| 64-255 | 3.7318 | 0.1023 |
| 256-1022 | 3.5348 | 0.2495 |

