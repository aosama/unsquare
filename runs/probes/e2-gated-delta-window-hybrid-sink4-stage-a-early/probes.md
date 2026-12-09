# Probes: layered (checkpoints/e2-gated-delta-window-hybrid-sink4-stage-a-early.stage-A.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 15.0650 | 8.1274 | 0.1156 |
| 64 | 64 | 13.9474 | 9.5639 | 0.0494 |
| 256 | 64 | 13.2416 | 12.7269 | 0.0002 |
| 511 | 64 | 13.0010 | 13.3374 | 0.0003 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.0312 |
| 8 | 8 | 32 | 0.0859 |
| 16 | 16 | 32 | 0.0566 |
| 32 | 32 | 32 | 0.0146 |
| 64 | 64 | 32 | 0.0073 |
| 128 | 64 | 32 | 0.0020 |
| 256 | 64 | 32 | 0.0000 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained |
|---|---|---|
| 0-63 | 4.9890 | 0.7606 |
| 64-255 | 4.3734 | 0.8256 |
| 256-1022 | 3.9964 | 0.7157 |

