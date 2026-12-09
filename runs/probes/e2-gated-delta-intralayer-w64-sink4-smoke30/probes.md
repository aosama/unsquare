# Probes: gated_delta (checkpoints/e2-gated-delta-intralayer-w64-sink4-smoke30.stage-A.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.3791 | 0.7894 | 0.9490 |
| 64 | 64 | 13.2040 | 0.6692 | 0.9705 |
| 256 | 64 | 12.8083 | 12.8660 | 0.0050 |
| 511 | 64 | 12.8739 | 12.7258 | 0.0020 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.6875 |
| 8 | 8 | 32 | 0.7812 |
| 16 | 16 | 32 | 0.8203 |
| 32 | 32 | 32 | 0.3848 |
| 64 | 64 | 32 | 0.0698 |
| 128 | 64 | 32 | 0.0293 |
| 256 | 64 | 32 | 0.0161 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained | KL to softmax_control_wt103 |
|---|---|---|---|
| 0-63 | 3.5788 | 0.9870 | 0.0000 |
| 64-255 | 3.2614 | 0.7591 | 0.1637 |
| 256-1022 | 3.3149 | 0.7199 | 0.4220 |

