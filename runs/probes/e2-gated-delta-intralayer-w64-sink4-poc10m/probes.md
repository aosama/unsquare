# Probes: gated_delta (checkpoints/e2-gated-delta-intralayer-w64-sink4-poc10m.stage-C.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.6027 | 1.0060 | 0.9229 |
| 64 | 64 | 13.3135 | 1.1299 | 0.9387 |
| 256 | 64 | 12.8993 | 12.7096 | 0.0047 |
| 511 | 64 | 12.8673 | 12.6839 | 0.0025 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.6016 |
| 8 | 8 | 32 | 0.7539 |
| 16 | 16 | 32 | 0.7773 |
| 32 | 32 | 32 | 0.3555 |
| 64 | 64 | 32 | 0.0610 |
| 128 | 64 | 32 | 0.0239 |
| 256 | 64 | 32 | 0.0127 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained | KL to softmax_control_wt103 |
|---|---|---|---|
| 0-63 | 3.5678 | 1.0648 | 0.0216 |
| 64-255 | 3.1982 | 0.8068 | 0.1163 |
| 256-1022 | 3.1152 | 0.6434 | 0.2239 |

