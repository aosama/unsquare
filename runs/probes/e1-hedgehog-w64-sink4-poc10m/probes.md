# Probes: hedgehog (checkpoints/e1-hedgehog-w64-sink4-poc10m.stage-C.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.6146 | 0.7942 | 0.9458 |
| 64 | 64 | 13.3576 | 0.6427 | 0.9665 |
| 256 | 64 | 12.7442 | 12.3321 | 0.0051 |
| 511 | 64 | 12.5910 | 12.3303 | 0.0022 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.6484 |
| 8 | 8 | 32 | 0.7891 |
| 16 | 16 | 32 | 0.8223 |
| 32 | 32 | 32 | 0.4102 |
| 64 | 64 | 32 | 0.0645 |
| 128 | 64 | 32 | 0.0220 |
| 256 | 64 | 32 | 0.0083 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained | KL to softmax_control_wt103 |
|---|---|---|---|
| 0-63 | 3.5648 | 1.0322 | 0.0083 |
| 64-255 | 3.1697 | 0.7573 | 0.0789 |
| 256-1022 | 3.0798 | 0.5945 | 0.1776 |

