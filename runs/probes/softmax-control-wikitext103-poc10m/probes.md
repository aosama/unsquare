# Probes: softmax (checkpoints/softmax-control-wikitext103-poc10m.stage-C.safetensors)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.3791 | 0.7894 | 0.9490 |
| 64 | 64 | 13.2040 | 0.2193 | 0.9883 |
| 256 | 64 | 12.5774 | 0.1332 | 0.9891 |
| 511 | 64 | 12.3768 | 0.1362 | 0.9865 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.6875 |
| 8 | 8 | 32 | 0.7812 |
| 16 | 16 | 32 | 0.8203 |
| 32 | 32 | 32 | 0.7832 |
| 64 | 64 | 32 | 0.6919 |
| 128 | 64 | 32 | 0.5693 |
| 256 | 64 | 32 | 0.4116 |

Gate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained |
|---|---|---|
| 0-63 | 3.5788 | 0.9870 |
| 64-255 | 3.1110 | 0.6723 |
| 256-1022 | 2.9255 | 0.4310 |

