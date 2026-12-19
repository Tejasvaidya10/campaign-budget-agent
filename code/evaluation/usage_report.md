# Token usage and estimated API cost

500 requests. Output SHA-256 `63ce2e6af27b57ec2061e1b8e75b101308cac0eb9300e64c0d588aa6b31df3d8`.

| Provider / model | Calls | Uncached input | Cache writes | Cache reads | Output | Estimated USD |
|---|---:|---:|---:|---:|---:|---:|
| Anthropic / claude-haiku-4-5-20251001 | 513 | 3254130 | 0 | 0 | 38725 | 3.447755 |
| Anthropic / claude-sonnet-4-6 | 2372 | 5877651 | 7144 | 3293384 | 594407 | 27.564234 |
| Ollama (local) / qwen3.5:9b | 9 | 9014 | 0 | 0 | 2685 | 0.000000 |
| Ollama (local) / qwen3.5:9b-q4_K_M | 72 | 150548 | 0 | 0 | 26558 | 0.000000 |

Total 13,254,246 tokens across 2966 distinct model calls, estimated $31.011989.
Per request: 26508.5 tokens, 5.93 calls and $0.06202.

Totals deduplicate observations by their generation cache key. Local disk cache hits incur zero incremental API cost. The table includes the original cost of backing observations, including shared vision calls and both semantic judge stages. Five-minute Anthropic prompt-cache writes use 1.25 times the input price and reads use 0.1 times. Sonnet costs $3 input and $15 output per million tokens, Haiku costs $1 and $5. Local Ollama and on-device OCR incur no API charges. Groq was on the free plan. The cumulative Claude ceiling is $85, including development calls and unresolved reservations.

On-device OCR observed 131 distinct asset and window configurations. The local OCR framework provides no token counts.

The contest Claude ledger records $62.628621 of measured API usage across pilot, generation and review, including billed answers rejected by the schema. Outstanding maximum reservations are $0.990739. This aggregate overlaps the backing-generation table and is not added to it.
