# Chapter 09 — Synthetic Trajectory Distillation, 4-bit QLoRA Training & GGUF/Ollama Export

> **Progress:** `88% → 93%`  
> **Layer Role:** Distills deep-research behavioral trajectories from frontier teacher models across 4 core agent tasks, fine-tunes `Qwen/Qwen2.5-3B-Instruct` via 4-bit NF4 QLoRA inside 6 GB VRAM using completion-only loss masking, and merges/exports the adapter into an Ollama-ready checkpoint.  
> **Prerequisites:** [01_infra_and_config.md](./01_infra_and_config.md), [04_agent_core.md](./04_agent_core.md)  
> **Downstream Consumers:** `Modelfile`, Ollama runtime (`deepsearch-3b:latest`), and [10_evaluation_suite.md](./10_evaluation_suite.md).

---

## 1. Conceptual References

- **QLoRA Math, NF4, VRAM Arithmetic & ChatML:** [finetuning/finetuning_jargon_explainer.md](../../finetuning/finetuning_jargon_explainer.md#L1-L335), [finetuning/README.md](../../finetuning/README.md#L1-L259)

> [!NOTE]
> **`Modelfile` Portability Note:** [finetuning/merge_and_export.py](../../finetuning/merge_and_export.py#L156-L162) writes `FROM {os.path.abspath(model_path)}` dynamically, whereas the repository's committed [Modelfile](../../Modelfile#L4) uses a portable relative path (`FROM ./models/deepsearch-slm-merged`).

---

## 2. Ordered Reading Checklist

1. [finetuning/__init__.py](../../finetuning/__init__.py#L1-L27) — Public package exports
2. [finetuning/configs/seed_topics.yaml](../../finetuning/configs/seed_topics.yaml#L1-L170) — 8-domain seed topic taxonomy
3. [finetuning/configs/qlora_3b_rtx3050.yaml](../../finetuning/configs/qlora_3b_rtx3050.yaml#L1-L65) — RTX 3050 6 GB QLoRA hyperparameters
4. [finetuning/generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py#L1-L1537) — Multi-provider teacher clients, progressive JSON recovery, semantic quality gates, and deficit-balanced checkpoint loop
5. [finetuning/dataset.py](../../finetuning/dataset.py#L1-L366) — ChatML validation, SFT formatting, and `-100` completion-only label masking
6. [finetuning/train_qlora.py](../../finetuning/train_qlora.py#L1-L340) — 4-bit NF4 base loading, 7-module LoRA, `paged_adamw_8bit`, training loop
7. [finetuning/merge_and_export.py](../../finetuning/merge_and_export.py#L1-L327) — CPU `bfloat16` LoRA weight merge, GGUF conversion, and Ollama `Modelfile` generator

---

## 3. End-to-End Fine-Tuning & Export Pipeline

```mermaid
flowchart LR
    Seeds["seed_topics.yaml<br/>(8 domains, 24 seeds)"] --> Gen["generate_synthetic_data.py<br/>OpenRouter / Gemini / RWTH-GPT<br/>+ Quality Gate & Checkpoint"]
    Gen --> JSONL["data/synthetic_dataset.jsonl<br/>(25% Decomp, 25% Tool, 35% Synth, 15% Reflect)"]
    JSONL --> DS["dataset.py<br/>validate_dataset_schema()<br/>ChatMLCompletionDataCollator (-100 mask)"]
    YAML["qlora_3b_rtx3050.yaml<br/>(NF4, r=16, seq=1024, paged_adamw_8bit)"] --> Train["train_qlora.py<br/>Qwen2.5-3B-Instruct -> LoRA Adapter"]
    DS --> Train
    Train --> Merge["merge_and_export.py<br/>CPU bf16 merge_and_unload()"]
    Merge --> GGUF["convert_hf_to_gguf.py -> Q4_K_M"] --> Ollama["Modelfile -> ollama create deepsearch-3b"]
```

---

## 4. File-by-File, Block-by-Block Deep Dive

### 4.1 Configs: [seed_topics.yaml](../../finetuning/configs/seed_topics.yaml) (170L) & [qlora_3b_rtx3050.yaml](../../finetuning/configs/qlora_3b_rtx3050.yaml) (65L)

- **`seed_topics.yaml` (`L6-L170`):** Organizes 24 structured research topics (each with 3 technical subtopics) across 8 high-entropy domains (`ai_ml_systems`, `computer_systems`, `physics_quantum`, `biotech_genomics`, `materials_energy`, `renewable_power`, `quantitative_finance`, `law_governance`) so the synthetic data generator avoids repetitive AI-only prompts.
- **`qlora_3b_rtx3050.yaml` (`L6-L65`):** Locks RTX 3050 6 GB constraints: `bfloat16` compute, `sdpa` attention, `use_gradient_checkpointing: true`, 4-bit `nf4` double quantization, LoRA `r=16` / `lora_alpha=32` across all **7** attention + MLP linear layers (`q/k/v/o_proj`, `gate/up/down_proj`), `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 4`, `warmup_ratio: 0.03`, `max_seq_length: 1024` (preventing the LM-head cross-entropy logits tensor from blowing past ~620 MB), and `optim: "paged_adamw_8bit"`.

---

### 4.2 [finetuning/generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py) (1,537 lines)

Distills multi-sample ChatML trajectory batches from cloud frontier models with strict schema validation and resumable checkpointing.

- **Task Distribution & Seed Loader** ([generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py#L35-L122))
  - Targets `TASK_DISTRIBUTION`: `query_decomposition` (`0.25`), `tool_calling` (`0.25`), `grounded_synthesis` (`0.35`), `gap_reflection` (`0.15`).
  - `TopicSeed` (`L79-L83`) & `load_seed_topics` (`L86-L122`): Load typed topic seeds from YAML and fall back to 2 built-in seeds if `seed_topics.yaml` is missing.

- **Three Teacher API Clients** ([generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py#L130-L545))
  - `OpenRouterClient` (`L130-L244`): Retries HTTP `429` (2x backoff) and `500/502/503/504` (1.5x backoff); queries `/auth/key` in `check_quota()` (`L227-L244`).
  - `GeminiClient` (`L247-L370`): Strips `models/` or `google/` prefixes (`L286-L289`), flattens `system` messages into `"system_instruction"`, maps `"assistant"` -> `"model"`, and enforces `"responseMimeType": "application/json"` (`L310`).
  - `RWTHGPTClient` (`L373-L545`): Implements dynamic **task-aware model routing** (`select_model_for_task` at `L417-L438`)—allocating quota-capped reasoning models (`gpt-6-luna` budget `<=250`, `gpt-6-sol` budget `<=60`) to synthesis & reflection while round-robining `gpt-oss-120b` and `mistralai-mistral-small-4-119b` for decomposition/tool calling. When `target_model` is `gpt-6-luna`/`sol`, sets `reasoning_effort="low"` and omits `temperature` (`L469-L472`), automatically marking the model exhausted and failing over to `UNLIMITED_MODELS` on HTTP `429` (`L495-L503`).

- **Quality Gate (`validate_single_trajectory`) & Batch Recovery (`parse_batch_response`)** ([generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py#L552-L890))
  - Regex/JSON helpers & result struct (`L553-L576`): `ValidationResult` (`L553-L556`), `extract_citations` (`L559-L561`), `clean_json_payload` (`L564-L570`), and `extract_chunk_ids_from_prompt` (`L573-L576`) extract and compare prompt `[Chunk ...]` IDs against model `[^...]` tags.
  - `validate_single_trajectory` (`L579-L689`) infers or enforces task type and rejects:
    - Task 1 (`query_decomposition`): non-JSON or `< 2` queries or queries `< 5` chars (`L622-L634`).
    - Task 2 (`tool_calling`): tools outside `{"web_search", "fetch_page_markdown"}`, missing `query`, or `fetch_page_markdown` URL not starting with `"http"` (`L637-L655`).
    - Task 3 (`grounded_synthesis`): zero `[^chunk_id]` tags, `< 15` words, or **any cited tag absent from `[Chunk id]:` in the user prompt** (`L658-L672`)—catching teacher citation hallucinations at generation time!
    - Task 4 (`gap_reflection`): missing boolean `has_gaps` or missing `sections_to_revise` / `follow_up_queries` lists (`L675-L687`).
  - `build_batch_generation_prompt` (`L697-L828`) requests `batch_size` (default `10`) trajectories per API call—including 20% error-recovery query-reformulation scenarios for Task 2 (`L737-L741`).
  - **Progressive Batch Salvage (`parse_batch_response`, `L831-L890`):** First attempts fence extraction + `json.loads` (`L835-L853`). If a batch hits `max_tokens` mid-JSON-array, falls back to scanning for `"messages"` and invoking `json.JSONDecoder().raw_decode(...)` object-by-object (`L856-L878`) so valid completed trajectories aren't lost!

- **Checkpointing, Deficit Balancing, Offline Dry-Run & Dataset Merge** ([generate_synthetic_data.py](../../finetuning/generate_synthetic_data.py#L898-L1537))
  - `GenerationCheckpoint` (`L1054-L1088`) + `get_trajectory_hash` (`L1091-L1095`): Tracks SHA-256 content hashes and per-task counts, auto-resyncing against an existing JSONL file on resume if counts diverge (`L1156-L1176`).
  - `generate_trajectories` (`L1098-L1323`): Picks the next `target_task` by maximum deficit against `TASK_DISTRIBUTION` (`L1219-L1226`), flushes accepted samples line-by-line, and supports `--dry_run` via `generate_mock_trajectories` (`L898-L1045`). `print_dataset_statistics` (`L1326-L1379`) reports final task distribution and token stats, and `merge_datasets` (`L1382-L1431`) validates, deduplicates, and atomically writes merged JSONL datasets via `.merge_tmp` replacement (`L1391-L1422`).

---

### 4.3 [finetuning/dataset.py](../../finetuning/dataset.py) (366 lines)

Handles ChatML schema validation, HuggingFace `Dataset` splitting, and completion-only loss masking.

- **`validate_dataset_schema`, `create_mock_dataset`, `format_chatml_for_sft` & `load_and_prepare_dataset`** ([dataset.py](../../finetuning/dataset.py#L30-L281))
  - `validate_dataset_schema` (`L30-L100`) enforces valid JSONL lines, `>= 2` messages per record, roles inside `{"system", "user", "assistant"}`, non-empty strings, and at least one `"assistant"` turn (`L55-L95`); `create_mock_dataset` (`L103-L219`) generates offline smoke-test records.
  - `format_chatml_for_sft` (`L222-L241`) & `load_and_prepare_dataset` (`L244-L281`) apply `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=False)` (`L236-L240`) and split `train` / `validation` using `seed=42` (`L274-L281`).

- **`ChatMLCompletionDataCollator`** ([dataset.py](../../finetuning/dataset.py#L284-L366))
  - Pre-encodes `response_template` (`"<|im_start|>assistant\n"`, `L303-L306`) and `"<|im_end|>"` (`L309-L310`) with `add_special_tokens=False`.
  - **Row-by-Row State Machine (`L329-L365`):** Scans `input_ids`:
    - While `not in_assistant`: whenever `row_input[i : i + resp_len]` matches `self.response_token_ids`, sets `in_assistant = True` and masks the delimiter itself (`-100` at `L347`), otherwise masks prompt tokens to `-100` (`L351`).
    - While `in_assistant`: preserves real token IDs for gradient updates **including the `<|im_end|>` token itself** (`L354-L357`, teaching turn termination!) before flipping `in_assistant = False` (supporting multi-turn conversations!).
    - Finally masks `pad_token_id` positions to `-100` (`L362-L363`).

---

### 4.4 [finetuning/train_qlora.py](../../finetuning/train_qlora.py) (340 lines)

Executes 4-bit QLoRA training inside 6 GB VRAM.

- **Allocator & VRAM Safeguards (`train`, `resolve_warmup_kwargs`, `load_config`, `print_gpu_memory_summary`, `parse_args`)** ([train_qlora.py](../../finetuning/train_qlora.py#L26-L96), [L99-L328](../../finetuning/train_qlora.py#L99-L328))
  - Sets `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` **before** `import torch` (`L27`) to curb fragmentation on 6 GB cards; `print_gpu_memory_summary` (`L48-L62`) and `load_config` (`L65-L71`) log VRAM watermarks and load the YAML config parsed via `parse_args` (`L291-L328`).
  - `resolve_warmup_kwargs` (`L74-L96`) inspects `TrainingArguments.__init__` so `warmup_ratio` (`0.03`) in YAML maps seamlessly to `warmup_ratio` on Transformers 4.x or float `warmup_steps` (`< 1`) on Transformers 5.x without `int(0.03) -> 0` truncation.
  - Supports `--dry_run` (or auto-generates `./data/mock_dataset.jsonl` if the target file doesn't exist at `L130-L137`).
  - Forces `tokenizer.padding_side = "right"` (`L153`, required for causal LM training vs left-padding for batched inference).
  - Loads base model with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=bfloat16)` and `device_map={"": 0}` (`L159-L178`)—pinning weights strictly to GPU 0 rather than `device_map="auto"`.
  - Runs `prepare_model_for_kbit_training(...)` + `gradient_checkpointing_enable()` (`L182-L188`), attaches `LoraConfig` across all 7 linear projections (`L196-L205`), sets `dataloader_pin_memory=False` (`L253`, avoiding extra host-pinned buffers), trains with HuggingFace `Trainer`, and writes `training_config.yaml` alongside the adapter (`L280-L285`).

---

### 4.5 [finetuning/merge_and_export.py](../../finetuning/merge_and_export.py) (327 lines)

Folds LoRA matrices into full 16-bit weights on CPU RAM and prepares GGUF/Ollama deployment artifacts.

- **`merge_lora_to_hf`** ([merge_and_export.py](../../finetuning/merge_and_export.py#L31-L126))
  - Defaults to `device="cpu"` (`L35`, using ~6 GB host RAM instead of GPU VRAM), loads `AutoModelForCausalLM` in `torch.bfloat16` with `low_cpu_mem_usage=True` (`L86-L92`), attaches `PeftModel`, calls `model.merge_and_unload()` (`L104`), and saves `safe_serialization=True, max_shard_size="4GB"` (`L108-L112`).
  - **GGUF/Ollama Compatibility Fixups (`L68-L81`, `L114-L123`):** Ensures `vocab.json` and `merges.txt` are copied from HuggingFace Hub if missing, and hoists nested `rope_parameters.rope_theta` into top-level `config.json["rope_theta"]` (`L120-L123`) so `llama.cpp` conversion scripts don't fail.
- **`convert_to_gguf`, `generate_ollama_modelfile`, `export_pipeline` & `parse_args`** ([merge_and_export.py](../../finetuning/merge_and_export.py#L129-L313))
  - `export_pipeline` (`L256-L300`) + `parse_args` (`L303-L313`) orchestrate `merge_lora_to_hf`, `convert_to_gguf` (`L195-L253`), and `generate_ollama_modelfile` (`L129-L192`), searching `./finetuning/tools/convert_hf_to_gguf.py` or `~/llama.cpp/convert_hf_to_gguf.py` (`L218-L227`); if absent, prints exact `llama.cpp` CLI instructions and falls back smoothly to pointing `Modelfile` directly at the merged HF directory (`L289-L293`) for `ollama create deepsearch-3b -f Modelfile -q q4_k_m`.

---

## 5. AI Tutor Kit

### Copy-Paste Tutor Prompt
> Let's study **Chapter 09 (Synthetic Data, QLoRA Training & GGUF Export)** in `DeepSearchLocal`. Read `finetuning/generate_synthetic_data.py`, `finetuning/dataset.py`, `finetuning/train_qlora.py`, and `finetuning/merge_and_export.py`. Walk me through: (1) how `RWTHGPTClient` and `parse_batch_response` maximize yield under free-tier quotas and truncated completions, (2) the token-level state machine inside `ChatMLCompletionDataCollator` (and why `<|im_end|>` is NOT masked), and (3) every VRAM optimization in `train_qlora.py` + the GGUF compatibility fixups in `merge_and_export.py`. Quiz me with 3 questions afterwards.

### Self-Check Questions

1. **In `ChatMLCompletionDataCollator`, why is `<|im_start|>assistant\n` masked with `-100` while `<|im_end|>` is NOT masked?**
   <details>
   <summary>Answer</summary>
   <code>&lt;|im_start|&gt;assistant\n</code> is part of the prompt framing injected before the model speaks, so it should not contribute to cross-entropy loss. Keeping <code>&lt;|im_end|&gt;</code> unmasked (lines 354–357) trains the model to emit the exact stop token at the end of every turn instead of rambling indefinitely.
   </details>

2. **How does `parse_batch_response` recover trajectories if a teacher LLM hits `max_tokens` midway through generating the 9th item in a 10-item JSON array?**
   <details>
   <summary>Answer</summary>
   When full-array <code>json.loads()</code> fails, lines 855–878 scan for occurrences of <code>"messages"</code>, walk backward to the opening <code>{</code>, and call <code>json.JSONDecoder().raw_decode()</code> incrementally to salvage items #1–#8 cleanly.
   </details>

3. **Why does `merge_lora_to_hf` default to `device="cpu"` and patch `config.json["rope_theta"]`?**
   <details>
   <summary>Answer</summary>
   Loading a 3B base model in 16-bit <code>bfloat16</code> requires ~6 GB, which would overflow an RTX 3050 6 GB GPU alongside CUDA overhead—merging on CPU system RAM avoids GPU OOM. Hoisting <code>rope_parameters.rope_theta</code> to top-level <code>rope_theta</code> prevents <code>llama.cpp</code> GGUF conversion scripts from failing on newer HuggingFace config layouts.
   </details>
