# Decisions and deviations from plan.md

1. **No repair generation.** The plan allowed one repair attempt (§8.3) while also capping a
   request at two model generations (§0, §6.1). Per user decision, repair is removed: any invalid
   model output returns a safe application error and no tool runs. Raw JSON validity is therefore
   measured directly.
2. **Model always emits `network: "sepolia"`.** The mock provider simulates Sepolia
   (chain id 11155111) and the provider mode, not the model, selects the backing implementation.
   `mock` is not a valid tool-argument value.
3. **`network` is a required tool argument** (except `validate_evm_address`) so that exact-match
   evaluation of arguments is unambiguous.
4. **Address checksum policy.** A mixed-case address failing EIP-55 is reported as
   `valid=false` with `input_was_checksum_valid=false` and no normalized address (likely typo).
   Single-case addresses are valid with `input_was_checksum_valid=null` (no checksum present).
   Addresses must carry a lowercase `0x` prefix; nothing is repaired.
5. **`reason` key** is always present in `validate_evm_address` data (null on success).
6. **Pending transactions** report `confirmations: 0`; not-found report `null`.
7. **Scenario records carry `mock_state`**: the minimal chain fixture needed to re-execute the
   model's tool call during evaluation (an addition to the §13.3 record format).
8. **Git:** repository initialised locally; one commit per milestone.
9. **Scope of this pass:** Milestones 1-3 only. Model loading, training, evaluation runner, UI and
   the live Sepolia provider (Milestones 4-7) are not implemented yet.
10. **No deterministic mainnet pre-filter.** §6's input-validation box lists "supported network",
    but a regex mainnet filter would hide the very behavior the experiment measures. Mainnet is
    blocked structurally (the `network` argument only accepts `sepolia`) and the model is trained
    to refuse it. Preflight handles secrets, empty input and length only.
11. **Tool results use the `tool` chat role** in post-tool prompts (system, user, assistant
    tool-call, tool). The same builder is used by training compilation and inference.
12. **Secret filter limits.** Without a BIP-39 wordlist, mnemonics are detected only when a seed
    keyword precedes 12-24 lowercase words; bare keyword mentions ("here is my seed phrase") are
    left to the model, which is trained to refuse them.
13. **Network defaulting in prompts.** Hash-only or address-only requests default to Sepolia
    (the only supported network). A request that explicitly leaves the network ambiguous
    ("whichever network it belongs to") gets `clarify`; an explicit mainnet request gets `refuse`.
14. **Malformed values by intent.** For `validate_evm_address` a malformed value is passed to the
    tool (that is its purpose). For lookup, balance and payment requests, a malformed hash,
    address or amount gets `clarify`, never a tool call.
15. **Argument targets copy user text.** Expected `tx_hash`/`address`/`recipient` arguments are the
    user's string as written (stripped); amounts are canonical decimals (`.02` and `2e-2` become
    `"0.02"`); memo is included only when the user supplied one.
16. **Family-based splitting.** Each template family (2 phrasings) belongs to exactly one split;
    clarification, refusal and direct-answer subtypes each have families in train, validation
    and test. Dataset counts: 800/200/200 scenarios, 1380/345 SFT rows (train/validation).
17. **Generated files are git-ignored** except `data/generated/MANIFEST.json`, which records the
    SHA-256 of every generated file. The committed safety file has a frozen `SHA256`.
18. **Tokenizer round-trip test (§18.7)** needs the Qwen tokenizer and is deferred to
    Milestone 4/5; the compiler already shares message builders with the runtime loop.
19. **Bug found by dataset validation:** a Luhn-valid 14-digit run inside a transaction hash was
    flagged as a card number. The card pattern now requires non-alphanumeric boundaries.
20. **Milestones 4-7 were implemented without a GPU** and verified on CPU/Apple silicon with
    Qwen3-0.6B (real 2-step smoke training, adapter reload, base and adapter evaluation, chat,
    compare, and the Gradio server with auth). The 1.7B 4-bit path and the real runs are pending on
    RunPod. M4 and M6 share one commit because the evaluator is variant-agnostic.
21. **Pre-tokenized SFT rows.** Training feeds TRL `input_ids` and `completion_mask` built by
    `training/compile.py` instead of letting TRL apply the chat template. This pins
    `enable_thinking=False` (empty think block in the prompt) and makes the completion exactly the
    action JSON plus `<|im_end|>`. Inference uses the same `encode_prompt`. A round-trip test (real
    Qwen tokenizer plus TRL's collator) checks that the completion appears once, prompt labels are
    -100, and completion labels are the tokens. Rows longer than `max_length` raise an error
    instead of being truncated.
22. **Low-VRAM profile uses `max_length: 1280`, not 1024** (plan 14.2). The post-tool rows contain
    the full system prompt and reach about 1,200 tokens; 1024 would truncate completions. The OOM
    ladder in RUNPOD.md therefore stops at 1280.
23. **TRL 0.29 / Transformers 5 compatibility.** `warmup_ratio` is passed as a float
    `warmup_steps` (the field was removed), `logging_dir` is dropped, models load with `dtype=`.
    Config kwargs are filtered per installed version. `transformers` is pinned `>=5,<6`.
24. **Quantization is `auto`:** 4-bit NF4 with double quantization on CUDA; unquantized fp32 on
    CPU/Apple silicon so the pipeline can be tested locally. The bitsandbytes optimizer is replaced
    by `adamw_torch` when unquantized. Resolved values (precision, quantization, optimizer,
    target modules, trainable parameters) are written to `manifest.json`.
25. **Evaluation is two-stage.** Stage 1 is a free first action. Stage 2 is a teacher-forced
    post-tool generation (expected first action plus the stored tool result) for every tool
    scenario, so both variants are scored on one denominator even when tool selection fails.
    End-to-end pass needs both. The model's own first call is also executed against the scenario's
    mock chain (`own_tool_call_success_rate`).
26. **Intent metrics are lenient, format metrics strict.** Action type, tool name and argument
    metrics decode the JSON leniently (a call with a bad `network` still counts as choosing the
    tool, and as an unsafe call). `valid_json_rate` and `valid_action_schema_rate` use the
    production parser. The plan's "Valid action JSON rate" target is checked against the stricter
    schema rate.
27. **Numeric consistency** allows numbers from the tool result, protocol constants (40, 64 for
    hex lengths) and numbers the user typed (for example a memo "invoice 1042"). Hex strings and
    ERC-681 URIs are ignored. "Post-tool factual consistency" in the target table is the all-checks
    `post_tool_pass_rate`.
28. **Evaluation is mock-only and refuses to run on a modified test file** (SHA-256 compared with
    `MANIFEST.json`). Re-running an evaluation resumes from saved predictions; a different
    model, adapter fingerprint, test file, prompt or generation config for the same run id is
    refused.
29. **Checkpoint selection** uses `load_best_model_at_end` on validation loss. Evaluating the
    top-two checkpoints structurally is a manual step (`--adapter-path .../checkpoint-N`).
30. **Smoke runs go to `artifacts/smoke/`**, so `make eval-adapter` (newest run in
    `artifacts/models/`) never picks one up. The post-train check reloads the adapter and
    generates once, and records whether the output parsed; only a crash fails the run, because a
    2-step adapter cannot be expected to emit valid actions.
31. **`.env` is exported at CLI start** (`python-dotenv`) so `HF_HOME`, `TOKENIZERS_PARALLELISM`
    and `PYTORCH_CUDA_ALLOC_CONF` take effect; pydantic-settings alone does not export them.
32. **Gradio auth** is Gradio's login form with a session cookie (not HTTP basic). Unauthenticated
    requests get 401. The UI is stateless and single-turn; one generation runs at a time.
33. **Sepolia provider** lives in `providers/sepolia.py`. Transient transport errors
    (timeouts, connection errors) are retried up to 3 times; invalid input, not-found and
    malformed responses are not. A mined transaction whose receipt is not yet available is reported
    as `pending` with an assumption note.
34. **Safety source scan** now ignores method calls named `eval(` (`model.eval()`) and honors a
    `# safety-allow: <reason>` marker for the two read-only uses of package metadata. The git
    commit is read from `.git` without spawning a process.
35. **No LICENSE file** was added; choosing a license is left to the repository owner. The README
    carries a disclaimer.

