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
