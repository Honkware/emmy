# Snags and inefficiencies met while bringing EXL3 up to date

A running log. One entry per thing that cost time or blocked work, with what was measured and what state it is in.
It is a working note: drop it, or turn the open entries into issues, before this branch becomes a pull request.

Machine for every number below unless said otherwise: 4 cores, 15 GB, no GPU. Model: `turboderp/Qwen3-0.6B-exl3`,
the 4.0bpw revision (28 layers, hidden 1024, 197 coded linears).

## Open

### 1. A first compile of an EXL3 layer takes hours with no measured evidence

- `emmy compile <model> --layer 0 --seq-len 16 --ir kernel` did not finish in 117 minutes (432 CPU-minutes).
- Nothing failed. The time goes to the greedy pick over kernel-set forks, which builds every cut option when the tune
  DB holds no row for the fork.
- The first fork has 66 options. Each takes 65 to 110 seconds to build, four at a time: about 25 minutes for that one
  decision. In the 117 minutes, 91 decisions were taken; four of them took 10 to 21 minutes each and the rest a
  second or less.
- A golden removes the cost for every later compile, but recording one needs a first compile and a card. No EXL3
  golden is in the repository.
- The programs serving compiles are far cheaper than a whole layer: the twin `pre1@b4` of the same model has 61 cut
  options at about 1 s each and took every cut decision in 48 s. Its schedule ranking had not finished at 112 s, so
  its full compile time is still unknown.

### 2. Normal form is slow on a body that holds the packed decode

- Profile of one cut option (86 s): `normalize_body` 47 s over 4 calls, `Fold.fuse` 26 s over 1324 calls in the
  twisted rewrite, `written_out` 10 s over 3 calls. Python outside those is about 3 s.
- The extensions are release builds.
- Native stack samples spread across value numbering and the rule for what is a subroutine. No single slow function
  stood out, so this reads as scaling with body size.
- Not investigated further. A change here moves kernel identities and every golden.

### 3. A long compile cannot be resumed

- The machine restarted during an unbounded run of the compile in entry 1 and all of its work was lost.
- Cut decisions already taken are kept only in the process. Nothing was written to the tune DB, since ranking by the
  prior measures nothing.

### 4. Whole-model compile of the 28 layer model runs out of memory in loop fusion

- `emmy compile <model> --seq-len 16 --ir loop` on all 28 layers was killed for memory after 14.5 minutes. Memory
  held near 5.8 GB for about 830 s, then rose to about 13.9 GB in under a minute, in the merge of loop ops.
- Before that point the long phase sat in whole-graph walks run on each rewrite (`Graph.topological_order`,
  `Graph.remove_orphans`).
- A one-layer cut of the same checkpoint, head included, compiles in about 3 minutes.
- Not investigated. Not checked on a machine with more memory, nor against an untied model of the same size.
- Serving is not affected: it compiles one program per layer shape.

### 5. A packed output head under the plain or `mcg` codebook has never run on a card

- The head was kept packed for the `mul1` codebook only; the others fell back to a decoded dense copy. The limit
  came in with the first version of the head (#498) with no stated reason, and its card test used `mul1` alone.
- The limit is removed on this branch. The spelling is the trunk's, the three codebooks have the same value range
  (largest value 3.97, 3.95 and 3.45), and at real head size all three lower to one Tile kernel that is offered the
  same tensor-core tiles.
- On CPU the spelled logits match the decoded head for all three. The compiled kernels for the plain and `mcg`
  codebooks are new and unmeasured: run the card test in `tests/serving/generation/test_coded_head.py` before this
  ships.

### 6. Programs with a symbolic row count cannot run on the NumPy backend

- `head_graph` leaves the row count symbolic inside the spelled reshapes, and `specialize_program` does not reach
  them, so `NumpyBackend().run` fails with `'Dim' object cannot be interpreted as an integer`.
- The symbolic serving twins fail the same way in `IndexMapOp.forward`.
- Checks here spell the program at a static row count instead.

### 9. Expert rates that differ inside one layer cannot be served

- Serving stacks all the experts of a layer into one tensor per weight, so every expert of a layer must share one
  trellis width. Rates that differ from layer to layer are handled (a group of layers per expert signature).
- `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-v2-2.50bpw` spends rates per expert: 18 distinct (gate, up, down) profiles over
  10240 experts. On its real shapes the stack fails for 36 of 40 layers, the first at layer 3 (`[128, 32, 32]` at
  expert 0 and `[128, 32, 40]` at expert 143).
- Not changed. This is the main thing between Emmy and a current EXL3 model with expert layers.

### 10. A coded trunk has no form for the hyper-connection seam

- `build_moe_split_wrapper` raises `the hyper-connection seam has no coded-trunk or float32-residual form` for any
  EXL3 checkpoint of that architecture, also where the weights the seam compiles are stored dense, as here.
- The EXL3 form of the expert module has no `slots_sum`, which the summed slot program of that architecture asks for.
- Both read from the code and met when building twins for the model in entry 9; the full load was not run.

### 11. A checkpoint may name an architecture Transformers does not know

- The model in entry 9 declares `model_type: qwen4_moe`. Transformers 5.19 knows the same module names as
  `qwen4_exp`. The check here ran on a copy of the config with the type renamed, equivalence assumed from the names.

### 12a. The packed EXL3 head has no serving twin

- A golden records twins, and the head program is not one, so a golden cannot cover the packed head. A boot under
  `--strict-evidence` should stop there. Read from the code, not run.
- No log line says the packed head or the stored embedding is in use; the sign is that `decoded the lm_head` is
  absent.

### 12b. No card test covers a half rate

- `test_exl3_checkpoint_e2e_cuda` is always skipped, and the card tests for the head and the stacked experts run at
  whole rates.

### 12. The repository already skips a test over the slow pick for coded experts

- `test_laguna_coded_expert_inputs_are_spelled_per_allocation_profile` is skipped with `global greedy ranking still
  traverses the full coded-expert schedule space`. It is the cost of entry 1, seen on the expert program.

## Fixed on this branch

### 7. A half bit rate was read as the whole rate below it

- The in-graph decode took `K = words // 16`, so a tile of 40 words (2.5 bits) decoded as 2 bits with no error.
- The output head and the stacked expert inputs refused any width that is not a multiple of 16 words.
- All three now read the rate one way and refuse a width that encodes none.

### 8. Under a config that ties head and embedding, serving swapped the stored embedding for the decoded head

- `turboderp/Qwen3-0.6B-exl3` sets `tie_word_embeddings` but stores a plain f16 embedding and a separate coded head.
- Serving refused the packed head for a tied config, decoded the head, then handed that decoded head to the runner as
  the embedding table in place of the stored one. On CPU the two tables differ by 2.1 % and the logits move by 1.3 %.
- Now the file decides: a stored coded head is the head, packed, and the runner keeps the embedding it loaded.
- The loading tests for this need vLLM, which `make setup` does not install, so they are skipped in a default
  environment. They were run here in a separate environment with vLLM 0.23.

### 13. Two expert profiles could share one twin name

- A twin was named by the sorted set of its rates, so gate and up at 2.5 with down at 3 and gate and up at 3 with
  down at 2.5 were both `b2.5-3`, and the later one silently replaced the earlier. The model in entry 9 lost 5 of
  its 18 profiles that way.
- A twin is now named by its one rate, or by the rates in gate, up, down order where they differ.

### 14. The compile's loader tied a head and an embedding the file stores apart

- `load_quantized_twin` built the model from a config that ties head and embedding, then loaded two different stored
  tensors into the one shared parameter, so one overwrote the other and the eager reference was wrong as well.
  Whole-model compile then stopped with `coded weight ... must have exactly one consumer, found []`.
- The loader now leaves the two untied where the file stores both and they differ, the rule Transformers' own
  loading applies.
- The serving loader `load_quantized_split_twin` also ties weights and was not examined for this case.


## Environment, not Emmy

- `ptxas` is present only inside the Triton package of the virtual environment, and there is no card, so nothing past
  Kernel IR was built or run in this session.
- Large files on Hugging Face come from a second host that the first network policy did not allow.
- A compile to CUDA kernels on this machine can hit the shared memory limit and take other processes down with it.
