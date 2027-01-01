# Snags and inefficiencies met while bringing EXL3 up to date

A running log. One entry per thing that cost time or blocked work, with what was measured and what state it is in.
It is a working note: drop it, or turn the open entries into issues, before this branch becomes a pull request.

Machine for every number below unless said otherwise: 4 cores, 15 GB, no GPU. Model: `turboderp/Qwen3-0.6B-exl3`,
the 4.0bpw revision (28 layers, hidden 1024, 197 coded linears).

Every check on real EXL3 tensors rests on a quant turboderp publishes, read by range on CPU, against the unquantized
weights of the Qwen base model of the same name:

| What | File | Measured |
| --- | --- | --- |
| No codebook marker | `turboderp/Qwen3-0.6B-exl3` at `4.0bpw` | 3 linears, 4 bits, relative error 0.073 to 0.082 |
| `mcg` codebook | `turboderp/Qwen3.5-35B-A3B-exl3` at `2.54bpw` | 4 linears, 4 bits, 0.072 to 0.075 |
| Half rates | `turboderp/Qwen3.8-27B-exl3` at `SCP_2.20bpw` | 1.5 bits 0.435 to 0.440; 2.5 bits 0.212 to 0.230 |
| Qwen4 experts, mixers, tables | `turboderp/Qwen4-35B-A3B-exl3` at `2.65bpw_h4_ng8` | entries 9 to 15 |
| Experts at 3.5 bits | the same, at `3.65bpw_h5_ng8` | 3 experts, 0.098 to 0.103 |

Every linear of the first three rows packs back to its stored words exactly. Reading one with its input signs reversed,
or against another tensor of its shape, gives a relative error of 1.37 or more.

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
- On CPU the spelled logits match the decoded head for all three, on synthetic tensors. From the headers, the real heads
  of `turboderp/Qwen3.5-35B-A3B-exl3` (`mcg`, 6 bits) and `turboderp/Qwen3.8-27B-exl3` (`mul1`, 3 bits) give a head
  program that validates; no real head was decoded. The compiled kernels for the plain and `mcg` codebooks are new and
  unmeasured: run the card test in `tests/serving/generation/test_coded_head.py` before this ships.

### 6. Programs with a symbolic row count cannot run on the NumPy backend

- `head_graph` leaves the row count symbolic inside the spelled reshapes, and `specialize_program` does not reach
  them, so `NumpyBackend().run` fails with `'Dim' object cannot be interpreted as an integer`.
- The symbolic serving twins fail the same way in `IndexMapOp.forward`.
- Checks here spell the program at a static row count instead.

### 9. Expert rates that differ inside one layer are served, but checked on synthetic tensors alone

- Serving stacked all the experts of a layer into one tensor per weight, so every expert of a layer had to share one
  trellis width. Now a layer has one stack per (gate, up, down) rate profile, and each profile runs its own programs.
  No weight is re-encoded or padded. The programs of a layer of one rate are unchanged.
- This check rests on synthetic tensors. Upstream exllamav3 can load such a file, since a linear takes its rate from its
  own shape, but no upstream allocator writes one: both put the routed experts of a layer in one group with one rate.
  Only a recipe written by hand, tensor by tensor, could.
- No turboderp quant has it, by the headers of 14 of its expert files. All 40 layers of
  `turboderp/Qwen4-35B-A3B-exl3` hold 256 experts at one rate, 2.5 bits at `2.65bpw_h4_ng8` and 3.5 bits at
  `3.65bpw_h5_ng8`. The closest is `turboderp/Qwen3-30B-A3B-exl3` at `2.25bpw`: in 32 of its 48 layers every expert
  has gate and up at 2 bits and down at 3, which is one profile.
- Checked on CPU: a synthetic mixed layer matches the decoded weights through both dispatches, and so does a synthetic
  model with a layer of each kind through the fixed slots.
- Layers of one rate were checked with real tensors, experts 0, 143 and 1 of layer 3: the routed program, the slot
  program and the slot program that sums its picks are within 9.2e-4 (relative) of the decoded experts at 2.5 bits and
  8.3e-4 at 3.5 bits. Another expert's weights give 1.28 or more.
- Not checked: anything on a card, the lending of a short stack to a slot program and the whole-step capture among it.
- Decode cost is open: the fixed-slot tier runs one program per profile of the layer, each on all the picks. The routed
  path runs only the experts a row picked, but cannot be captured. A first boot compiles a program set per profile.
- Such a layer pages its experts under `EMMY_GEN_EXPERTS_GPU`: each profile pages its own stack, with the slots of a
  token's picks, and what the budget has left holds the layer's first experts. Checked on CPU, through the runner's own
  placement code with host memory in place of the card's: both dispatches match the decoded weights. Not checked: the
  pinned memory, the paging program and the capture, which need a card.
- The cost of paging it: the slots are per profile, so at `k` picks a token a layer of 12 profiles takes `12 * k`. A
  budget below that is exceeded, and a profile with fewer experts than `k` holds slots it cannot fill.
- Found on the way, and not particular to these layers: under an expert budget a checkpoint whose router stores a
  correction bias (seen on a synthetic GLM one) failed as its experts were placed. The read of one layer's experts
  reported the bias as missing, because a local variable of the loader hid its `trunk` argument. Fixed.
- Native generation runs no EXL3 routed experts at any rate. It refused a layer of one rate by name and failed with a
  `KeyError` on a mixed one; both now get the same refusal.
- On Qwen4 a layer of one rate runs the slot program that sums its own picks. A rate profile holds only some of the
  picks, so it runs the form that returns their partials, in a shape group of its own.
- That partials program has a serving twin per profile of a mixed layer (`expert-slots-partials@b2-2-3`), and the
  summed twin is left to the profiles some layer holds throughout. On CPU each expert twin equals the program the runner
  compiles. Not checked: a record run and a boot that reads its rows.

### 12a. The packed EXL3 head had no serving twin

- A golden records twins, and the head program was not one, so a golden could not cover the packed head, and a boot
  under `--strict-evidence` should have stopped there. Read from the code, not run.
- The allocation file lists the head, so it is now the twin `head-sym`, as the NVFP4 head is. On CPU it equals the
  program the plugin compiles under each codebook and at a half rate. Not checked: a record run and a strict boot.
- Open: a static-only serving config names no any-width row, so a golden traced for one still holds no row for the head
  or for the fixed-slot expert program. Nothing in the repository serves EXL3 that way.
- No log line says the packed head or the stored embedding is in use; the sign is that `decoded the lm_head` is
  absent.

### 12b. No card test covers a half rate

- `test_exl3_checkpoint_e2e_cuda` is always skipped, and the card tests for the head and the stacked experts run at
  whole rates.

### 12. The repository already skips a test over the slow pick for coded experts

- `test_laguna_coded_expert_inputs_are_spelled_per_allocation_profile` is skipped with `global greedy ranking still
  traverses the full coded-expert schedule space`. It is the cost of entry 1, seen on the expert program.

### 15. What the 1Cat fork runs of a hyper-connection model was stored in codes it cannot read

- In serving, the fork's modules run this architecture's attention, Gated DeltaNet and n-gram layer.
  `turboderp/Qwen4-35B-A3B-exl3` stores 140 of their projections and the n-gram table as EXL3 codes. The load stopped
  at the first one: `attention checkpoint key ... maps to 'qkv_proj.trellis', which is not a parameter of the fork's
  attention sublayer`.
- Two more gaps sat beside it. The token embedding is coded too, in a row format of its own that nothing in Emmy read:
  it stayed without values and the runner failed on it. And the n-gram table sits in `ngram_embedding.safetensors`,
  which the checkpoint's index does not list, so vLLM never streams it.
- Now the projections and the token embedding are decoded to values at load. The n-gram table stays in its codes in
  pinned host memory, and a lookup decodes the rows it reads on the device, in place of the fork's own table.
- Checked on CPU against `Qwen/Qwen4-35B-A3B`, at `2.65bpw_h4_ng8`: eight mixer projections (6 bits, relative error
  0.019 to 0.021), 900 embedding rows (6 bits, 0.017) and 2000 n-gram rows (8 bits, 0.0043 to 0.0050). Against rows or
  outputs shifted by one the cosine falls from 0.999 to 0.23 or less.
- The n-gram rows equal exllamav3's own codec bit for bit, the embedding rows to one fp16 rounding.
- Every mixer name in the file's index lands on a parameter name of the fork's modules: 140 decoded linears, 280 of 280
  parameters. Without one of the linears the load stops.
- The coded table's lookup equals the decoded rows bit for bit on 4000 real rows, 250 under each hash head, on one rank
  and on two. They were read by range and written to a small file with the real biases. With its shards swapped or its
  biases reversed it does not. Inside the fork's own n-gram module the lookup was run on synthetic codes.
- The file keeps the table's hash constants under the table's name and leaves out the copies the unquantized model
  stores beside it, so the fork uses the ones it computes. They equal the file's.
- Not checked: a boot, and the lookup on a card (its time, its replay from a captured graph, tensor parallelism). It
  needs the fork's compiled build, a card and the full weights.
- The table takes 19.4 GiB of host memory across the ranks, where values took 38 GiB on the device. The
  fork's refusal of a table that is not FP8 on a card older than Ampere no longer applies to it.
- The release name no longer stops the config (entry 11). Checked on CPU with the model's real `config.json`: stock
  vLLM 0.23 builds its model config, also with the fork's own `qwen4_exp` config class put in its registry. Not checked:
  the fork's compiled build.
- Open: the multi-token-prediction head. It is coded too (attention and shared expert at 6 bits, its two input
  projections at 4, 256 experts at 2) and is not in the allocation file, so it has no twins. Emmy serves only the
  Qwen3.5 heads; this one runs as the fork's own draft model, whose loader reads no EXL3. Serving without speculative
  decoding does not read it.
- `emmy compile` of the whole model still refuses a coded embedding.

### 16. The twins leave the coded shared expert of Qwen4 dense

- `turboderp/Qwen4-35B-A3B-exl3` codes the shared expert of every layer at 6 bits. Serving spells it in the `post`
  program (3 linears, 100 graph nodes to 570). The twins `post1`, `post4` and `post-sym` keep their dense form and no
  error is raised, so a golden filled from them misses the `post` kernels serving runs.
- The cause is the match of a traced name to the allocation file. It reads `.shared_expert.` as `.shared_experts.`, but
  the name traced on this seam starts at `shared_expert.`, with no dot before it, so nothing matches.
- With the name matched, in process only, the `post1` twin validates and its shared expert output is within 8.8e-4
  (relative) of the decoded weights on real tensors of layer 3. With one weight reversed it is 1.4 off.
- Fixed: the traced name is matched with its leading dot, and the `post` twin equals the program serving spells.

### 17. Trunk twins of different rates still share a name

- Entry 13 gave each expert profile a name of its own. The trunk twins still take theirs from the sorted set of rates,
  so two layers that spend the same rates on different linears are one name, and the later one replaces the earlier.
- On `turboderp/Qwen3.8-27B-exl3` at `SCP_2.20bpw` the 48 Gated DeltaNet layers have 21 distinct profiles and keep 9
  twins; the attention layers' `post` has 13 and keeps 8. Nothing is reported.
- Fixed: a trunk twin is named by its one rate, or by each linear's rate in program order. The file above keeps 21
  of 21 and 13 of 13.

### 18. A coded vision tower and a coded multi-token-prediction head are not read

- `turboderp/Qwen3.8-27B-exl3` codes 164 linears of its vision tower at 6 bits. Loading the tower's programs stops with
  `the checkpoint stores no model.visual.blocks.0.attn.proj.weight (of 83 vision tower tensors)`, so images are not
  served. The Qwen4 file codes its tower the same way.
- Its multi-token-prediction head is coded at 2 bits. Its first projection is read as a plain weight, so serving with
  that head stops with `KeyError: 'mtp.fc.weight'`.
- Both are missing from the allocation file. Both errors come from Emmy's own reads run over the file's headers, not
  from a boot. Text serving without speculative decoding reads neither.

## Fixed on this branch

### 7. A half bit rate was read as the whole rate below it

- The in-graph decode took `K = words // 16`, so a tile of 40 words (2.5 bits) decoded as 2 bits with no error.
- The output head and the stacked expert inputs refused any width that is not a multiple of 16 words.
- All three now read the rate one way and refuse a width that encodes none.
- On `turboderp/Qwen3.8-27B-exl3` at `SCP_2.20bpw`, two linears at 1.5 bits are within 0.435 and 0.440 (relative) of the
  unquantized weights, and five at 2.5 bits within 0.212 to 0.230.

### 8. Under a config that ties head and embedding, serving swapped the stored embedding for the decoded head

- `turboderp/Qwen3-0.6B-exl3` sets `tie_word_embeddings` but stores a plain f16 embedding and a separate coded head.
- Serving refused the packed head for a tied config, decoded the head, then handed that decoded head to the runner as
  the embedding table in place of the stored one. On CPU the two tables differ by 2.1 % and the logits move by 1.3 %.
- Now the file decides: a stored coded head is the head, packed, and the runner keeps the embedding it loaded.
- The loading tests for this need vLLM, which `make setup` does not install, so they are skipped in a default
  environment. They were run here in a separate environment with vLLM 0.23.

### 10. An EXL3 checkpoint could not take the hyper-connection seam

- `build_moe_split_wrapper` refused every EXL3 checkpoint of that architecture, also where the seam's own weights are
  stored dense, and the EXL3 form of the expert module had no `slots_sum`.
- The seam's `pre` and `post` do not depend on how the experts are stored, so the EXL3 form now takes them, and it has
  `slots_sum`. DeepSeek V4 is still refused: its experts clamp, and the EXL3 form has no clamp.
- On the config and allocation file of `turboderp/Qwen4-35B-A3B-exl3` at `2.65bpw_h4_ng8`, 12 twins are built and
  validate. On CPU the summed slot program over real experts of layer 3 is within 9.2e-4 (relative) of the decoded ones.
- Not checked: the compiled kernels and a card. That file codes the shared expert, which the twins miss: entry 16.

### 11. A checkpoint named an architecture Transformers does not know

- `turboderp/Qwen4-35B-A3B-exl3` declares `model_type: qwen4_moe`; Transformers 5.19, the pinned version, knows
  `qwen4_exp`.
- They are the same architecture. Transformers' own `qwen4_moe` classes subclass the `qwen4_exp` ones and change only
  config defaults, and exllamav3 1.7.6 says the same. By the file's headers, all 890 trunk tensors outside the
  experts and the two embedding tables (261 coded linears, 629 dense) match the `qwen4_exp` module tree in name and
  shape.
- The config is now read as `qwen4_exp`, with the `qwen4_moe` defaults for what the file leaves out.
- `emmy serve` and vLLM itself failed on the name too: the command left out the overrides an EXL3 model needs, and
  vLLM stopped at the config. The name is now changed in one place, where Transformers reads `config.json`, which Emmy
  and vLLM both go through. The plugin installs it in every vLLM process.
- When the pin moves to a Transformers that knows `qwen4_moe`, the rename does nothing, the config loads under that name
  again and the checks for `qwen4_exp_text` will not match. Nothing stops a boot over it: the release name tests fail
  then, so look at them when moving the pin or the Transformers of a serving image.

### 13. Two expert profiles could share one twin name

- A twin was named by the sorted set of its rates, so gate and up at 2.5 with down at 3 and gate and up at 3 with
  down at 2.5 were both `b2.5-3`, and the later one silently replaced the earlier.
- The check rests on synthetic profiles, as in entry 9: upstream exllamav3 can load a file whose experts differ inside a
  layer, but no upstream allocator writes one and no turboderp quant has it.
- A profile of two rates on a real file is named as meant: `turboderp/Qwen3-30B-A3B-exl3` at `2.25bpw` gives the expert
  twins `b2` and `b2-2-3`.
- A twin is now named by its one rate, or by the rates in gate, up, down order where they differ. The trunk
  twins are not: entry 17.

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
