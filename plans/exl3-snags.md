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

### 4. Whole-model compile fails on a checkpoint whose config ties the embedding to the head

- `emmy compile <model> --seq-len 16 --ir loop` stops after about 80 s with `coded weight
  'p_model_model_embed_tokens_weight' must have exactly one consumer, found []`.
- The EXL3 file stores the embedding as plain f16 and the head as codes. After the trace, the constant named for the
  embedding carries the head's checkpoint path and has no reader, and the constant named for the head feeds the
  embedding gather.
- Serving is not affected: it builds the layers and the head as separate programs.
- Being fixed on this branch.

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

## Environment, not Emmy

- `ptxas` is present only inside the Triton package of the virtual environment, and there is no card, so nothing past
  Kernel IR was built or run in this session.
- Large files on Hugging Face come from a second host that the first network policy did not allow.
- A compile to CUDA kernels on this machine can hit the shared memory limit and take other processes down with it.
