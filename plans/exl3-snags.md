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

### 5. The packed output head is kept for one codebook only

- A head under the plain or the `mcg` codebook falls back to a decoded dense copy. The test model's head is plain.
- Being looked at on this branch: first why the limit is there.

### 6. The head program cannot run on the NumPy backend

- `head_graph` leaves the row count symbolic inside the spelled reshapes, and `specialize_program` does not reach
  them, so `NumpyBackend().run` fails with `'Dim' object cannot be interpreted as an integer`.
- The head's values are therefore checked only on a card. The loader's tests hold the same spelling to the decoded
  weight for a plain linear.

## Fixed on this branch

### 7. A half bit rate was read as the whole rate below it

- The in-graph decode took `K = words // 16`, so a tile of 40 words (2.5 bits) decoded as 2 bits with no error.
- The output head and the stacked expert inputs refused any width that is not a multiple of 16 words.
- All three now read the rate one way and refuse a width that encodes none.

## Environment, not Emmy

- `ptxas` is present only inside the Triton package of the virtual environment, and there is no card, so nothing past
  Kernel IR was built or run in this session.
- Large files on Hugging Face come from a second host that the first network policy did not allow.
