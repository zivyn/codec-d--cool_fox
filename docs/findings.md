# What was learned on the RX 7900 XTX (2026-11-23 to 2026-11-25)

One PC: i9-12900K (8 fast cores, 8 slow ones, 24 threads), 64 GB, Radeon RX 7900 XTX
24 GB, Windows 11, 1440p, Series X profile. Figures are of diagnostics builds with a
screenshot a second. Scenes are not the same from run to run, so read differences
under about 5 % as nothing. What a switch does is in the comment where it is read.

## Where a frame goes

Median of whole runs, same part of the prologue: 280 ms, then 124, 103, 75, now 46-65.
On the water (first boat mission) 46-53 ms.

The title needs 33 ms. Of a 55 ms frame on the water:

- **The thread that prepares submissions: 48 ms.** It is the wall. Steps of the lists
  18 (refreshes of host copies 10), steps done on the card 7, waiting for descriptor
  records 6, asking the write watch 5, copies in the card's memory 4, the title's bytes
  under shader writes 4.
- **The card: about 41 ms busy**, the next wall.
- **List calls: 36,000 a frame, 230 ms of work** spread over eight threads. In a street
  chase 67,000 calls and 430 ms.
- Descriptor records copied as plain bytes: 400,000 slots looked at, 40,000 mirrored a
  frame, most of them empty.
- Landing what shaders wrote: 16 MB a frame put as dwords, on a thread of its own.

## The one idea behind most of it

On the console the CPU and the graphics processor share memory. Here they do not, so
everything one writes and the other reads must be noticed and moved. Every large cost
is one of four: **noticing** writes of the title (write watch, guards), **noticing**
writes of shaders (hashes on the card, compares on the CPU), **moving** them, and
**waiting** until an order is safe. Gains came from making each of them narrower
(dwords, not pages), wider (threads, AVX2) or later (on the card, behind the frame),
in that order of size:

| What | Frame before | after |
|---|---|---|
| Descriptor records of draws' tables left to the draws | 280 ms | about 124 |
| Our hash passes over card copies, 64 threads a piece | card 79 ms | 66 |
| Preparing on a thread of its own, refreshes and records spread | 103 | 75 |
| List calls written down and translated by eight threads (`VICTORY_THIN`) | 75 | 68 |
| Submissions joined, card steps, textures sent ahead | 68 | about 63 |
| Title bytes under shader writes compared with AVX2 on six threads | 14 ms of it | 4-7 |
| Stores into guarded memory looked at first, fewer guards reset | 69 ms of threads' time | about 6 |

(Each figure is from the run in which it was measured; they overlap and do not add up.)

## Faults found, and what they were

- **Boats sank, the sea plane went under.** The ocean's height and displacement maps are
  textures that compute passes write and the title's physics sample on the CPU. They were
  never brought back to title memory. Fixed by Geckomacabre's read-back as merged in
  fxceless/victory-fork f5c03f3b; on by default here (`VICTORY_TEXTURE_BACK=0`: off).
  With it the boat stays up through a whole run; without it sank in every one.
- **The upscaler's clears of its own surfaces were not done.** The console's list has
  `ClearUnorderedAccessViewUint` and `...Float` at 0x1a8 and 0x1b0; the title's upscaler library calls
  the first, and every run logged "method not implemented" for that slot with nothing done. They are
  now made on the host through a slot of the bound view heap and a CPU-only copy of the view (textures
  and raw or typed buffers; structured buffers and views that are not unordered access are left out, as
  the host refuses them). `VICTORY_CLEAR_UAV=0`: off. Not yet compared in the game.
- **One of the water's read-backs failed in every run** (`could not be tiled e=Unsupported`): the
  tiler had no addressing for the pipe and bank XOR swizzle modes (`_X`, `_T`), which render
  targets and depth buffers use. They are in now (`victory-formats`, from addrlib's RB+ patterns;
  the pipes and packers of a Series X are an estimate, `VICTORY_TILE_GPU=8,4` tries others) and
  the warning names the mode, size and format of the texture.
  The log prints the pipe and packer pair in use at startup ("XOR swizzle modes are laid out for ...");
  `VICTORY_XOR_UPLOAD=0` and `VICTORY_XOR_READBACK=0` each leave the XOR modes out of the uploads / of the
  read-backs, so the water can be compared with and without the guessed pair.
- **A device loss about every 16 minutes**: a page fault inside a texture made in the same
  tenth of a second. A slot showed it before its upload had run.
  `VICTORY_SHOW_AFTER=1`; none in the sessions since (likely fixed, not proven).
- **A rare lost write** (6 of 200 runs of a stress test): a view was mapped between our
  look at its guards and our lock, and views were opened one after another. None in 603
  runs after.
- **Blocky patches**: indirect dispatches cut at 65,535 groups.
- **Square holes and dashed edges in shadows**: pixel shaders that read their quad's
  neighbours with wave reads; on AMD helper lanes take no part in them.
- **Cube reflections too blurred, wrong materials**: DXIL's `Log` is base 2, and
  normalized buffer codes were one step off.
- **Every ray missed**: the dispatch flag that says counts are threads, not groups.
- **The view heap is 1,000,000 views on NVIDIA, the title's has 1,245,184** (RTX 4060, resource binding tier 3: the
  driver takes no heap above 1,000,000, whatever the tier says; the host asks for a heap of each size from 4 M down
  and searches between 1,000,000 and 1.5 M, `host view heaps hold ...`). The title's slots past the ones the host
  mirrors are its per-frame tables' ring (records copied in as bytes, a block of 4,096 slots a frame): a draw
  whose table reaches past them gets a table made afresh in dynamic slots from the title's records, so what it
  reads is right. A view the title makes there by a call is pinned in the dynamic slot of its index
  (`VICTORY_TITLE_TAIL=0`: not). What is not covered: a shader that picks a view by an index it computes at or
  past the host's null slot (999,999) reads a null slot; the one `WARN` of a view lost says so. The line
  `title view heap use: ...` counts the highest slot written, the 4,096-slot blocks touched, the records past
  the host's slots by calls and as bytes, and the tables read in place or through snapshots.
  Measured over 15 runs of integ32: 0 records written past the host's slots by a call in every run, 123 of 304
  blocks past them (the per-frame tables' ring), 9.6 to 10.3 % of the tables of non-constant-buffer groups
  made afresh because they reach past (red and orange runs alike); the driver takes 1,000,000 views and not one
  more (tier 3 or not), so no mapping of the title's 1,245,184 slots is direct on it. The line also says the
  ms of all threads spent making those tables (`remake_ms`): the most a block-window mapping of the ring could
  save the draws, since the ring's records are new every frame and would still be mirrored once.
  Priced on integ/validation-35 (two runs of 466 and 517 s: 37,083 and 43,673 ms of all threads, ~8-9 ms a frame,
  ~15 us a table of 7.9 slots, about 2 us a slot): a slot's time is the view made for its record (`make_listed` 2.0 us,
  of which the driver's `Create*View` 1.6 us), which a mapping in place pays too for every new record; what a mapping
  saves is the key (0.1 us), the dynamic search (1.3 us a table) and the copy, about a sixth of it. So the block-window
  mapping was not built; `VICTORY_DYNAMIC_CHUNK` takes the search out for every table made afresh (8,100 a frame) and
  `VICTORY_REMAKE_NAMED` leaves the gaps of the table unmade, both off until the pilot's A/B.
  Over the 129 runs of 2026-11-28/29 that carry the line (76 of them with the title's 1,245,184-slot heap):
  0 records written past the host's slots by a call, pinned 0, the "past the host heap" `WARN` never, the
  tables made afresh 9.46 % of all read. The line now also says the highest slot a CALL wrote (`call_top`,
  `call_room` = slots under the host's last title slot: the margin the title's own views have) and the
  positions of a block (`past_positions`, the lowest listed) the bytes past the host's slots are found at: the
  ring writes five, so a number above five is a view of another kind past the host. The start-up log says what
  the device answers to a heap one view over the limit and to the title's whole heap (`plus_one_refusal`,
  `title_heap_refusal`: "made" or the error code).

## Measured and not worth it

- Unordered early pipelines for everything (AMD's compiler crashed).
- Series S profile, smaller textures, a second drawing queue, `ASYNC_SUBMIT` off.
- Mapping pages on sixteen threads: no more pages mapped, frames longer.
- Scalar buffer loads four dwords a call (`VICTORY_SHADER_OPT=127`): no gain on this card.
- Wave sizes, fused multiply-adds, fast reciprocals, raw picked buffers, leaving out
  barriers: nothing to 0.1 ms each. Exact RDNA float rules (`VICTORY_RDNA_FLOAT`): 0.8 ms.
- Running the console's shader code natively on the card: the Windows driver takes no raw
  code, the two generations differ, and a Vulkan host layer ends at the same compiler. What
  is left to gain from shader code was guessed at under 1 ms.
- An on-screen panel of numbers (`VICTORY_PANEL`): it helps finding where a frame goes but
  costs some, so it is off and F3 shows it.

## What is next

1. The preparing thread: split what one submission does over two threads in a row; ask
   for the next submission while this one is sent; view the card's own buffers where fills
   copy them now.
2. The card: small buffers' copies in its own memory (`VICTORY_CARD_BUFFERS_MIN_KB=64`,
   after fxceless c36971b2; not measured here yet), and the passes that run for nothing
   without rays.
3. Stalls: 270-660 s of a session were full of frames over 200 ms, almost all while new
   pipelines were made. `victory warm`, and a quarter of the workers for the slow ones.
4. Outdoor flicker: suspected to be one bad indirect record that uses up its list's
   budget, so that every later draw of it is empty. The log's frame line counts them;
   `VICTORY_INDIRECT_REST=0` is the experiment.
5. Memory, 40-46 GB private: lists' allocators 9 GB, windows 7, uploads 4
   (`VICTORY_MEMORY_MAP=1` lists it).

## The other repositories, compared

Read up to 2026-11-25: Marvisak/VIctory, fxceless/victory-fork, DexNom/VIctory,
Belobug/VIctory-Belobug-AMD, FQY55kai/ZJOU-VICTORY. What was taken is in the history,
each commit naming its source. In short:

- Marvisak's commits hardly apply any more; nearly all of what they fix is here, often
  another way. Taken: nearest normalized codes, d16 views, shader model flags.
- fxceless: the base. Newest taken: texture read-back, small buffers on the card, hashes
  over a buffer's own bytes.
- DexNom: thread counts of ray dispatches, cube gradients, joined sparse ranges.
- Belobug: pipeline workers for screen passes, the ambient stand-in's idea, pipeline and
  constant buffer bookkeeping (romainhedouin).
- ZJOU: render targets not set again; some shader corrections are being looked at.
