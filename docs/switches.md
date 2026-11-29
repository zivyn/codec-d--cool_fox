# Switches: every `VICTORY_*` variable, its default and what it is

The census of 2026-11-28: every `VICTORY_*` variable the code reads (547 names, 40 of them only in tests or comments), with the default the code gives it
when it is unset, whether it changes the translation of shaders (and so is in the shader cache key), whether
`VICTORY_AB` can flip it inside one running process, and what it is for. It was made by reading the place where each is
read, on `integ/validation-22` (`b181327a4`), and the few differences of `integ/validation-23` are marked. The defaults in the "What is on" table below are those of `integ/validation-28`, the main candidate; `integ/validation-29` changes none, and `integ/validation-30` changes two (rows `VICTORY_SAMPLER_TABLE` and `VICTORY_DLSS` in the table, both decided by rule 14); `integ/validation-31` changes none of them and adds a log line that is on (`VICTORY_FRAME_STATS`, a line of frame-time percentiles every 5 s, `=0` off; it changes nothing else); `integ/validation-32` turns the fluid mode on by default (rows in the table below; its gate FD-1..3 passed 3 of 3 on the fgdef1 exe (af44850a0, 2026-11-28), but this build has other changes on top (list2 defaults, the ambient gain 1.6, nv6), so **this build needs its own main gate before it goes to main** (tasks\integ32.md)) and five bit-exact speed-ups on (`VICTORY_BUFFER_SNAP`, `VICTORY_PLACED_CACHE`, `VICTORY_PLAN_DENSE`, `VICTORY_KEY_LANES`, `VICTORY_RETIRE_BATCH`, each `=0` off), and adds `VICTORY_TABLE_READY` (off); it also makes `VICTORY_AMBIENT_GAIN` 1.6 (the one default of this build that changes the picture besides the fluid mode's texture room) (the fix for the white-out is the one default that changed after `integ/validation-24`; every switch added from `integ/validation-25` to `-29` is off, except `VICTORY_LAND_AHEAD` of `integ/validation-29`, which is on and bit-exact with the old loop (`=0` restores it); `VICTORY_AMBIENT_GAIN` defaulted to 1, which changed nothing, until `integ/validation-32`, which makes it 1.6, a measured default that brightens the indirect light by the estimate's own feedback: `=1` restores it). The other
documents say more about some of them: [README-fxceless.md](README-fxceless.md) (commands and the debugging table),
[ab-switches.md](ab-switches.md) (the A/B inside one process, and why each live switch may change at any instant).

How to read it:

- **Default** is what the executable does with no variable in its environment. `on (=0 turns off)` is a switch that is on
  unless it is `0`; `off` is one that is only on when asked for (mostly `=1`; some read other values, see the purpose).
  A number is the value used when none is named. The settings of [`defaults.rs`](../crates/victory-gpu/src/defaults.rs)
  (relay, card steps, thin lists, joined parts, upload ahead, the ambient light and the rest, 19 in all) are on by default
  with the value listed there.
- **Rule of this fork (rule 14): the best measured option is the default; a switch is for comparing.** After a comparison
  (in the process by `VICTORY_AB`, or in pairs of runs) the winner becomes the default in the next integration and the
  loser is removed or stays off with a note. A switch that is new and not measured is off.
- **Cache key**: a switch that changes the translated shader is part of the key of the shader cache
  (`crates/victory-gpu/src/shader_cache.rs`), so a cache made with one value is never served for another. They cannot flip
  inside a process; they are compared between processes.
- **A/B live**: the switches `VICTORY_AB=<s>,<switch>` can flip while the title runs (diagnostics build,
  `victory-diag.exe`). The release build reads them once, from the environment.
- `diag` marks a variable that does something only in the diagnostics build.

## What is on and what is off, and why (decisions of 2026-11-28)

**On by default** (each was measured or needed for a correct picture, on the 8 GB RTX 4060 test PC unless said otherwise):

| switch | default | evidence |
|---|---|---|
| `VICTORY_ACTIVATE_RAYS` | on (`=0` leaves the pass out) | With it (and the hit shading below, in the runs that had both) the poster in the cell is the console's pale score in every run, and purple with both off (on the cloud GPU the same in the 3 runs with them and the 3 without). It does not stop the white-out (see the README). The chain it turns on costs about 7 to 10 ms a frame. |
| `VICTORY_RT_RESOLVE` | **follows `VICTORY_BVH_BUILDER`: off while the builder is off (integ/validation-36, perf/cold3), on with it; `=1` keeps the programs without the builder (A/B), `=0` is the default said aloud** | CHANGES COLD AND WARM START, not measured on the game (rows COLD3-* of tasks/cold3.md, RC-W of tasks/rtcost1.md): without structures every ray misses and the ~1,000 `CS_RaytracingResolve` programs find no hit to shade (the ISA of their store, 0.45 us a command), so a dispatch of one writes nothing; they were on by default from integ17 to integ35 and are 13 to 15 minutes of a cold start (84 % of the 972 s frame of the cold run I18) and 9,900 of the 11,122 process-seconds of a warm. Left out: no host pipeline, the dispatch is dropped before it is recorded, `victory warm` has nothing to make for them. Expected: cold start about 21 -> 5 to 8 minutes, `victory warm --now --compute` 17 minutes -> 2.5 to 4, the lane 2 to 4 ms less. The poster needs only `VICTORY_ACTIVATE_RAYS` (rtcost1.md). |
| `VICTORY_KEEP_LOOP_SKIPS`, `VICTORY_HALF_EXIT` | on (`=0` off), in the cache key by value | In-process comparison on the RTX: the loop cut of the defragmentation pass 7.78 ms -> under 0.5 ms, an alias copy 19.1 -> 1.9 ms, all GPU commands 166.7 -> 140.2 ms (instrumented), no error and the same picture. That gain needs the wave-wide form of the kept skips, which is off (below): with the defaults alone no program leaves the exact form it had without them. |
| the seven of the submit thread's lane: `VICTORY_LEAN_STEPS`, `CLOSED_IDLE`, `LAND_ASIDE`, `LEAN_CARD`, `SNAP_ASIDE`, `ASK_ASIDE`, `ASK_MERGE` | on (`=0` off) | All seven against none in one process, two processes: -4.11 +-0.85 and -3.79 +-0.92 ms a frame (95 % interval), a win in 2 of 2; no stale copy in 211 checked lines (`VICTORY_KEEP_CHECK`). Less than the sum of the estimates: the CPU is saturated, so moving work to threads costs CPU. |
| `VICTORY_SAMPLER_TABLE` | **on** (integ/validation-30; `=0` restores the static samplers) | The static samplers of the title's pipelines become one-descriptor tables of a 64-slot region of the sampler heap, so the pipeline library keeps those pipelines again (the white-out fix of integ/validation-28 had every start compile 1,250 to 1,400 of them). ST-w (fresh warm of 2,682 pipelines, 907 s, 2,680 of 2,680 in the library, 0 table refusals), ST-1 and ST-2 (two processes loading from the full library): clean pictures 5 of 5 and 5 of 5 (white under 0.4 %, luma 68.6 to 71.1, brown hair), 0 refusals, 0 removals, `made` 95 to 134 (ST-1) and 13 (ST-2) against about 1,300, about 207 s to the world against 300 to 330 s. The library names of these pipelines carry `sampler-table-v1`, so entries of older builds are never served. Needs a library made with it: warm it again (`victory warm`), a library of integ/validation-28 or -29 only misses these pipelines and makes them in the process. The translation does not change (shader cache unchanged). |
| `VICTORY_DLSS` (automatic) | **on** on an NVIDIA adapter of the Series S profile when NVIDIA's four files are in place (integ/validation-30, feat/nv4-dlss-default; `=0` off, `=1` forces) | Super Resolution does the title's upscaling (ms/frame and copy-back in NV4-D1 of tasks/nv4.md). Without the files, or on AMD or Intel, nothing changes and the log says why. Frame generation stays off (`VICTORY_FRAMEGEN=1`; its video-memory budget is `VICTORY_FRAMEGEN_BUDGET`). The files are searched in `VICTORY_STREAMLINE_DIR`, `VICTORY_HOME`, `victory-home` beside the cache and beside the program, never on C:. |
| the fluid mode (`VICTORY_FRAMEGEN` unset; feat/fgdef1) | **on** when Super Resolution is on by the automatic choice, NVIDIA's frame generation files are in place, the card's memory budget is at least 6,500 MB and Streamline says the GPU runs frame generation (RTX 40 and later); `VICTORY_FRAMEGEN=0` turns the whole mode off | On the RTX 4060: 11.4 fps rendered, 22.8 displayed, 2.00 frames shown for each one rendered in every on phase, no rendered-ms cost, peak 6.8 to 7.0 GB of a 7.2 GB budget, 0 out-of-VRAM answers (tasks nv3, nv5). The mode sets, as defaults for the run only, `VICTORY_POOL_COMPACT=1`, `VICTORY_BETWEEN_FIT=1`, `VICTORY_TEXTURE_ROOM_PERCENT=80` and (automatic) the frame generation budget, each with its own `=0`; Ctrl+Shift+F5 toggles frame generation. The main-gate rows are in tasks/fgdef1.md. |
| `VICTORY_FRAME_BUDGET` (`VICTORY_FRAME_BUDGET_MS`, 5000) | **on** (integ/validation-34, fix/wdog2; `=0` off) | CHANGES BEHAVIOUR, not measured on the game: a title frame waits for host pipelines for 5 s in all (every thread and kind together), then a draw or dispatch whose pipeline is not made is dropped and its pipeline stays queued for the next frame. Meant to end the title's watchdog kills on cold caches (one frame of 972 s in the cold run COLD2-B). A one-shot dispatch dropped by the window is lost: if a `frame proceeded without pipeline ... kind=dispatch` line matches a missing image detail, raise the milliseconds or turn the switch off. Tests in CI only (synthetic slow compiles); the pilot rows are WDOG2-C and WDOG2-R1 of tasks/wdog2.md. |
| `VICTORY_ROOM_BOUND` (`VICTORY_ROOM_WAIT_MS`, 500; `VICTORY_SYNC_WAIT_MS`, 2000) | **on** (fix/hang1-vram; `=0` the unbounded waits as before) | CHANGES BEHAVIOUR, not measured on the game: the waits a title thread makes for room or for our own threads end in a degraded answer instead of never (G35-2: the card at its budget, the title's frame frozen 30 s, ended by its own watchdog). New card memory is made resident with `EnqueueMakeResident` and a bounded wait (500 ms), and the round trip through the mapping queue is bounded the same way: past it the memory is not made (a title buffer has no copy, a texture block is not made, the answers a failed allocation already has). The lane's line (a present, room for a submission, a drain before a synchronous submission) and the waits for landings end after 2 s and the thread goes on. A wait that ran out opens a breaker for the site: the next ones are refused at once for a while and one probe (a quarter of the bound) finds out whether the cause is gone. One WARN line a second per site with the counts (`... waits ran out ... were refused at once`). The pilot rows are in tasks/hang1-vram.md.
| `VICTORY_ROOM_GOVERN` (fix/vram2) | **on** (`=0` off) | Changes nothing while the card has room: it acts only after a wait for new card memory ran out (the bound above) or a `MakeResident` took 300 ms or more, and only while the card's use is at 90 % of its budget or more (a slow call with room on the card is the PC's memory, not the card's, and is only counted). Then the budget the layer counts against is lowered by a step (3 %, 128 MB at least, once a second, 25 % at most; given back after 20 s without trouble, 128 MB every 5 s), and everything that decides by that number degrades by the rules it already had: new textures get the tail of their levels (the tail zone moves with the budget, so blurred, not black), the least recently used host copies of textures go at once, card copies of title buffers are not made (the buffer is read from its copy in the PC's memory over the bus), wholly free heaps of tiles and empty blocks go back, no new heap of tiles is made past the lowered budget, the heaps of tiles are asked to be moved first by the system (`SetResidencyPriority`), and a budget notification that shows room coming back closes the breakers of the waits at once. `VICTORY_VRAM_CLAMP_MB` and `VICTORY_VRAM_HOG_MB` starve the card on purpose. Pilot rows: tasks/vram2-room.md. |
| `VICTORY_TEXTURE_TAIL_MB` (1024; `=0` the old 128 MB step) | **on** (integ/validation-34, fix/texres1) | CHANGES PICTURE, not measured on the game: the fluid mode's dark state was textures with no level on the card (the texture room line 80 % of the budget, the card past it by 100-400 MB: cap 0, no tile, black). A texture short of room now keeps the packed tail of its chain (a blurred mip) until the card stands 1024 MB past the line (at most 97 % of the budget), and the larger levels come when room returns. Pilot rows TR-1..TR-4 of tasks/texres1.md; `VICTORY_ROOM_ENTRY_PERCENT` (off) is TR-3. |
| `VICTORY_CLEAR_UAV` | on (`=0` off) | `ClearUnorderedAccessViewUint` and `...Float`, which the upscaler uses, were "not implemented" in 186 of 212 runs. A correctness fix. It did not remove the white-out (a run with it on and one with it off both whited out). |
| the pipeline library keeps no pipeline with static samplers (`VICTORY_LIBRARY_STATIC_SAMPLERS=1` restores the old behaviour) | **on** (integ/validation-28) | The cause of the white-out, the red spot on the hair and the orange hair. The NVIDIA driver bakes the place of each static sampler in its own table into a stored pipeline, and the table differs between processes, so a pipeline stored by one process (`victory warm` seeds about 1,000) and loaded by the game sampled through the wrong samplers. On one build and one cache copy: old behaviour white (red bloom at 60 s, 36 to 39 % white from 130 s), fix clean in 5 of 5 pictures out to 300 s with brown hair; runs with an empty library or the library file removed clean in 15 of 15 pictures; the cache with its library whited out in 3 of 3 runs of the build before. Cost: those pipelines (about 1,300 of 2,100, 62 % of the compute and 70 % of the pixel shaders have static samplers) are compiled at every start, about 110 to 130 s of CPU-time spread over the workers; `VICTORY_SAMPLER_TABLE=1` (off until measured) removes the cost by making the static samplers sampler-heap tables. |
| `VICTORY_TITLE_TAIL` | on (`=0` off) | A view the title makes at a slot past the host's title slots is kept in a dynamic slot of the same index. The limit of 1,000,000 views is the driver's; the old warning that views past it read null was a misreading (no view was created past the limit), and is an info line now. |
| `VICTORY_XOR_UPLOAD` (and `VICTORY_XOR_READBACK`, integ/validation-23) | on (`=0` off) | Textures in the XOR tile modes (the water read-back among them) are uploaded and read back through the layout tables; the pipe and packer counts of the console are an estimate (the log prints the pair in use). Tested on the software adapter for 8 modes; the refusal "XOR mode not uploaded" did not appear in 885 runs of the prologue, so it matters later in the game. |

**Off by default**:

| switch | default | why |
|---|---|---|
| `VICTORY_BAKE_ROOM_PERCENT` (0; 97 is the red1 line) | **off** (integ/validation-35b; fix/red1 kept for the A/B) | Was on at 97 in integ/validation-35 and is now 0. REG1 proved that 97 lets the card run past its VRAM budget (7.2 to 7.8 GB of 7,189 MB, 2,619 Streamline "out of VRAM (39)" warnings against 0, the frame generation inputs failing, p99 +38 %), and the TR-1a/1b runs proved that fix/texres1 alone cures the red jumpsuit, so the switch is not needed (rule 14: the best measured option is the default). With a value (50 to 97) the pass ahead of a decoration bake (poster, tint and tattoo draws that keep what they drew) has a texture-room line of that share of the budget when above `VICTORY_TEXTURE_ROOM_PERCENT`; it changes the picture and the card's use. fix/reg1 (a gross cap for the bake pass) was not merged. |
| `VICTORY_KEPT_SKIPS_WIDE` | **on (safe classes) in the code of integ/validation-22, off in integ/validation-23** (`=1` the safe classes, `=all` every class) | Reverted after load-time device removals: with the wave-wide form of the kept skips on (116 programs in the form) the title lost the card while loading in 2 of about 4 starts, against none in about 7 starts of the same builds with it off. An audit found a group barrier behind a divergent branch in 91 of the 116 programs; whether that hangs NVIDIA is not proven. Cost of leaving it off: the defragmentation pass keeps its loop (7.8 ms) until a subset proven safe is found. It is in the cache key. |
| `VICTORY_LOCAL_EXIT` | off (`=1`, `=2`) | After its fix the RTX test passes (64 of 64 lanes store, 40 of 64 before), but the hair arms with it on were no different from those with it off: it does not fix the blocky hair. `=2` is too broad (it includes a particle program class that took the card down once). |
| `VICTORY_F16_NEAREST` (`=2`), `VICTORY_F32_FTZ`, `VICTORY_NAN_SAFE` | **`F16_NEAREST` 2 and `F32_FTZ` on since integ/validation-24 (2026-11-28; `=0` turns each off)**, `NAN_SAFE` off | Console-matching precision, kept; **not the white-out cure** (the cause was the pipeline library, next row). The RTX tests found the compare and min/max instructions of NaN and infinity exact on the card (0 of 144 differ); the one difference is `v_cvt_f16_f32`, which the card truncates where the console rounds to nearest (24 of 144 cases, one step), and the console flushes 32-bit denormals. `=1` fixes the convert, `=2` also the mixed and packed 16-bit ops. They were made the default at integ/validation-24 because 2 of 2 processes with them were clean, but later the white-out came back with them on in 3 of 5 processes (and was seen in 14 of 14 with them off on the same day; Fisher p about 0.06, at most a small part). On the card level 2 takes the f16 rounding from 4 of 11 cases wrong to 0, and FTZ alone changes nothing measurable. |
| `VICTORY_COLD_START` (the group: `VICTORY_PIPELINE_AHEAD`, `VICTORY_PIPELINE_WIDE` automatic, `VICTORY_RESOLVE_ASYNC`, `VICTORY_PIPELINE_NOW_FIRST` on; `=0` turns the group off, each has its own `=0`/`=1`) | **on** (integ/validation-36, perf/cold3) | CHANGES THE COLD START ONLY, not measured on the game (rows COLD3-* of tasks/cold3.md). While the process compiles more than it loads (made x 8 + 8 > loaded: an empty cache, a new driver) a bind asks for its pipeline at once (no chain of one worker: a list's pipelines are all queued before the first is waited for), the extra workers (4 of 12 processors) make pipelines whenever more are queued than the general ones can take, what the frame on screen asked for goes before older requests, and a log line, the window's caption and the panel say how far it is (`compiling the game's shaders: 412 of 1130 pipelines ready, 180 a minute, about 4 min left`). A start that loads from the library (made x 8 + 8 <= loaded after eight loads) behaves as before. The frame's wait budget is untouched. The ray-tracing resolves, when `VICTORY_RT_RESOLVE=1` makes them, are dropped while their pipeline is made, never waited for. `victory warm` leaves them out when a run would (and `--skip-resolves` always). |
| experiments | off | `ONE_PASS`, `PAGE_REFRESH`, `PRECISE_*`, `JOIN_WAITS`, `INDIRECT_FOLD`, `FOLD_VIEWS` with `VIEW_INDEX`, `STAGE_A*`, `SEND_COPYQ`, `QUIET_COMPARE`, `ASYNC_COMPUTE` (`=2` is a second compute queue), `LANE_CORE`, `LANE_HIGH`, `LIST_NICE`, `WAIT_NICE` (live in the A/B since cpu3), `VIEW_AT_CACHE`, `KEEP_FAST`, `LIST_LIFETIMES` (perf/keepref1; process pairs), `STATE_FILTER` (live since cpu3), `OPUS_PITCH`, `BVH_BUILDER` with `BVH_SIZES`, `R11G11B10_AS_F16`, `PRECOMPILED`: new or not yet measured (rule 14). |

## What the older documents and comments said wrong (corrected in this change)

- `ab-switches.md`: `VICTORY_LOCAL_EXIT` was "fails its RTX unit test; being fixed" (it passes since the fix, and is off because it does not fix the hair); the table of switches was cut in two by a paragraph; a control character had replaced `bin\ab-verdict.py`; `VICTORY_ALIAS_FAST` was "not in this branch" (it is, read once, off); 23 switches that `VICTORY_AB` can flip had no row (listed there now).
- `README-fxceless.md` (the 2026-11-25 status, kept as it was written): `VICTORY_LEVELS_ON_DEMAND` is on by default (`defaults.rs`), `VICTORY_PAGE_WRITES` unset reads as `guards` (on), `VICTORY_CARD_ROOM_FOR_BUFFERS` is on unless `=0`, and `VICTORY_MERGE_RACE` no longer exists. Marked in place.
- The README draft for integration 24 (and the row of this table above): it said the white-out was fixed by `VICTORY_F16_NEAREST=2` and `VICTORY_F32_FTZ=1`. It was not: it was seen again with both on, and the cause is the pipeline library's static samplers (fixed in integ/validation-28); the two switches stay on as console-matching precision.
- The README draft for integration 18: it said the ray-tracing pair prevents the white-out (white-outs and red blooms were seen with it on, in 5 of the 10 runs of that family), and that `VICTORY_LOCAL_EXIT` waits for its fix (fixed, and not the cure for the hair).
- `bug-journal.md` named the folder the game was installed in (three times; replaced). One comment in `crates/victory-hle/src/modules/files.rs` still names the game's executable in an example (code, not changed here).
- In the code, comments that still say a switch is off by default while it is on (the code was not changed): `VICTORY_ASK_ASIDE` (host.rs), `ASK_ONCE`, `CARD_AWAKE`, `CARD_ROOM_FOR_BUFFERS`, `CARD_STEPS`, `INDIRECT_WINDOW`, `JOIN_COPIES`, `LATE_WAIT`, `RELAY`, `SNAP_ASIDE`, `TEXTURE_NO_WAIT`, `WIDE_BACK`, `AMBIENT`; and `VICTORY_REFRESH_FRONT`, which is on through the default `VICTORY_JOIN_PARTS=8` though its comment says `=1`. Some of the `=1` switches turn on only for the exact value `1` (`JOIN_COPIES`, `INDIRECT_WINDOW`, `CARD_REHASH_RUNS`, `TEXTURE_NO_WAIT`, `PENDING_FLIGHT`) and `VICTORY_ROOT_SRV_DIRECT` and `VICTORY_STRICT_JOINS` turn on with any value, `0` included.

## Switches that change the translation (the shader cache key)

These are read by the translator (`crates/victory-shader`) or hand it a value, so each is in the key of the translated-shader
cache (`crates/victory-gpu/src/shader_cache.rs`, `build()`), and a build whose translator sources changed starts with a new
cache anyway (the key holds a hash of them). The two that are on by default (`VICTORY_HALF_EXIT`,
`VICTORY_KEEP_LOOP_SKIPS`) are keyed by the value in force, not by the text of the variable, as is
`VICTORY_KEPT_SKIPS_WIDE` in integ/validation-23. `VICTORY_HOST_*`, `VICTORY_RAW_VIEWS` and `VICTORY_VIEW_LIMIT` reach the
translator as the host's facts (`host_settings()`): the translate tools take them from the environment, a run takes them from
the card.


| switch | default | keyed as | purpose |
|---|---|---|---|
| `VICTORY_BINDLESS_BUFFERS` | off | cache key (text) | A program reads the SRV of a descriptor table as raw dwords (`buffer_load_dword*` without an index or format, `s_buffer_load_dword`) through the host's window of its heap slot (copy number, byte, length, in the root SRV `t249`) when the host made one, else through its view; `HostShader::bindless` names the entries only windows read. Needs `VICTORY_BINDLESS_HOST` on the host. |
| `VICTORY_BVH_BOUNDS` | on (=0 turns off) | cache key (text) | Keeps the ray-structure builder's view accesses near their views and ignores impossible header sizes. |
| `VICTORY_BVH_FENCES` | on (=0 turns off) | cache key (text) | Puts the structure builder's buffer atomics between two fences. |
| `VICTORY_BVH_PROBE` | off | cache key (text) | A directory entry that carries `MEMORY_PROBE` (the flag the host puts on the pages whose use it wants to know, `bvhres.rs`) is read as any entry and the page's number is noted in the faults list: a reference bit that loses no access. Needs `VICTORY_BVH_LEAN` and `VICTORY_BVH_PAGING` to be used. |
| `VICTORY_BVH_MISS` | off | cache key (text) | Every ray-tracing node test answers "nothing hit" without reading the node (a box has no child, anything else is the triangle miss), so a walk ends where it began and reads no title memory; never while `VICTORY_BVH_BUILDER=1`. |
| `VICTORY_F16_NEAREST` | **2** (`=0` off, `=1` scalar ops only) since integ/validation-24; off before | cache key (value in force) | Rounds 16-bit float results to nearest, as the console does (2 also covers mixed and packed ops). Console-matching precision, not the white-out cure. |
| `VICTORY_TABLE_OVERLAY` | off | cache key (text) | A program reads a descriptor table it names (SRV/UAV/CBV entries 0-31, no sampler, no dynamic index) at the delta slot plus the entries of a mask before it when the entry is in the mask, else at its own slot: two user-data dwords by table (`USER_TABLE_OVERLAY`), mask 0 reads what it always read. Needs `VICTORY_OVERLAY_HOST` on the host to do anything. |
| `VICTORY_F32_FTZ` | **on** (`=0` off) since integ/validation-24; off before | cache key (value in force) | Asks the driver for the console float mode: 32-bit denormals flushed to zero (shader model 6.2). |
| `VICTORY_FIRSTLANE_OWN` | off | cache key (text) | =1 takes the host wave's own first lane in wave-wide first-lane reads. |
| `VICTORY_FIRST_HALF` | on (=0 turns off) | cache key (text) | Removes first-half interpolants only the second half reads before lowering. |
| `VICTORY_FOLD_VIEWS` | off | cache key (text) | Folds view heap indexing into raw user data in draws and shaders. |
| `VICTORY_FUSE_DISPATCH` | off | cache key (text) | Compute programs translated as members of a run of dispatches (integ/validation-26); with it unset the emitted code is the one of integ/validation-25. |
| `VICTORY_GROUP_SYNC` | 2 (every barrier waits) | cache key (value) | Which group barriers wait for the whole group: 0 none, 1 title's only, 2 all. |
| `VICTORY_HALF_EXIT` | on (=0 turns off) | cache key (value) | Exchanging host waves clear their exchange dword when leaving a loop. |
| `VICTORY_HELPER_OWN` | on (=0 turns off) | cache key (text) | Pixel-shader helper lanes read their own value where the console reads the first lane's. |
| `VICTORY_HOST_LDS_KIB` | off | cache key (value) | Tells the translator the host allows this many KiB of group shared memory (default 32). |
| `VICTORY_HOST_MAX_WAVE` | off | cache key (value) | Translate as for a host whose waves have at most this many lanes (for example 32). |
| `VICTORY_HOST_MESH_OUTPUT_KIB` | off | cache key (value) | Tells the translator mesh shaders may output this many KiB (default 32). |
| `VICTORY_HOST_RDNA` | off | cache key (value) | Translate as for an AMD RDNA host (only the exact value 1 turns it on). |
| `VICTORY_HOST_WAVE` | off | cache key (value) | Same as the host max wave setting: translate for a GPU with waves of at most this many lanes. |
| `VICTORY_KEEP_LOOP_SKIPS` | on (=0 turns off) | cache key (value) | Keeps the early-outs and skips over loops in the translated shader. |
| `VICTORY_KEPT_SKIPS_WIDE` | on, safe classes at integ/validation-22 (=0 off, =all every class); off unless =1 or =all in integ/validation-23 | cache key (text at integ/validation-22, value in force at integ/validation-23) | Takes the kept loop skips in their wave-wide form (with VICTORY_KEEP_LOOP_SKIPS); a hang suspect, off in integ/validation-23. `=audited` (integ/validation-27, fix/defrag1, with the hang guard on): the form is audited as the program has it, then made wide. |
| `VICTORY_KEPT_SKIPS_ONLY` | off | cache key (text) | (integ/validation-27, fix/defrag1) With `VICTORY_KEPT_SKIPS_WIDE=audited`: the comma list of program tags (seven hex digits) the audited kept skips' form is taken for; the others keep the old form. Env only. |
| `VICTORY_LEGACY_ASSUME` | off | cache key (text) | Writes legacy multiplies as the host product where no factor can be infinity or NaN. |
| `VICTORY_LOCAL_EXIT` | off | cache key (text) | Translates console wave64 loops as two host waves of 32 that leave together (=1 screen programs, =2 broader). |
| `VICTORY_KEEP_STALLING_SKIPS` | off | cache key (text) | `=1`: in the forms without skips, a skip over a loop that never ends once no lane is left in it stays a branch (the water's tiled light on 32-lane hosts: tiles with no output). |
| `VICTORY_LDS_FIRST_INIT` | off | cache key (text) | `=1`: a thread group's shared-memory set-up by its first thread (constants under a test of the thread's place) is done whether that thread's lane runs there or not (the water's tiled light on 32-lane hosts). |
| `VICTORY_LOOPS_WAVE` | off | cache key (text) | `=1` (`=2` every compute program): a console wave64 program that needs the host's waves is translated again with the branches that close or leave its loops taken by each host wave together (the water's tile generation on 32-lane hosts). |
| `VICTORY_LOOPS_WAVE_ONLY` | off | cache key (text) | With `VICTORY_LOOPS_WAVE`: only the programs a word of whose container is one of these comma-separated names (for example the water library's) take the loops together. |
| `VICTORY_LOOP_LIMITS` | off | cache key (text) | Table of per-program, per-stage iteration limits for translated loops. |
| `VICTORY_LOOP_NOTES` | off | cache key (text) | Translated loops that hit their iteration limit leave a note in the faults buffer. |
| `VICTORY_LOOP_WHY` | off | cache key (text) | Prints one stderr line per translated loop, saying why it has its limit. |
| `VICTORY_MASK_NUMBERS` | on (=0 turns off) | cache key (text) | In the retry translation of a program refused for a mask read as data, allow mask numbers. |
| `VICTORY_MASK_WHY` | off | translator reads it, does not change the output | Prints why a mask has no value of its own, for finding mask refusals. |
| `VICTORY_NAN_SAFE` | off (0 = no bits) | cache key (text) | Set of bits (decimal or 0x hex) choosing where min/max and compares keep NaN-safe behaviour. |
| `VICTORY_PAIR_CLAMP` | on (=0 turns off) | cache key (text) | Bound the shared-memory access of paired host waves with a clamp. |
| `VICTORY_PAIR_LEAN` | on (=0 turns off) | cache key (text) | Use the cheaper wave-pair meetings instead of two meetings per access. |
| `VICTORY_PAIR_SYNC` | on (=0 turns off) | cache key (text) | Allow wave-pair meeting waits with own counters; off refuses the forms needing them. |
| `VICTORY_PEEK` | off | cache key (text) | Program hash and code offsets whose values are left as notes for debugging. |
| `VICTORY_RAW_VIEWS` | on (=0 turns off) | cache key (value) | Keep a raw twin of every buffer view so shaders picking buffers by computed index can read them. |
| `VICTORY_RDNA_FLOAT` | on, all bits | cache key (value) | Set of bits (decimal or 0x hex) of RDNA float behaviour used when the host is an RDNA card. |
| `VICTORY_SHADER_CENSUS` | off | translator reads it, does not change the output | Appends a line of instruction counts per emitted program to the given file. |
| `VICTORY_SHADER_LOOP_LIMIT` | none (the stages' own limits) | cache key (value) | Forces one iteration limit on every translated loop; decimal or 0x hex, at least 1. |
| `VICTORY_SHADER_OPT` | 63 (every clean-up pass but bit 64) | cache key (value) | Picks which clean-up passes run over translated shader code; 0 none, else a pass bitmask. |
| `VICTORY_SHADER_SOURCE_HASH` | n/a | translator reads it, does not change the output | Compile-time hash of the translator source set by build.rs, embedded with env!. |
| `VICTORY_SHADER_SWITCHES` | n/a | translator reads it, does not change the output | Compile-time list of the VICTORY_ names found in translator source, set by build.rs. |
| `VICTORY_STRICT_JOINS` | off | cache key (text) | Marks joins read through other joins strictly when lowering, instead of the shortcut. |
| `VICTORY_UNIFORM_LOADS` | 0 | cache key (text) | Treats loads at lane-uniform addresses as alike in every lane (1 LDS reads, 2 buffer loads too). |
| `VICTORY_VIEW_INDEX` | off | cache key (text) | Root SRVs are read through the view heap by an index placed in the user data. |
| `VICTORY_VIEW_LIMIT` | n/a (host probes the heap limit) | cache key (value) | Tool parameter: translates as on a host whose view heap has this null slot. |
| `VICTORY_WAVE_DEEP_SKIPS` | on (=0 turns off) | cache key (text) | Wave-wide form that drops skips with scalars followed, so more code runs in every lane. |
| `VICTORY_WAVE_LOCAL` | on (=0 turns off) | cache key (text) | Gives each host wave its own wave for programs not run by every lane; =idiom refuses approximate ones. |
| `VICTORY_WAVE_OWN_BITS` | on (=0 turns off) | cache key (text) | Allows a wave OR where not every lane runs, using each lane's own bits. |
| `VICTORY_WAVE_WHY` | off (any value prints) | translator reads it, does not change the output | Prints to stderr why a program keeps 64-lane waves and why waterfall checks failed. |
| `VICTORY_WAVE_WIDE` | off for most programs, on for two named kernels (=1 forces on, =0 off) | cache key (text) | Translates console waves run as two host waves in the wave-wide form with barriers in branches. |
| `VICTORY_WAVE_WIDE_AUTO` | off (=1 every program, or a comma list of program names) | cache key (text) | Takes the wave-wide form before "without skips, scalars followed" where the forms before it stopped at an exchange of the two host waves that only a deep-only skip keeps from some lane (the cascade-shadow rasters); refused where it puts a translator group barrier in a loop. |
| `VICTORY_WAVE_WIDE_FIRST` | a built-in list of one program | cache key (text) | Comma list of program names that take the wave-wide form before any approximate local form. |

**What the guard test sees and what it does not.** `every_switch_the_translator_reads_is_in_the_cache_key` (in
`shader_cache.rs`, run by `cargo test` in CI) reads every `.rs` file of `crates/victory-shader/src` whose name has no `test`
in it, and fails when a string literal `"VICTORY_..."` is neither in the text of `shader_cache.rs` before its tests nor in
its two hand lists (`NOT_THE_TRANSLATION`, `ELSEWHERE`). On this tree it reports nothing missing: the 45 names the
translator reads are all keyed or listed, and none passes only because the name appears somewhere else in `shader_cache.rs`.
What it cannot see:

- A switch read in another crate that changes what the translator is given. Today these are the host's facts
  (`set_host_max_wave`, `set_host_rdna`, `set_host_lds_bytes`, `set_host_mesh_output_bytes`, `set_raw_views`,
  `set_view_heap_limit`), which `host_settings()` keys by value; a seventh setter added without a slot in `host_settings()`
  would not be noticed.
- The four names in `ELSEWHERE` (`VICTORY_GROUP_SYNC`, `VICTORY_RDNA_FLOAT`, `VICTORY_SHADER_LOOP_LIMIT`,
  `VICTORY_SHADER_OPT`) are trusted by the list alone: the test does not check that `group_sync()`, `shader_opt()`,
  `loop_limit()` and `host_settings()` are still in the key. The twelve of `NOT_THE_TRANSLATION` are trusted the same way
  (a switch put there by mistake is never keyed).
- The two switches keyed by value are paired by `zip` between a name list in `shader_cache.rs` and
  `default_on_switches()`: a third switch added to one list and not the other is silently dropped from the key, and the
  test still passes (the name is in the file).
- Names built at run time, a prefix scan of the environment, and files of the translator crate with `test` in their name.
  There is none of the first two today; the test files read only test variables.
- `victory-shader/build.rs` writes `VICTORY_SHADER_SWITCHES` (every name the crate reads) and `emit::translation_fingerprint()`
  would hash their values, but nothing calls it: the cache uses the hand list and the guard test instead. Using it would make
  the list automatic.
- A switch that changes which programs run but not their translation (`VICTORY_BVH_BUILDER`, `VICTORY_RT_RESOLVE`,
  `VICTORY_ACTIVATE_RAYS`) is correctly not in the key; `victory warm` keeps a signature of what it left out instead.

## Switches `VICTORY_AB` can flip while the title runs

Read through `live_flag!`, `live_value!`, `toggled!` or `ab::pick` (diagnostics build). Name a switch that is on by default
with its off value (`VICTORY_AB=10,VICTORY_LEAN_STEPS=0`). The column "row" says whether [ab-switches.md](ab-switches.md)
has a row that argues why a flip at any instant is safe; where it has none, the argument is in the doc comment where the
switch is read.


| switch | default | row in ab-switches.md | purpose |
|---|---|---|---|
| `VICTORY_ALIAS_BATCH` | off | yes | The other views of a run of blocks the write guards make read-only are guarded by one change of protection for each run of them side by side. |
| `VICTORY_AMBIENT_AIR` | 1.5 | no | The multiple of the air's scattering bound of the stand-in (A: 1.5, B: the value; `=0` leaves the title's own air). |
| `VICTORY_AMBIENT_DIRECTION` | 1.2 | no | The weight of the directional term of the stand-in's estimate (0 leaves the mean alone). |
| `VICTORY_AMBIENT_GAIN` | **1.6** (`=1` is the light of integ/validation-31 and before) | no | Scales the light the indirect-light stand-in puts in (share, floor and constant). Default 1.6 from integ/validation-32: measured by EXPO-A1, EXPO3-C1 (closes about half the gap of walls and posters to the console) and EXPO3-N1 (gate passed: +3 to 5 % in the dayroom, no overshoot, no white). |
| `VICTORY_APU_ASYNC` | off | yes | The title's `XApuEnqueueCommand` queues the command to a thread of ours (`victory-apu`) and returns; the Opus packets are decoded there, in order, and a dequeue that finds no result with commands in the air waits up to `VICTORY_APU_ASYNC_WAIT_US` (300) for one. Off: decoded in the title's call, as before (perf/hle1). |
| `VICTORY_ASK_AHEAD` | off | yes | A thread asks the write watch every few milliseconds about the ranges submissions asked about lately; a submission does not ask again about a range such a run held that was asked after the submission came into the line. |
| `VICTORY_ASK_AHEAD_MS` | 6 | yes | Milliseconds the thread of `VICTORY_ASK_AHEAD` rests between askings (read once). |
| `VICTORY_ASK_ASIDE` | on (=0 turns off) | yes | Offers the write-watch asking to a side thread and joins it where it used to ask. |
| `VICTORY_ASK_CACHE` | off | yes | Lets a thread remember more write-watch answers, including windows outside buffers. |
| `VICTORY_ASK_EARLY` | off | yes | Milliseconds between rounds that ask early about pages the title wrote lately; unset is off. |
| `VICTORY_ASK_GAP_MB` | 8 | yes | Gap in MiB under which ranges of one submission are asked about together. |
| `VICTORY_ASK_MERGE` | on (=0 turns off) | yes | Asks the write watch about all ranges in one sorted pass instead of per range. |
| `VICTORY_ASYNC_COMPUTE` | off | yes | Runs the title's compute lists on a compute queue (stage 1 or 2; 2 needs submit line, relay). |
| `VICTORY_ASYNC_SUBMIT` | on (via VICTORY_THIN default 1) | no | Prepares and sends submissions on a separate thread of ours instead of the title's thread. |
| `VICTORY_BUFFER_SNAP` | on (=0 turns off) | yes | The asks that find a title buffer's copy made already are answered from a flat sorted copy of the table of buffers, with no lock (the walk of the map for the buffer, nearest of 64 first); same copy. |
| `VICTORY_CARD_AWAKE` | on, 1 (`=0` off; named in `VICTORY_AB` it is off in the phases without its bit) | yes | Keeps the card's clocks up between submissions (integ/validation-26: live). |
| `VICTORY_CARD_AWAKE_IDLE` | off | yes | With `VICTORY_AB` only: in the phases with its bit the awake loop is sent only while the card has run everything sent to it (as `VICTORY_CARD_AWAKE=idle`, but flipped inside one process). |
| `VICTORY_CARD_AWAKE_ITERS` | 400000 (about 2 ms a dispatch) | yes | How long one dispatch of the awake loop runs (1 to 40,000,000 iterations): a longer one is sent less often, so the loop costs fewer `ExecuteCommandLists`, signals and waits for the same time on the card (perf/bg1). |
| `VICTORY_CARD_BIG_FIRST` | on (=0 turns off) | no | Big title buffer copies come first: the texture queue keeps room free for them. |
| `VICTORY_CLOSED_IDLE` | on (=0 turns off) | yes | Whether an idle host command list is kept closed instead of open as a reset leaves it. |
| `VICTORY_COPY_BESIDE` | off | no | Copies of title memory put bytes beside the write guards. |
| `VICTORY_DROP_EARLY` | off | yes | Leaves out calls that only feed dispatches the host drops. |
| `VICTORY_DSP_CONVOLVE` | off | no | Computes the audio DSP's mono 1024-frame convolutions (TVs, phone calls, reverb) from the title's own impulse responses; those streams were silence (`VICTORY_DSP_REVERB` stands in only where this does not apply). From VIctory-NVIDIA#77 (Yve), with a faster convolver. |
| `VICTORY_DSP_REVERB` | off | no | Runs convolution audio streams through a stand-in algorithmic reverb. |
| `VICTORY_DSP_REVERB_LEVEL` | 1.0 | no | Output level of the stand-in reverb. |
| `VICTORY_DYNAMIC_CHUNK` | off (0) | yes | A list takes a run of this many dynamic view slots (2 or more, at most 1,024) for several tables it makes afresh and hands them out of it, while the heap has more than an eighth of its dynamic slots free: one search of the heap a run in place of one a table (1.3 us each, 14 ms of all threads a frame). The run is given back with the list. |
| `VICTORY_EPOCH_TARGETED` | off | yes | A note a list keeps of what it brought up to date for a view (the `VICTORY_TABLE_READY` memo, the records of the list's tables, overlay entries, tables found again) holds while no global change moved (the list's reset, a deferred step or copy of title memory) and no texture it depends on changed (its own host copy, the one it aliases): the first use of another texture or a change of its state no longer ends it. Off: any change in the list ends every note, as before. |
| `VICTORY_FAULT_AROUND` | 0 (off) | yes | A write fault opens, with its block, up to n-1 hot blocks beside it (opened by a fault this frame or the last) in one change of protection; 1 only batches the blocks an opening has. |
| `VICTORY_FAULT_SPIN` | 0 (off) | yes | Microseconds a title thread in the write-fault handler looks for a busy guard stripe before it sleeps on it. |
| `VICTORY_FAULT_WAIT` | 0 (off) | yes | Microseconds a title thread in the write-fault handler looks at its block, in place of the busy guard stripe, for another thread to open it (the faults that find the block open were 58 % of the title's time in faults). |
| `VICTORY_FOLD_VIEWS` | off | yes | Folds view heap indexing into raw user data in draws and shaders. |
| `VICTORY_FUSE_RUNS` (needs `VICTORY_FUSE_DISPATCH=1` at translation) | off | yes | The dispatches of one program that follow one another are one table and one dispatch (integ/validation-26). |
| `VICTORY_GPU_RO_SKIP` | off | yes | Pages the title asked for GPU-read-only are left out of the ranges shaders are declared to write (integ/validation-26). |
| `VICTORY_GUARD_HANDOFF` | 0 (off) | yes | Microseconds (at most 5,000) a helper thread that lets go of the guards' stripes between two runs of blocks waits for the threads asleep or spinning on them to take them first, before it takes them again (a mutex is not handed over: the helper would take it again before the waiting title thread is awake). |
| `VICTORY_GUARD_HOT` | off | no | Milliseconds a block that a write fault opened in each of the last 3 frames stays open (counted written at each asking), instead of the 3 ms of `VICTORY_GUARD_REST`: fewer write faults of the title's threads, more compare reads. |
| `VICTORY_GUARD_PIN` | 0 (off) | no | Frames a block that the title writes in each frame and whose page has another view stays open after its last write fault (counted written at each asking, so nothing is missed), while it is asked about at most `VICTORY_GUARD_PIN_NOTES` times a frame (6; over that it is guarded at once and left alone for 30 frames). `VICTORY_GUARD_PIN_ALL=1` pins blocks with no other view too. |
| `VICTORY_GUARD_REST` | on, 3000 (=0 turns off) | no | Microseconds guard takers rest; value must be above 1. |
| `VICTORY_GUARD_SHARDS` | 0 (one lock) | yes | Number of stripes the write guards are divided in, at most STRIPES. |
| `VICTORY_HEAPS_EARLY` | on (=0 turns off) | yes | Asks for a descriptor round ahead of a submission's preparing (on by default since integ41d: LEV41-SCR frame -1.36 +-1.0 ms, lane -3.39). |
| `VICTORY_HEAP_FENCE` | off | yes | The card's queue, not the submitting thread, waits for the heaps' records of a submission sent ahead (a fence the heap-sync thread signals); a round is also asked for as the submission comes into the line. |
| `VICTORY_HEAP_PRIVATE` | off | yes | The placed shader-visible descriptor heaps are made private write-watched memory in place of their views as soon as the title makes them (and again when a run was put back), so the heap-sync rounds learn what the title wrote from the kernel's dirty bit and the title's threads take no write faults on the heap (the runtime half is `VICTORY_WATCH2`'s; refused with `VICTORY_ZEROCOPY` and `VICTORY_INPLACE`). |
| `VICTORY_HEAP_ROUND` | 16 | yes | Passes after which every buffer slot of the view heap is looked at again for no write (1 to 1,024): each pass looks at the written slots and a 1/round of the others; a longer round is less work a pass and leaves a stale view for longer (perf/bg1). |
| `VICTORY_HEAP_SYNC_BACKOFF` | 2 | yes | Doublings of the wait between early sync rounds after quiet rounds. |
| `VICTORY_HEAT` | off | yes | Moves copies of title memory between the PC's memory and the card's at run time by what the lists bind of them (perf/gpu6): a thread looks every `VICTORY_HEAT_EVERY_MS` at the bytes each copy was bound for per frame, makes a copy with a card side of the hottest copies that have none (buffers left out by the cap, windows outside buffers), fills it from title memory ahead in the ranges bound and swaps it into the tables, and gives back cold ones. Only copies no shader is declared to write move. A governor decides every move: the card's use may not pass `VICTORY_HEAT_LINE` percent of the layer's budget (the system's less what DLSS and frame generation keep) less `VICTORY_HEAT_MARGIN_MB`, the textures keep `VICTORY_HEAT_TEX_KEEP_MB` over the floor under which they get no level, and the promoted bytes stay under `VICTORY_HEAT_MB`; a refused move is counted. Live in the A/B: off, the next pass puts back what it promoted. The heat line (every ~5 s) says moves, refusals by reason, the card's use against the line, and what is hot and cannot move (pair with `VICTORY_BUS_USE=1`). |
| `VICTORY_HOLDER_INDEX` | off | yes | Finds the writers meeting a copy range through an address index instead of scanning. |
| `VICTORY_INDIRECT_FOLD` | off | yes | Folds a run of indirect executions into one job. |
| `VICTORY_JOIN_PARTS` | on, 8 | no | How many list parts are joined into one host submission; 1 turns joining off. |
| `VICTORY_JOIN_RAMP` | off | yes | After a present, lets joined parts ramp up in number instead of taking the full count. |
| `VICTORY_JOIN_WAITS` | off | yes | Takes along a part behind a wait met in a way not seen before. |
| `VICTORY_JOIN_WIDE_MB` | off | yes | Joins parts whose upload fills read up to this many MiB; 0 refuses such parts. |
| `VICTORY_KEEP_SHOWN` | 1 | no | When a slot gets a view of another texture: 0 show nothing, 1 keep a similar one, 2 any same-dimension one. |
| `VICTORY_KEPT_PARTIAL_FLUSH` | off | yes | A title copy of a submission's steps does first only the pending refreshes of copies that read a page it writes; the others stay pending for the next flush that needs them (a copy over them, a copy given to shaders, a step that writes title memory where is not known, the end of the steps). |
| `VICTORY_KEY_LANES` | on (=0 turns off) | yes | A table's key (the hash of its descriptors' records, per draw) is hashed apart for each record, four at a time, not as one chain of multiplications; same tables found. |
| `VICTORY_LAND_AHEAD` | on (=0 turns off) | yes | The landing merge asks for its bytes ahead (the card's, the copy's, title memory: 1 KiB in front, and the head of the next piece); same bytes, fewer stalls. |
| `VICTORY_LAND_ASIDE` | on (=0 turns off) | yes | Lands a submission's lists aside, on another thread, saving time on the submitting thread. |
| `VICTORY_LAND_ECHO` | on (=0 turns off) | no | Compares pages 4 KiB at a time and sends up only those that differ from what landed. |
| `VICTORY_LAND_OWN` | off | yes | Leaves the pieces of shader-written copies that nothing but the title's CPU can read on the card: guarded, landed only when something reads or writes them (integ card propagation, perf/card-propagate). |
| `VICTORY_LAND_OWN_UNTAKEN` | off | yes | With VICTORY_LAND_OWN, also keeps pieces that other copies lie over when none of those copies ever took their bytes. |
| `VICTORY_LAND_PATCH` | off | yes | The landing threads take landed pages into the other copies over them (`=2` counts only). |
| `VICTORY_LAND_TAIL_THREADS` | off | yes | Threads for the tail of a landing; 0 uses the ordinary landing threads (max 16). |
| `VICTORY_LANE_ALLOC` | off | yes | (perf/lane7) A thread cache in front of the process heap for the lane and its helper threads: a block under 4 KiB that one lets go of is the next of its size it asks for (the heap was 10 % of the lane's CPU). Blocks of every thread are made in the size of their class whether it is on or not. |
| `VICTORY_LANE_CORE` | off | yes | Pins the lane thread to one logical processor of one core and moves others off it. |
| `VICTORY_LANE_HIGH` | off | yes | Gives the lane thread the highest priority of the process. |
| `VICTORY_LEAN_CARD` | on (=0 turns off) | yes | Finds copies whose CPU side changed through a queue instead of looking at all of them. |
| `VICTORY_LEAN_STEPS` | on (=0 turns off) | yes | Holds each buffer once for all steps of a table instead of once per step. |
| `VICTORY_LEVELS_RETRY` | on (=0 turns off) | yes | Lets a level-capped texture retry upload when room appears; =0 brings the old rule back. |
| `VICTORY_LIST_NICE` | off | yes | Runs list-translating threads this many priority levels below the guest's; 0 is normal. |
| `VICTORY_LIST_VIEWS` | on (=0 turns off) | no | Makes a view its tables hold once per list instead of once per table. |
| `VICTORY_LOCK_ASIDE` | off | yes | The tables the recording threads read all at once (loose windows of shadow memory, staging buffers of textures, placed textures) are made to grow with their lock let go, a claim on the key in its place; the queue of retired host resources is one per thread. Off: made under the lock, one queue. |
| `VICTORY_LOCK_STATS` | off | no | Counts how often each global lock was taken and waited for, and for how long, in a line every 5 s (with the memory calls'). |
| `VICTORY_MAPPING_STRIPES` | off | no | The readers' lock of title memory in stripes by address: a read in place and a change of mapping wait for each other only where their bytes can meet. Live in the A/B (perf/map1: while it is named, a change holds both locks). |
| `VICTORY_EXPOSURE_BIAS` | unset (the title's own) | no | A number of stops from -4 to 4 added to both limits of the title's exposure value (its exposure pass pins them both at -5.5 in the cell), so a pinned exposure moves by exactly that. Live in the A/B; unset or 0 leaves the title's own (EXPO4: the sun-lit surfaces the ambient gain cannot reach). |
| `VICTORY_LUX` | unset (the title's own) | no | A value from 1 to 1024 forced as the target of the title's lux block (its luminance passes and its composite's bloom scale read it); unset leaves the title's own range. |
| `VICTORY_MAKE_ASIDE` | on (=0 turns off) | yes | Makes a buffer's copy aside from its lock; =0 makes it under the lock. |
| `VICTORY_METER_ASIDE` | on (=0 turns off) | yes | The frame meter's lines (every second and every fifth, ~14 and ~25 ms of the thread that presents, 1.4 ms a frame of the lane's critical path in CRIT-D1) are said by a thread of ours, not by the lane (perf/crit2). On since integ/validation-37 (rule 14): CRIT2-M1 on the game, display -2.31 +-0.86 ms/frame, 95th percentile -12 ms. |
| `VICTORY_MIRROR_FAST` | off | yes | A run of descriptors the title copies (`CopyDescriptorsSimple`) finds its heap once, and a host heap that is made is not asked through the lock of the slots written before it was (perf/hle1). Off: one lookup and one lock for each descriptor. |
| `VICTORY_ONE_CALL` | off | yes | A submission joined of several parts is given to the queue in one `ExecuteCommandLists` call (integ/validation-26). |
| `VICTORY_ONE_PASS` | off | yes | Prepare a submission from one pass over the steps instead of four walks. |
| `VICTORY_OPEN_ONE_VIEW` | on (=0 turns off) | no | Open only the guarded block a write faults on instead of all views of it. |
| `VICTORY_OPUS_PITCH` | off | no | Resample audio packets to the pitch the title asks for. The title sends its pitch as a rate (48000.0 is unity; a value above 64 is Hz over 48000, a smaller one a ratio). |
| `VICTORY_OVERLAY_HOST` | off | no | The host serves overlay tables: a base table for each group of a list and, for each call, only the entries whose record differs, in a delta table (the programs must have been translated with `VICTORY_TABLE_OVERLAY=1`). |
| `VICTORY_PAGE_REFRESH` | 2 (driven; `=0` the old walk, `=1` shadow) | yes | Refreshes driven by pages the title wrote: 0 the old walk, 1 shadow mode, 2 driven mode (the default since integ/validation-40: R1-AB1, 19 pairs, frame -1.15 +-0.77 ms, `MISSED` 0 over 6,175 spans). In `VICTORY_AB` name it with its off value (`VICTORY_PAGE_REFRESH=0`): arm A is the default, 2. |
| `VICTORY_PIPELINE_BOOST` | off | yes | Raise the level of pipelines being made, per pipeline at its time. |
| `VICTORY_PIPELINE_NOW_FIRST` | on (`=0` or `VICTORY_COLD_START=0` off) | yes | Of the requested pipelines a worker takes first one a draw of this frame or the one before asked for (also in the resolves' lane); else the oldest. |
| `VICTORY_PIPELINE_PREPARE` | off | yes | Begin the next submission refreshes on another thread while the current one is sent. |
| `VICTORY_PIPELINE_PRIORITY` | on (=0 turns off) | yes | Pipelines the title waits on or touches go first in the queue. |
| `VICTORY_PIPELINE_RAM_FREE_MB` | 1536 (0: no limit) | no | The free physical memory below which an extra pipeline worker or a ray-tracing resolve starts no new compile. |
| `VICTORY_PIPELINE_WAIT_ADAPT` | off | yes | Let the per-frame pipeline wait budget follow how the waits end. |
| `VICTORY_PIPELINE_WAIT_FRESH` | off | yes | A draw does not wait for a pipeline the library does not hold when compiles take longer than the wait has left, so the frame stops standing half a second for a draw it drops anyway (perf/hitch1). |
| `VICTORY_PLACE` | off | yes | Where threads run and at what priority: 1 the lists one level below and the lane highest, 2 the lane alone on a core, 3 the title's two busiest threads each on a core (CPU sets, soft), 4 those cores whole, 5 3 plus the helpers at normal, 6 3 plus our heavy threads (helpers, lists, pipeline pool) kept off the siblings of the critical threads' processors, 7 title first: no priority touched; the lane has its own core while it is on the path, the critical title threads and the thread that presents share one processor on each of K other cores, whose siblings the heavy threads of ours never use (`VICTORY_SMT_LANE`, `VICTORY_SMT_ECO`, tasks\smt1.md). |
| `VICTORY_PLACE_DIAG` | on (=0 turns off) | no | The line every 10 s of where the busiest threads run (diagnostics build). |
| `VICTORY_PLACE_EVERY_MS` | 2000 | no | Milliseconds between the placer's looks (250 to 60000), read once. |
| `VICTORY_PLACE_TITLE` | 2 | no | How many of the title's threads are critical for `VICTORY_PLACE` 3 and up (0 to 4), read once. |
| `VICTORY_PLACED_CACHE` | on (=0 turns off) | yes | A thread keeps the resource the table of placed textures gave it for a (address, description), and does not take the table's lock again for it; same resource. |
| `VICTORY_PLACED_CONSTANTS` (needs `VICTORY_COPIES_IN_PLACE`, on) | off | yes | A constant buffer that reads bytes the list's own placed copy wrote is snapshotted on the card (integ/validation-26). |
| `VICTORY_PLACED_ORDER` | off | no | Order placed copies by where they stand in title memory. |
| `VICTORY_PLACED_PARTIAL` (needs `VICTORY_PLACED_CONSTANTS`) | off | yes | A constant that placed copies touch without the most recent covering all of it is also read in place: the card snapshots it from the destination's host copy at its place in the list, after a refresh of the range (perf/lane6). |
| `VICTORY_PLAN_DENSE` | on (=0 turns off) | yes | A table plan answers which declared resource sits at a descriptor from an array by descriptor number, not by a binary search; same entry. |
| `VICTORY_PRECISE_BARRIERS` | off | yes | Hold the title UAV waits as precise barriers. |
| `VICTORY_PRECISE_LOOK` | off | yes | Make and keep precise write ranges beside the declarations. |
| `VICTORY_PRECISE_WRITES` | off | yes | Declare buffer views as the precise ranges a shader writes. |
| `VICTORY_PRELUDE_FOLD` | off | yes | The state preludes of the lists of a submission sent ahead are one list ahead of all of them for the textures no earlier list of the submission names (the rest stay in the list's own prelude): fewer allocator and list resets, closes and entries in the call of `ExecuteCommandLists` (perf/driver1). |
| `VICTORY_PRESENT_ASIDE` | off | yes | The swap chain's Present, and the markers Streamline is told after it, are made by a thread of its own; the next present waits for it (perf/lane6). |
| `VICTORY_PROP_COUNT` | off | yes | Counts per frame the bytes landed GPU to title memory, refreshed title memory to copies and their overlap, with CPU estimates (a diagnostics line). |
| `VICTORY_QUICK_FIND` | on (=0 turns off) | no | Keep the table of found buffers. |
| `VICTORY_QUIET_COMPARE` | off | yes | Compare copies against the CPU side and note only what differs. |
| `VICTORY_QUIET_COPIES` | on (=0 turns off) | no | Keep working buffers of upscalers from being copied whole at every refresh. |
| `VICTORY_RANGE_VALID` | off | yes | Validate copies by the log of changes instead of counts. |
| `VICTORY_READY_ONCE` | on (=0 turns off) | no | Skip entries already found ready instead of going through all of them at every draw. |
| `VICTORY_REFRESH_FASTGATE` | off | yes | (perf/refresh1) With `VICTORY_PAGE_REFRESH=2`: a copy that holds no page in its ledger, was taken whole once and has no range declared to shaders is told to need no look from its own atomics and one look at the coverage, without the locks of the copy. |
| `VICTORY_REFRESH_INLINE` | off | yes | (perf/refresh1) A flush of a submission's refreshes that is expected to take at most that many microseconds (`=1`: 150), with no texture due, is done by the submitting thread alone instead of waking the kept threads. |
| `VICTORY_REFRESH_NARROW` | off | yes | Splits each copy's refreshes into narrow spans separated by gaps (1 = 64 KiB, else that many KiB). |
| `VICTORY_REFRESH_NOTES` | on (=0 turns off) | no | Skips re-looking at ranges whose write stamps stand and whose bits are set. |
| `VICTORY_REFRESH_PIECES` | off | yes | (perf/ahead1) The refreshes in front of the steps go to the threads in pieces, costliest first: a copy's spans in runs of about 80 microseconds, a span expected to take 300 or more cut at page lines into up to 8 pieces, a texture one piece; at most `=<n>` pieces of one copy run at once (`=1`: 3). The lane takes the largest piece left instead of waiting for the one long job. |
| `VICTORY_REMAKE_NAMED` | off (0) | yes | A table made afresh for a program that reads it by the descriptors it names alone (no computed index, no overlay) makes only those (1: the tables that reach past the host's slots; 2: all); the key says which were named. |
| `VICTORY_RESIDENT_BATCH` | on (=0 turns off) | yes | Makes residency calls for a batch of objects together instead of one call or round trip each. |
| `VICTORY_RESOLVE_ASYNC` | on (`=0` or `VICTORY_COLD_START=0` off) | no | The ray-tracing resolves (`CS_RaytracingResolve`, made only with `VICTORY_RT_RESOLVE=1` and no structure builder) are made in a lane of their own and a dispatch of one is dropped, never waited for, while its pipeline is made. Not with the structure builder. |
| `VICTORY_RESOLVE_WORKERS` | all but a quarter of the workers | no | How many workers make ray-tracing resolves at once with `VICTORY_RESOLVE_ASYNC` (`0`: every one). |
| `VICTORY_RETIRE_BATCH` | on (=0 turns off) | yes | The threads that translate lists put the resources their descriptor slots let go in the line of retired objects 32 at a time (and at the end of a recording), not one lock and one count each. |
| `VICTORY_SAME_RECORDS` | on (=0 turns off) | no | Skips writing records into title memory that already hold the same bytes. |
| `VICTORY_SEND_COPYQ` | off | yes | Sends submission bytes over the bus on a copy queue. |
| `VICTORY_SEND_THREAD` | off | yes | (perf/stage6) A thread of its own makes the lane's calls that give the card a submission (`ExecuteCommandLists`, the signal of its number, the card's clock), in the order the lane gave them; everything else that uses the host queue waits for the ones given before it. |
| `VICTORY_SHAPE_CACHE` | off | yes | A thread keeps the numbers of the shapes of placed views it asked for (128 places), so a view of placed memory is named without the table's lock and its tree (perf/hle1). Off: asked of the table each time. |
| `VICTORY_SMT_ECO` | off | yes | With `VICTORY_PLACE=7`: the list translators and the pipeline workers (the threads nothing waits for) are marked EcoQoS (`ThreadPowerThrottling`, execution speed); put back when off, when the mode changes, or while a thread of them is starved. |
| `VICTORY_SMT_LANE` | 1 | no | With `VICTORY_PLACE=7`: 0 the lane has no core of its own, 1 it has one while it is on the path (above 0.4 core of processor time to get it, under 0.3 to lose it), 2 always; read once. |
| `VICTORY_SNAP_ASIDE` | on (=0 turns off) | yes | Gives snapshots to kept threads and waits for them before sending, saving about 3.5 ms. |
| `VICTORY_SPANS_RUN` | off | yes | The heap pass joins runs of slots that show one host copy before it makes the copies' spans, one table lookup a run instead of one a slot; same spans (perf/bg1). |
| `VICTORY_SPARSE_TABLES` | off | no | A table the host makes afresh for a call holds only the entries the program reads (`HostShader::sparse`, which the translator always notes: every load from the table is at a constant offset in an entry the resource list names); the tables are known by those entries' records alone. |
| `VICTORY_STAGE_A` | off | yes | Offers the next submission's refreshes before the steps of the one being prepared. |
| `VICTORY_STAGE_A_DEEP` | off | yes | (integ/validation-23) Also refreshes the copies of the entry after the next while the next is prepared. |
| `VICTORY_STAGE_A_LOOKAHEAD` (with `VICTORY_STAGE_A_STEPS`) | off | yes | (integ/validation-27) Stage A prepares the oldest submission of the line whatever its queue, past the signals and met waits that stand before it on its own queue (it used to look only at the first of the line). |
| `VICTORY_STAGE_A_PICK` (with `VICTORY_STAGE_A_LOOKAHEAD`) | off | yes | (perf/stage7) When the oldest submission is held by a wait for a memory value that is not met, the one stage A prepares is the submission the lane does next (oldest of a queue that is clear), pinned in the lane's choice. Live in the A/B. |
| `VICTORY_STAGE_A_RELAX` | 0 (off) | yes | (integ/validation-23) Bits of what stage A's thread may also do: note-only host steps, reads, planes, bounded waits for flights. |
| `VICTORY_STAGE_A_SWEEP_DUE` | **on** (`=0` turns off) since integ/validation-38 | yes | (perf/stage7) Stage A declines a submission for the lane's own sweep only when the sweep is due (`prepare::sweep_due`), not always: before this, stage A never completed in the game. The lane leaves a due sweep to the next submission when stage A prepared this one. Live in the A/B. |
| `VICTORY_STAGE_A_STEPS` | off | yes | Has a thread of ours prepare the next submission's whole front part while the previous one is sent. |
| `VICTORY_STAGE_A_WHOLE` (with `VICTORY_STAGE_A_FRONT2`, `VICTORY_STAGE_A_LOOKAHEAD`, `VICTORY_ASK_TOKENS=1`) | off | yes | (perf/stage6) The second thread of stage A does the whole stage A of the entry after the next (ask, refreshes, steps, number) when its footprint leaves the next's alone, by grain; the thread of stage A is not asked for it. |
| `VICTORY_STAGE_A_WHOLE_GPU` (with `VICTORY_STAGE_A_WHOLE`) | off | yes | (perf/stage6) Also for entries that declare what shaders write or place on a copy. |
| `VICTORY_STAGING_HOLD_MS` | 0 (off) | yes | Milliseconds an empty texture-staging block is held before being let go. |
| `VICTORY_STEPS_MERGE_READS` | off | yes | Records each list's reads in one go, whole or joined. |
| `VICTORY_STEP_ARENA` | off | no | The tables of a card-steps planning (places read, what holds each fill, pages found readable) keep their room from one planning to the next on the thread (perf/steps1). |
| `VICTORY_STEP_PLAN` | off | no | A submission with no copy among its steps is planned in one pass over them (`plan_fills`: the fills asked for, level 0), its fills' lists are found by address, the set of its steps has its room made once (perf/steps1). |
| `VICTORY_STEP_VIEWS` | off | no | The threads that make the descriptor slots of the card's steps retire the buffers the slots gave up in batches of 32, not one lock of the line of retired objects for each slot (perf/steps1). |
| `VICTORY_STORE_BESIDE` | off | no | Writes title stores to a second place beside the title memory. |
| `VICTORY_SUBMIT_FRAMES` | 1 | yes | How many presents may be in the line when a present returns. |
| `VICTORY_SWEEP_SLICE` (`VICTORY_SWEEP_SLICE_US`, 1500) | off | yes | The sweep that lets go of idle host objects is made in slices, a bit at each submission with flights in the air (about 1.5 ms of the lane a frame), and no submission settles every flight for it (perf/sweep1).
| `VICTORY_SYNC_FOLD` | off | yes | The list that brings the copies in the card's memory up to date goes first in the call of `ExecuteCommandLists` of the submission's own lists, not in a call of its own: one entry fewer a submission (`host::landing::ON_QUEUE` keeps the count of sends on the queue that a fetch is told) (perf/upload1). |
| `VICTORY_TABLE_READY` | off | yes | A list does not bring a shader view of a table entry up to date again for the same record while nothing in the list changed (the entries of the title's tables are ~80 % the records of the call before). |
| `VICTORY_TAKE_PARTS` | on (=0 turns off) | no | Takes only the parts of a page written since last taken instead of the whole page. |
| `VICTORY_TEXTURE_PACE_MS` | off | yes | The texture catch-up (the pass that makes and uploads the textures shaders pick by index) takes a share of its budget that follows the frame time against this target in ms (20 to 5000): slower frames take the share down, faster ones give it back (CUT6). |
| `VICTORY_TABLE_OVERLAY` | off | yes | Overlay tables, the translation side (see the list above); the host side is `VICTORY_OVERLAY_HOST`. |
| `VICTORY_UNDER_TRY` | off | yes | Copies whose locks are free go first, copies a landing holds go last. |
| `VICTORY_UNDER_WIDE` | on (=0 turns off) | no | Compares pages of merged under-writes on several threads instead of the submitting thread. |
| `VICTORY_UNWATCHED_FRAMES` | 1 | yes | Refreshes copies of memory that is not write-watched every N frames; 1 is every frame. |
| `VICTORY_UNWATCHED_RETRY` | on (=0 turns off) | no | A copy of title memory marked not write-watched is asked about again after 1 s (doubling to 16 s while it keeps failing or flaps); when the watch answers it forgets what it took and takes each range whole once, then goes by the watch. Off: the mark is for good, as before (PRESS1: the title's 174 MB heap copied whole 3 times a frame for 20 minutes). |
| `VICTORY_UPLOAD_AHEAD` | on (built-in default 1; =0 turns off) | no | Reads, detiles and copies texture uploads ahead on threads of ours. |
| `VICTORY_UPLOAD_DIRECT` | off | yes | The refreshes of copies in the card's memory also write the bytes they take into upload memory (`host::direct`), and a submission sends the parts of its dirty ranges that those records hold from there, not out of the CPU side: no copy of them on the submitting thread and the pool (`send::take`, 2.76 ms of the lane). The CPU side still has every byte (perf/upload1). |
| `VICTORY_UPLOAD_HELD_ONLY` | off | yes | Upload copies only the texture levels the title holds. |
| `VICTORY_UPLOAD_RANGES` | off | yes | A texture with levels on demand reads, hashes and detiles only the levels the title holds (not the whole span of its layout), does not zero the levels no copy takes, and counts those bytes against the texture pass's budget; implies `VICTORY_UPLOAD_HELD_ONLY` (TEXUP1). |
| `VICTORY_VIEW_AT_CACHE` | off | yes | A thread answers the view a record names from a table of its own (live in the A/B). |
| `VICTORY_VIEW_CACHE` | 0 (off) | yes | Keeps buffer views from one recording to the next; 2 also compares each with one made again. |
| `VICTORY_WAIT_ADDR` | off | yes | The title's wait loops (`monitorx`/`mwaitx`) block on the address they watch after a few passes instead of spinning; woken at once by our writes (live in the A/B since syscall1). |
| `VICTORY_WAIT_ORDER` | off | yes | Gives a flush's copy refreshes to the threads costliest first. |
| `VICTORY_WATCH2` | off | yes | Hot view memory (blocks the title writes in each of the last n frames, default 3) shown at no other address is made private write-watched memory in place of its views, so the GPU side learns what the title wrote from the kernel's dirty bit and the title takes no write faults there; put back to views when the title maps or unmaps any of its pages. Refused with `VICTORY_ZEROCOPY` and `VICTORY_INPLACE`. Off puts every run back. |
| `VICTORY_WIDE_SPIN` | 0 | yes | Microseconds a wide wait spins awake before sleeping; 0 does not spin. |
| `VICTORY_WIDE_WHOLE` | on (=0 turns off) | no | Copies a long unwatched range whole on several threads. |
| `VICTORY_XMA_MMCSS` | off | no | The XMA decoding thread joins the multimedia scheduler's "Pro Audio" task (priority above ordinary threads even when every core is busy) while the switch is on; it leaves the task when it goes off. The thread is re-checked after every pass. |
| `VICTORY_YIELD_EASE` | off | no | A thread that yields (`Sleep(0)`, `SwitchToThread`) over and over sleeps 1 ms instead after 48 in a row (live in the A/B since syscall1). |

## Added with the VIctory-NVIDIA port (2026-11-28, `feat/nv1-dlss-sr`)

DLSS and frame generation come from the VIctory-NVIDIA fork (trustno1-coder, readmet3xt-lab, DexNom; `docs/dlss.md` there). Super Resolution is on by default only where `VICTORY_DLSS` says (below), and frame generation with it where the fluid mode says (`VICTORY_FRAMEGEN`, below). None changes the
translation of shaders.

| Switch | Default | Kind | Translation | A/B | Cache | What it is for |
|---|---|---|---|---|---|---|
| `VICTORY_DLSS` | unset = automatic | text |  |  |  | `1`: DLSS Super Resolution does the title's FidelityFX upscaling (its `ffxDispatch`), from the same inputs into the same output (anything missing is a warning). `0`: off. Unset (the default): on only with the Series S profile, an NVIDIA adapter, NVIDIA's files in place (see `VICTORY_HOME`), no frame generation asked alone, and Streamline's own feature check saying the GPU has DLSS; else the title's own upscaler runs and the start prints one line saying why. The title renders through its FidelityFX path (the image is patched, cached in `images\upscaler-<mode>`). Decision: `crates/victory-gpu/src/streamline/choose.rs`. |
| `VICTORY_HOME` | beside the cache folder if named, else `victory-data\home` beside the game's folder | path |  |  |  | The folder that holds `nvidia-sdk\Streamline\bin\x64` (NVIDIA's files, never in the repository; `Play-VIctory.cmd get-dlss` or `get-nvidia-dlss.ps1` fetch them from NVIDIA, with your yes). Not set: `victory-home` beside the folder of the cache if one was named (`VICTORY_CACHE_DIR` or `cache_dir`, so on the cache's drive), else `victory-data\home` beside the game's folder (`VICTORY_GAME_DIR`, or the folder of the game being run), on the game's drive. Never `%LOCALAPPDATA%`. Set, only that folder is looked in. |
| `VICTORY_DLSS_MODE` | quality (dlaa with frame generation alone) | text |  |  |  | dlaa, quality, balanced, performance, ultraperformance: the scene's size, 1, 2/3, 0.58, 1/2, 1/3 of the output. |
| `VICTORY_DLSS_PRESET` | default | text |  |  |  | The DLSS model: default, j, k, l, m. |
| `VICTORY_DLSS_JITTER`, `VICTORY_DLSS_MV` | `1,1` | text |  |  |  | Multipliers for the jitter and the motion-vector scale DLSS is given (sign and scale checks). |
| `VICTORY_DLSS_REACTIVE` | on (=0 turns off) | flag |  |  |  | `0`: the title's reactive mask is not given to DLSS. |
| `VICTORY_FRAMEGEN` | unset = the fluid mode decides (`1` on as asked, `0` off) | text |  |  |  | Unset: the **fluid mode** (`streamline/fluid.rs`) turns DLSS Frame Generation on when ALL hold: Super Resolution is on by the automatic choice (not `VICTORY_DLSS=0` or `=1`), `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll` and `nvngx_dlssg.dll` are in the folder, the line of submissions is on (`VICTORY_THIN`, on by default), the card's memory budget is at least `VICTORY_FLUID_MIN_VRAM_MB` and Streamline says the GPU runs frame generation and Reflex; else it is off with one line at the start (`fluid mode     ...`) and in the log. On, it also makes `VICTORY_POOL_COMPACT=1`, `VICTORY_BETWEEN_FIT=1`, `VICTORY_TEXTURE_ROOM_PERCENT=80` the defaults of that run (each keeps its `=0`) and the memory budget below automatic. `0`: the whole mode off, with none of that. `1`: frame generation as it always was (RTX 40 and later, hardware-accelerated GPU scheduling on; needs the line of submissions and `VICTORY_DLSS=1`; Super Resolution stays off without `VICTORY_DLSS=1`), with none of the mode's settings. About 0.5 GB of video memory more at 1440p; it adds latency at a low frame rate. |
| `VICTORY_FLUID_MIN_VRAM_MB` | 6500 | number |  |  |  | The least memory budget (the system's, for this process, read before the device is made) the fluid mode is on for: 90 % of the 7,189 MB the validated run had. An 8 GB card is on, a 6 GB one is off. |
| `VICTORY_FRAMEGEN_X` | 2 | number | | | | Frames shown for each one rendered, 2 to 6 (more than 2 on RTX 50). |
| `VICTORY_FRAMEGEN_BUDGET`, `VICTORY_FRAMEGEN_RETRY_S`, `VICTORY_FRAMEGEN_RESERVE_MB`, `VICTORY_DLSS_RESERVE_MB` | auto = on with frame generation (`VICTORY_FRAMEGEN=1` or the fluid mode; `0` off, `1` also with DLSS alone); retry 10 | text |  |  |  | What DLSS and frame generation take of the card's memory is taken from the budget the layer counts against (`Host::video_memory`: the texture room, the pool's pressure and compaction, the idle sweep, tiles, card copies; `vram`, `vram os` and the panel still show the system's own numbers): frame generation by Streamline's estimate (`slDLSSGGetState` with `eRequestVRAMEstimate`; a size-based figure if it gives none), DLSS Super Resolution by a size-based figure, each until it holds its memory. An answer 39 (out of VRAM) of the switch-on is said once in a warning, frame generation goes off at once without keeping its resources, the room backs off by what the card stood past its budget plus 128 MB (at least 256 MB, up to 2 GB), and it is asked again after `VICTORY_FRAMEGEN_RETRY_S` seconds if the use leaves room for it (after four times that anyway). The `streamline budget` line follows the vram line. `*_RESERVE_MB` force the figures. |
| `VICTORY_FRAMEGEN_FOCUS` | auto = on when `VICTORY_AB` is set (`1` on, `0` off); never on for a player | text |  |  |  | A test aid that fakes the foreground window (a player's window has it for real; the fluid mode does not set this). The main gate of the fluid mode sets `=1` in the gate's environment only, because the pilot parks the window. Streamline's frame generation plugin generates frames only while this process owns the foreground window (it logs "DLSS-G disabled: window not focused" at the information level and shows the real frame alone, status 0: the state has no field for it). The unattended A/B parks the title's window and takes no focus, which is why NV2-A1 and NV3-A1 showed 1.00 frames for each one rendered. On: the `GetForegroundWindow` import of Streamline's modules (`sl.common.dll`, `sl.pcl.dll`, ...) answers our window while another process' is in front; nothing else of the process changes. Its information lines about frame generation now reach the log, and one `DLSS-G state:` line prints every field of `slDLSSGGetState` with what was sent (markers, constants, tags, options), see `streamline/diag.rs` and tasks nv5. |
| `VICTORY_PRESENT_STAMPS` | off (`1` a summary line every 5 s, `<path>` also the stamps in a file) | text |  |  |  | The displayed frames' pacing (`pace.rs`, fix/fgpace1): a thread asks the swap chain for its frame statistics every millisecond and notes each change (a frame put on the screen, real or generated), beside the host's present calls; the line gives mean, p50, p95, p99 and the coefficient of variation of the gaps and how many times a gap under 20 ms is followed by one over 70 ms. Read the file with `bin\pace-read.py`. Off: one load a present, no thread. |
| `VICTORY_FG_MARKERS` | off | flag |  | yes |  | With frame generation: the latency markers where each thing happens (fix/fgpace1): the simulation's end from the title's thread when it calls Present, its next start when the call returns, the submission's start and end from the line's thread around the frame's sends. Off: all six from the present job, back to back (a simulation as long as the frame, a submission of no length). |
| `VICTORY_FG_SYNC` | off | flag |  | yes |  | With frame generation on: `Present(1)` in place of `Present(0)`, so Streamline's pacer lines its frames with the display's vertical blanks (its guide: high latency where the window has no independent flip). |
| `VICTORY_FG_PACER_HOLD_MS` | 3000 | number |  |  |  | (fix/hang41) After Streamline says that a worker of frame generation timed out (`Pacer flush has timed out`, `Worker thread ... timed out`), frame generation is off for this many ms and asked for again after (twice as long each time within a minute of the end of the last hold, 60 s the most); `0`: no hold. Acts only after such a line, which a healthy run does not say. |
| `VICTORY_REFLEX_SLEEP` | off | flag |  |  |  | The title's thread calls `slReflexSleep` before each frame's simulation (Streamline's way to pace a title), with Reflex reading the markers; implies `VICTORY_FG_MARKERS`. Read at the start. |
| `VICTORY_FG_MODE` | on | text |  |  |  | `auto`: DLSS Frame Generation's `eAuto` mode (Streamline's own pacing and choice of when to generate) in place of `eOn`. A comparison. Read once. |
| `VICTORY_FRAMEGEN_HUDLESS` | on (=0 turns off) | flag |  |  |  | `0`: no colour without the interface is copied or tagged on Series X (generated frames warp the interface). Where the interface is no plane of the present (Series X) the copy is recorded in front of the title's interface composite, found by its shape or named by `VICTORY_INTERFACE_COMPOSITE` (`draw::State::before_shown_target`, one copy a list), and tagged at the present that follows its submission. On Series S the interface is a plane of the present: the scene plane is tagged as the colour without the interface and the interface plane as the interface, always, and no copy is taken. |
| `VICTORY_INTERFACE_COMPOSITE` | unset (found by shape) | text |  |  |  | Which draw the colour without the interface is copied in front of (Series X). Unset, empty, `auto` or `shape`: the draw is found by its shape (`streamline::composite::classify`): one triangle into the presented texture (one colour target, no depth, one viewport over all of it) that blends an 8-bit colour texture with alpha, as large as half the target or more, over the frame (blend enabled, destination factor one minus source alpha), its pixel stage reading that one texture through one sampler; the log names the draw once (`found`, its facts) and, for each other pipeline that draws into a presented texture, the fact that rules it out (`not_the_composite`); if nothing matches in 120 presents one info line says so and no copy is taken. `<vertex hash>,<pixel hash>`: only that pipeline (the hashes are not in the repository). `0`, `off` or `none`: no copy. |
| `VICTORY_FRAMEGEN_CYCLE`, `VICTORY_FSR_FRAMEGEN`, `VICTORY_FSR_FRAMEGEN_DEBUG`, `VICTORY_FIDELITYFX_DIR` | off | flag/text |  |  |  | AMD FSR 3 frame generation for cards without DLSS frame generation (module `streamline/fsr.rs`; its host hooks are not ported yet: only the module is there). |
| `VICTORY_FSR_PATH` | off | flag |  |  |  | `1`: the title's FidelityFX path at `VICTORY_DLSS_MODE`'s scale with its own FidelityFX upscaling and no Streamline: the comparison for DLSS. |
| `VICTORY_NATIVE_1440P`, `VICTORY_RENDER_1080P` | off | flag |  |  |  | Series X retail image at a 2560x1440 output (scene 2560x1440, or 1920x1080 scaled up by the title): the image is patched before it is mapped and cached apart (`native_1440p.rs`). The frontend's legacy 4K-projection triangle gets the 3840x2160 viewport on the 1440p target (`draw::State::native_frontend_viewport`; known by its shape, and by `VICTORY_INTERFACE_COMPOSITE` too when that is set). |
| `VICTORY_HOTKEYS` | unset = Ctrl+Shift+F5 only, in a run with frame generation planned (the player's key); `1` all four keys, `0` none | text |  |  | diag | Unset: only Ctrl+Shift+F5 (frame generation off and on, at the start's amount), and only when frame generation is planned: the thread asks the system for that one key every 15 ms and sleeps otherwise, so it costs nothing measurable; without frame generation no thread starts. It reads the key state (`GetAsyncKeyState`) and takes nothing: every key still reaches the title, and the chord counts only while one of our windows is in front. `1`: with one of our windows in front and Ctrl and Shift held, F5 frame generation off/on (at the start's amount, 2 if none), F6 the colour without the interface off/on, F7 the next DLSS model preset (default, j, k, l, m), F8 a mark in the log; each press is a line `hotkeys phase N: ...` with the seconds since it began and the clock's time. No key is taken from the title. F3 (the stats panel) says frame generation, frames shown a second, the HUD-less copy and the model while they are in the run. The DLSS mode is not live (the title's scene size is fixed by its mapped image). See `hotkeys.rs`. |
| `VICTORY_MENU_CONSOLE` | unset | text |  |  |  | `series-s`: the title's Series S menu mode for the DLSS scene size. |
| `VICTORY_STREAMLINE_DIR` | `VICTORY_HOME`'s `nvidia-sdk\Streamline\bin\x64` | path |  |  |  | The folder of `sl.interposer.dll`, its plugins and `nvngx_dlss.dll`, `nvngx_dlssg.dll` (NVIDIA's, never in the repository). Set, it is the only folder looked in. |
| `VICTORY_STREAMLINE_LOG` | unset | path |  |  |  | A folder for Streamline's own verbose log files. |
| `VICTORY_STREAMLINE_PRESENT` | off | flag |  |  |  | `1`: DLSS without frame generation with our swap chain as Streamline's proxy of it (no "presentCommon() was not observed"). |
| `VICTORY_CHECK_TEARDOWN` | on (=0 turns off) | flag |  |  |  | `victory upscaler-check`: shut Streamline down at the end. |
| `VICTORY_LEAVE_OUT` | unset | text |  |  |  | `<16 hex digits>[,..]`: pipelines whose shader has one of these hashes are left out in every build (the VIctory-NVIDIA fork leaves out the decal heap's relocation program, 11.85 ms of the card a frame there, and the heat-haze pass). Part of the warm book's signature. |

## All switches, alphabetical


| switch | default | kind | key | A/B | build | purpose |
|---|---|---|---|---|---|---|
| `VICTORY_AB` | off | list |  |  | diag | Names switches to flip between phases inside one run for in-process A/B timing. |
| `VICTORY_AB_BUNDLE` | off | flag |  |  | diag | Alternates between all named A/B switches off and all on, instead of every combination. |
| `VICTORY_AB_SCREEN` | off | flag |  |  | diag | Up to 31 named A/B switches follow Hadamard rows and their complements; the log gives each switch's effect on the frame time from one run. |
| `VICTORY_AB_SHOTS` | 0 (no pictures) | number |  |  | diag | Saves a picture of every phase of every Nth A/B cycle (needs VICTORY_CAPTURE). |
| `VICTORY_AB_SKIP` | 1 (second) | number |  |  | diag | Seconds at the start of each A/B phase whose frame times are left out. |
| `VICTORY_AB_START` | unset: first phase at the first present | number |  |  | diag | Seconds after the world is found before the first A/B phase begins. |
| `VICTORY_ACTIVATE_RAYS` | on (=0 turns off) | flag |  |  |  | Runs the title's probe-ray activation compute program; 0 leaves that program out. |
| `VICTORY_ALIAS_BATCH` | off | flag |  | live |  | The other views of a run of blocks the write guards make read-only are guarded by one change of protection for each run of them side by side. |
| `VICTORY_ALIAS_COPY` | on (=0 turns off) | number |  |  |  | Finds the texture aliasing a title resource's memory; 0 none, 1 only single-level single-layer textures. |
| `VICTORY_ALIAS_FAST` | off | flag |  | live |  | Lets page-by-page remapping skip pages that already show the wanted page and do small groups itself (live since perf/map1). |
| `VICTORY_ALIAS_SLICE` | off | flag |  | live |  | (perf/hitch2) Does the title's alias maps (`CopyPageMappingsBatchX`) in slices of 16 pages: only the pages of a slice that change are unmapped and mapped (the rest show what they are to show, or are unmapped and to be, and are left alone), and the lock of the views is let go and handed to whoever waits for it between slices, instead of held for the whole range (0.5-2.5 s); the grouped path (`VICTORY_MAP_THREADS` above 1, `VICTORY_REMAP_BATCH`) skips those pages and hands the lock over between its groups too. |
| `VICTORY_AMBIENT` | on, 0.8 (0/off turns off) | text |  |  |  | Stand-in for the title's missing indirect light: share of the estimate, optional floor or constant. |
| `VICTORY_AMBIENT_AIR` | 1.5 | text |  | live |  | Multiple of the air's scattering for the stand-in light, with optional max:level cap; the multiple is live in the A/B (`=0`: the title's own air, no bound). |
| `VICTORY_AMBIENT_DIRECTION` | 1.2 | number |  | live |  | Weight of the directional (first-order) term of the stand-in's estimate; 0 leaves the mean alone. |
| `VICTORY_AMBIENT_GAIN` | **1.6** (`=1` is the old light) | number |  | live |  | Scales the light the indirect-light stand-in puts in (share, floor and constant). 1.6 is the default of integ/validation-32 (EXPO-A1, EXPO3-C1, EXPO3-N1); anything not a number from 0 to 16 is the default. |
| `VICTORY_APU_ASYNC` | off | flag |  | live |  | The audio decoder's commands are decoded by a thread of ours, in order, and the title's call returns at once; a dequeue waits `VICTORY_APU_ASYNC_WAIT_US` (300) for a result of a command in the air. |
| `VICTORY_APU_ASYNC_WAIT_US` | 300 | number |  |  |  | Microseconds a dequeue that finds no result waits for one while commands are being decoded (`VICTORY_APU_ASYNC`); 0: not at all (the title polls). |
| `VICTORY_AMBIENT_RT` | off | flag |  |  |  | Lets the stand-in run as a floor under the title's own traced light while the structure builder lights (needs `VICTORY_BVH_BUILDER=1`); what the program left is kept up to 64 times the estimate. |
| `VICTORY_AMBIENT_SHADE` | 1.0,0.6 | list |  |  |  | Strength and radius in metres of the creases' shade in the stand-in light. |
| `VICTORY_AMBIENT_TRUST` | 4 | number |  | live |  | Bounds what the title's own program left by this multiple of the estimate; 0 drops it (the light is the estimate alone). Live in the A/B (`VICTORY_AB=12,VICTORY_AMBIENT_TRUST=0`: A the built-in 4, B the estimate alone), read at each dispatch of the resolve. |
| `VICTORY_AMBIENT_WATCH` | off | number |  |  | diag | Seconds between lines that say what the stand-in works from (the 64x36 cells of light: mean, least, largest, black count, slow mean) and what the title's diffuse-light image holds after it (mean luma in an 8x4 grid, share of zero texels); 0 is off (FDDARK1). |
| `VICTORY_ASK_AHEAD` | off | flag |  | live |  | A thread asks the write watch every few milliseconds about the ranges submissions asked about lately; a submission does not ask again about a range such a run held that was asked after the submission came into the line (stamped as it comes in, none behind a wait of its queue or after a wait for flights). |
| `VICTORY_ASK_AHEAD_MS` | 6 | number |  |  |  | Milliseconds the thread of `VICTORY_ASK_AHEAD` rests between askings (read once). |
| `VICTORY_ASK_ASIDE` | on (=0 turns off) | flag |  | live |  | Offers the write-watch asking to a side thread and joins it where it used to ask. |
| `VICTORY_ASK_CACHE` | off | flag |  | live |  | Lets a thread remember more write-watch answers, including windows outside buffers. |
| `VICTORY_ASK_EARLY` | off | number |  | live |  | Milliseconds between rounds that ask early about pages the title wrote lately; unset is off. |
| `VICTORY_ASK_GAP_MB` | 8 | number |  | live |  | Gap in MiB under which ranges of one submission are asked about together. |
| `VICTORY_ASK_MERGE` | on (=0 turns off) | flag |  | live |  | Asks the write watch about all ranges in one sorted pass instead of per range. |
| `VICTORY_ASK_ONCE` | on (=0 turns off) | flag |  |  |  | A submission asks the kernel once about every range its lists refresh, before the first refresh. |
| `VICTORY_ASK_TOKENS` | off | flag |  |  |  | Lets a submission's write-watch asking stand beside another's, ground for preparing two submissions at once. |
| `VICTORY_ASYNC_COMPUTE` | off | number |  | live |  | Runs the title's compute lists on a compute queue (stage 1 or 2; 2 needs submit line, relay). |
| `VICTORY_ASYNC_SUBMIT` | on (via VICTORY_THIN default 1) | flag |  | live | diag | Prepares and sends submissions on a separate thread of ours instead of the title's thread. |
| `VICTORY_AUDIO_CAPTURE` | off | path |  |  |  | Records what the title plays to a wav file through a child process loopback recorder (diagnostics build). Bounded by `VICTORY_AUDIO_CAPTURE_MAX_S`; `<file>.txt` beside it holds the recorder's counts (packets, discontinuities flagged by the system, stretches with nothing played, peak, samples at full scale); a path on the system drive is refused. |
| `VICTORY_AUDIO_CAPTURE_MAX_S` | 1200 | number |  |  |  | Seconds of audio the recorder keeps in the wav (230 MB at the default); after that it only counts. |
| `VICTORY_AUDIO_CAPTURE_OF` | n/a | number |  |  |  | Internal: process id the recorder child is told to record, set by the parent. |
| `VICTORY_AUDIO_STATS` | off | number |  |  |  | Logs a line every n seconds with counts of what the XMA audio decoder did. |
| `VICTORY_BAKE_EXACT` | on (=0 turns off) | flag |  |  |  | Makes the title's texture-bake draws see textures exactly as title memory holds them now. |
| `VICTORY_BAKE_TEXTURES_MS` | 1500 | number |  |  |  | Milliseconds the texture-upload pass may take just before the title's decoration bake draw. |
| `VICTORY_BETWEEN_FIT` | off; on in the fluid mode (`=0` off) | flag |  |  |  | (integ/validation-27, VRAM2) The buffer `between` of a list of the card-steps pool is the size its plans need (at least 256 KiB, a power of two, at most the 4 MiB cap) instead of always 4 MiB; the pool hands back the smallest buffer that is big enough. Est. 80 to 160 MB of the card. Read once. |
| `VICTORY_VRAM_LEAN` | off | flag |  |  |  | (perf/vram3, VRAM3) `1` turns on the memory cuts of VRAM3 and VRAM4 that have no switch set: `VICTORY_SCRATCH_SHARE`, `VICTORY_BATCH_FIT` and `VICTORY_TEXTURE_DEAD_SWEEP` (each keeps its own `=0`; the level-of-detail feedback is not in it). Read at start. Not part of the fluid mode until the pilot rows (tasks/vram3.md) say what it costs. |
| `VICTORY_SCRATCH_SHARE` | off (`VICTORY_VRAM_LEAN=1` turns it on) | flag |  |  |  | (perf/vram3) The host lists that clamp indirect executions no longer own, for as long as they live, a device-local buffer for the places of their batches of clamped records (128 KiB a buffer) and one for the card's copy of their indirect-work budget (64 KiB as committed): the lists of a queue type share eight buffers of each kind (`host/shared_args.rs`), a list takes its group's buffer in the common state before its first clamp and leaves it so when it closes, so the lists of a group take turns (a transition waits for the earlier uses of the resource). A list with more than 128 batches in a recording gets private buffers for the rest. Est. 575 + 109 MB of the card given back at the end of a fluid-mode run (4,601 and 1,751 buffers). The risk is a stall: a list's first clamp waits for the executions of the lists of its group before it. Read at start. |
| `VICTORY_BATCH_FIT` | off (on with `VICTORY_SCRATCH_SHARE`, and with `VICTORY_VRAM_LEAN=1`) | flag |  |  |  | (perf/vram3) A list's own scratch buffer of batch places holds four batches (64 KiB, what the system gives a committed buffer anyway) instead of eight (128 KiB): the same bytes for a list with a multiple of four batches, 64 KiB less for the others. Read at start. |
| `VICTORY_POOL_QUIET_S` | 10 | number |  |  |  | (perf/vram3) Seconds the pool of texture blocks must have made no block before `VICTORY_POOL_COMPACT=1` begins to empty one. At world entry a block is made every few seconds for a minute and a half, so the compaction starts when the textures' peak is over; a lower number gives the slack back while the card is at its fullest, at the price of remaking textures while more are still coming. |
| `VICTORY_TEXTURE_DEAD_SWEEP` | off (`VICTORY_VRAM_LEAN=1` turns it on) | flag |  |  |  | (perf/vram4, VRAM4 cut 4b) Once a second the sweep looks at 1,024 title textures (the next ones at the next second) and lets go the host copy of a placed texture whose title memory is no longer mapped (its first page is not committed at two looks 5 s apart), that the title fills, that nothing asked for in 2 s and 4 frames, and that only its title texture holds (no list not yet reset, no descriptor slot): `let_go_idle` keeps such a copy ten minutes while the card is under 88 % of its budget. The next use makes the copy again and uploads it from title memory. Est. 180 MB of the card (VRAM3: 182 MB at +300 s). The census line `vram census, dead sweep` counts what went. Read at start. |
| `VICTORY_LOD_FEEDBACK` | off | flag | yes |  |  | (perf/vram4) The shaders note the level of detail each texture is sampled at: after a sample of a 2D, array, cube or 3D texture, in the frames a window is open (`VICTORY_MINLOD_EVERY`, user-data word `USER_LOD_WINDOW`), the least level (eighths, `CalculateLevelOfDetail` for implicit derivatives, the level operand for a sample at a level, 0 for gathers, gradients and compute samples) is taken with an atomic minimum, one per wave, into a root UAV `u248` at the texture's heap slot (4 MB of the card, `lodfeed.rs`); a pixel shader with no discard of the program's and no depth, coverage or stencil output is declared `[earlydepthstencil]` so the unordered view does not move its depth test after it; the others keep the late test (the cost to measure). Read when a program is translated. |
| `VICTORY_TEXTURE_MINLOD` | off | flag |  |  |  | (perf/vram4) With `VICTORY_LOD_FEEDBACK=1`: sets floors. A placed texture made level by level that shaders were seen to sample, in 4 of the last 6 windows, at no level within `VICTORY_MINLOD_MARGIN` of a floor above level 0 gives up the levels below the floor (at most 3, only where it gives back 256 KiB of tiles: the levels go back to the pool, the views start above them; a whole host copy, one not made level by level, is taken out and made again level by level starting at the floor, twice at most); one window that finds a sample within the margin of the floor lowers it at once and the texture is uploaded again. A texture no note names is never judged. Without it only the census line `vram census, lod feedback` is made. Read at start. |
| `VICTORY_MINLOD_EVERY` | 16 | number |  |  |  | (perf/vram4) Frames between two windows of the level-of-detail feedback (4 to 600): a window is one frame, read back a few frames later. |
| `VICTORY_MINLOD_MARGIN` | 2 | number |  |  |  | (perf/vram4) Levels a floor keeps above the least level seen sampled (0 to 6): the level a sample is noted at is the sampler's before its anisotropic choice, which reaches more detailed levels along a slanted surface. |
| `VICTORY_VRAM_TARGETS` | off | flag |  |  |  | (perf/vram3, census) The `vram census` also walks the title's textures every five seconds (a few ms) and says how many render targets, depth and unordered access host copies there are, how many lie in title memory that another one's does (the title overlays such textures in time on the console; each has memory of its own here), what one allocation for each cluster would give back, and how many have not been asked for in 10, 30 and 60 s. The line `vram census, textures on the tail` (always on) counts the textures that show a lower mip because the card had no room, now. |
| `VICTORY_BARRIER_LOOK` | off | flag |  |  |  | Reads the title's barrier groups and counts which need a wait for earlier shader writes. |
| `VICTORY_BARRIER_TEST` | off | text |  |  | diag | Timing experiment: leaves out barrier waits for groups, indirect passes or both (values groups, indirect, both). |
| `VICTORY_BINDLESS_CENSUS` | off | path |  |  |  | Tool (`translate`): appends a line for each program that has table entries only windows read (`VICTORY_BINDLESS_BUFFERS`). |
| `VICTORY_BINDLESS_HOST` | 0 | number |  | live |  | The host's side of `VICTORY_BINDLESS_BUFFERS`: 1 writes the window of each buffer view beside the view (a table of windows is made for shaders translated with the switch whatever the level); 2 also leaves unmade, in the tables made for a draw, the views its program reads through windows alone. |
| `VICTORY_BIND_CACHE` | on (=0 turns off) | flag |  |  |  | Skips re-setting render targets and depth on the host list when they are unchanged. |
| `VICTORY_BOOK` | on (=0 turns off) | flag |  |  | diag | Keeps a record of the title's memory objects to explain device faults; 0 keeps none. |
| `VICTORY_BUFFER_NAN` | off | text |  |  | diag | (integ/validation-23, diag) Scans buffers the watched compute programs write for NaN and infinities: `all` or `@<list file>`. |
| `VICTORY_BUFFER_NAN_EVERY` | 5 | number |  |  | diag | (integ/validation-23, diag) Scan every Nth frame. |
| `VICTORY_BUFFER_NAN_MAX` | 4000 | number |  |  | diag | (integ/validation-23, diag) Most watched dispatches scanned. |
| `VICTORY_BUFFER_PROBE` | off | list |  |  |  | Hex addresses of title buffers whose title memory and copy contents are logged now and then. |
| `VICTORY_BUFFER_SNAP` | on (=0 turns off) | flag |  | live |  | The asks that find a title buffer's copy made already are answered from a flat sorted copy of the table of buffers, with no lock (the walk of the map for the buffer, nearest of 64 first); same copy. |
| `VICTORY_BUFFER_WHOLE` | off | list |  |  |  | Hex addresses of title buffers taken whole from title memory at every refresh (experiment). |
| `VICTORY_BUS_USE` | off | flag |  |  |  | Counts what the lists' commands bind of title memory by where the copy lies for the card (a title buffer or a window; on the card, in the PC's memory, or title memory in place) and the shader writes declared into it, and says per frame, every ~5 s, how many MB of ranges lie off the card and what those bytes would cost at the bus's rate (PCIe 3.0 x8 at 6 GB/s) as a scale: the data to tell whether the card's "state" inflation of the working time is the shaders reading memory over the bus (perf/gpu5). With `VICTORY_CARD_SPANS=2` the laps also print the title lists that took most by what they bind (a hash of their pipelines' names, joinable with the same line of a `VICTORY_GPU_TIMING=1` run). |
| `VICTORY_BURY_LAG` | 64 (16 on a PC with 32 GiB or less) | number |  |  |  | Submissions that must finish before a released object or reset host list is dropped. |
| `VICTORY_BINDLESS_BUFFERS` | off | flag | yes |  |  | A program reads the SRV of a descriptor table as raw dwords through the host's window of its heap slot when there is one (`VICTORY_BINDLESS_HOST`), else through its view. |
| `VICTORY_BVH_BOUNDS` | on (=0 turns off) | flag | yes |  |  | Keeps the ray-structure builder's view accesses near their views and ignores impossible header sizes. |
| `VICTORY_BVH_BUILDER` | off | flag |  |  |  | Runs the title's ray-tracing structure builder on the host; otherwise its dispatches are dropped. |
| `VICTORY_BVH_FENCES` | on (=0 turns off) | flag | yes |  |  | Puts the structure builder's buffer atomics between two fences. |
| `VICTORY_BVH_MISS` | off | flag | yes |  |  | Every ray-tracing node test misses without reading the node, while the structure builder is off; the programs that walk structures then read no title memory. |
| `VICTORY_BVH_CARD_MB` | 640 (128 to 4096) | number |  |  |  | With `VICTORY_BVH_LEAN`: the card's share for the builder's arenas, in megabytes. A hard limit: the pages past it are in the PC's memory. |
| `VICTORY_BVH_LAZY` | off | flag |  | live |  | With `VICTORY_BVH_LEAN` and the builder: a range the builder was given to write is looked at (title memory against the arena) only for the pages never taken; the sweep looks at the others in turn. |
| `VICTORY_BVH_LEAN` | off | flag |  |  |  | The builder's arenas have tiers: a share of the card (`VICTORY_BVH_CARD_MB`, guaranteed: the directory and the first pages are on the card whatever the layer's budget says), the rest in the PC's memory; dynamic pages first; the compacted sizes are predicted unless `VICTORY_BVH_SIZES` says another; a line of what the tiers did every ten seconds. Needs `VICTORY_BVH_BUILDER=1`. |
| `VICTORY_BVH_PAGING` | off | flag |  |  |  | With `VICTORY_BVH_LEAN` and `VICTORY_BVH_PROBE=1` (both named at the start; one queue, enhanced barriers): pages move between the tiers by use (`bvhres.rs`). |
| `VICTORY_BVH_PROBE` | off | flag | yes |  |  | See the cache key table: the reference bit in a directory entry, for `VICTORY_BVH_PAGING`. |
| `VICTORY_BVH_QUARANTINE` | off | flag |  |  |  | Keeps what the structure builder's stages store in host copies, not copied back to title memory. |
| `VICTORY_BVH_SIZES` | off | text |  |  |  | How compacted structure sizes the title reads are handled: off, wait, predict or both. |
| `VICTORY_BVH_SIZES_WAIT` | off | flag |  |  |  | Older switch: waits on the card for every compacted-size ask; same as VICTORY_BVH_SIZES=wait. |
| `VICTORY_BVH_TRACE` | off | flag |  |  | diag | Logs the sizes the structure builder is asked for and when title memory has them. |
| `VICTORY_CACHE_DIR` | `victory-data\cache` beside the game's folder | path |  |  |  | Folder for the shader and other caches (and the patched game image); overrides the config file's cache_dir. |
| `VICTORY_CAPTURE` | off | path |  |  | diag | Folder where frames are captured, the base for most VICTORY_CAPTURE_* settings. |
| `VICTORY_CAPTURE_BUFFER_WORDS` | off (0) | number |  |  | diag | Lists non-zero dwords of raw title buffers, and of buffer views (shader and unordered access) of that many bytes or fewer, in the frame listing. |
| `VICTORY_CAPTURE_CBV` | off | list |  |  | diag | Program hashes whose constant buffers the frame listing prints whole. |
| `VICTORY_CAPTURE_CBV_WORDS` | off (0) | number |  |  | diag | Also prints the first n words of constant buffers as hex in the frame listing. |
| `VICTORY_CAPTURE_FRAMES` | off | list |  |  | diag | Comma-separated frame numbers to capture, besides the power-of-two frames. |
| `VICTORY_CAPTURE_LEVELS` | off | flag |  |  | diag | At a captured frame lists textures made level by level whose levels are missing tiles. |
| `VICTORY_CAPTURE_MIN_OPS` | 5000 | number |  |  | diag | Fewest operations a capture window must hold to count as whole frames. |
| `VICTORY_CAPTURE_REQUIRE` | a built-in list of one program hash | list |  |  | diag | Program hashes the capture window must contain to be accepted. |
| `VICTORY_CAPTURE_TRIGGER` | off | path |  |  | diag | File whose appearance opens an operations capture window; the file is deleted. |
| `VICTORY_CAPTURE_UAVS` | off | flag |  |  | diag | Saves the noted unordered-access buffers at the captured frame. |
| `VICTORY_CAPTURE_WINDOW` | 4 | number |  |  | diag | Presents an operations capture window lasts after the trigger. |
| `VICTORY_CAPTURE_WORLD` | off | flag |  |  | diag | Also captures the 2nd and 6th frames after the first frame of 500 draws or more. |
| `VICTORY_CAPTURE_WORLD_ALSO` | off | list |  |  | diag | More frame offsets counted from the first world frame to capture. |
| `VICTORY_CARD_ACCOUNTING` | off | flag |  |  |  | Logs an accounting line of the card's memory use when the texture queue finds no room. |
| `VICTORY_CARD_ALL` | off | flag |  |  |  | Makes every title buffer's host copy live in the card's memory, with no minimum size. |
| `VICTORY_CARD_AWAKE` | on, 1 (turns = by turns, idle = only while the card has nothing of ours to run) | text |  | live |  | Keeps the card's clocks up between submissions; turns alternates on and off for comparison; idle sends the loop only while the card is idle by its clock; in `VICTORY_AB` it is a switch of its own. |
| `VICTORY_CARD_AWAKE_IDLE` | off | flag |  | live |  | With `VICTORY_AB`: the awake loop is sent only while the card has run everything sent to it, in the phases with its bit. |
| `VICTORY_CARD_AWAKE_ITERS` | 400000 | number |  | live |  | Iterations of one dispatch of the awake loop (about 2 ms at 400,000); longer dispatches are sent less often. |
| `VICTORY_CARD_BIG_FIRST` | on (=0 turns off) | flag |  | live |  | Big title buffer copies come first: the texture queue keeps room free for them. |
| `VICTORY_CARD_BUFFERS` | on (=0 turns off) | flag |  |  |  | Keeps host copies of big title buffers in the card's own memory instead of the PC's. |
| `VICTORY_CARD_BUFFERS_MB` | derived from VRAM budget (512, 2048 or a quarter of it up to 8192) | number |  |  |  | Most MiB of title buffer copies kept in the card's memory. |
| `VICTORY_CARD_BUFFERS_MIN_KB` | 64 | number |  |  |  | Smallest title buffer in KiB that gets a host copy in the card's memory. |
| `VICTORY_CARD_BUFFERS_MIN_MB` | derived from VRAM budget (16, 4 or 1 MiB) | number |  |  |  | Smallest title buffer in MiB that gets a host copy in the card's memory. |
| `VICTORY_CARD_GAPS` | off | flag |  |  |  | Diagnostics exe: with the stamps of `VICTORY_CARD_SPANS=1` (it turns them on), tells what the stamps line's "idle between them" is made of, by the card's stamps against the CPU's own times of the calls of `ExecuteCommandLists`: our sync lists running (sends up and hash passes, which stand outside the bracket), the card with nothing handed over yet, the CPU inside the call, and work handed over and not begun (the idle with work queued); and counts the waits queued on the drawing queue by site. |
| `VICTORY_CARD_HASH_LEN` | on (=0 turns off) | flag |  |  |  | Hashes only the title buffer's own length for a card copy; 0 hashes the whole buffer. |
| `VICTORY_CARD_MEDIUM_KB` | 1024 | number |  |  |  | Size in KiB from which card copies get the big copies' margin and reserve. |
| `VICTORY_CARD_REHASH_RUNS` | on, 1 | flag |  |  |  | Hashes pieces sent up to a card copy in runs of touching pieces, once each. |
| `VICTORY_CARD_ROOM_FOR_BUFFERS` | on (=0 turns off) | flag |  |  |  | Keeps room in the card's budget for title buffer copies and gives up room of copies turned down. |
| `VICTORY_CARD_ROOM_FOR_TARGETS_MB` | 3072 (at most a quarter of the VRAM budget) | number |  |  |  | MiB of card memory the texture queue leaves free for render targets not yet made. |
| `VICTORY_CARD_SMALL_KB` | 256 (from 64 to 16384) | number |  |  |  | (perf/card1) With `VICTORY_CARD_SMALL_MB`: the largest title buffer, in KiB, whose card copy counts in the small buffers' budget. |
| `VICTORY_CARD_SMALL_MB` | 0 (off) | number |  |  |  | (perf/card1) A card budget of its own, in MiB, for the small title buffers' copies (up to `VICTORY_CARD_SMALL_KB`), added to the cap of `VICTORY_CARD_BUFFERS_MB` and not counted against it: the big copies that come first take the cap, and the 3,312 buffers of 64 KiB (207 MB, the title's tables and job lists, read by ~2,700 tiny dispatches a frame) no longer stay in the PC's memory for want of it. The texture queue keeps room for both. Decided once per buffer when its copy is made: read once, a process pair (not the in-process A/B). Off: the old check, bit for bit. |
| `VICTORY_CARD_SPANS` | off | text |  |  |  | Times the card's work on our submissions with timestamps around each submission (`1`); `2` adds a stamp behind every list of a submission (the card's time by kind of list: card steps, preludes, title lists, compare) and counts our own full waits by site. With `VICTORY_ASYNC_COMPUTE=2` the compute queue's submissions are stamped too (lists of the compute type, a ring of their own) and a line tells, per 100 ms, how long each queue worked and how long both at once (perf/gpu4). |
| `VICTORY_CARD_STEPS` | on, 2 (0 off, 1 constant buffers only) | number |  |  |  | Does submission steps that read title memory on the card in the flights' order, not on the CPU. |
| `VICTORY_CARD_WINDOWS_LINE` | 80 | number |  |  |  | Hundredths of the card's budget up to which a memory window's card side is made. |
| `VICTORY_CARD_WINDOWS_MB` | 0 (none) | number |  |  |  | Megabytes of title memory kept in card-side windows; 0 means none. |
| `VICTORY_CLEAR_UAV` | on (=0 turns off) | flag |  |  |  | Whether clears of unordered access views are done on the host. |
| `VICTORY_CLOSED_IDLE` | on (=0 turns off) | flag |  | live |  | Whether an idle host command list is kept closed instead of open as a reset leaves it. |
| `VICTORY_CLZERO_ASK` | off | flag |  |  |  | =1 asks every time instead of remembering the answer for the trapped instruction. |
| `VICTORY_COLD_START` | on (=0 turns off the group below) | flag |  |  |  | The cold-start behaviour of the pipeline workers and the progress line, caption and panel line (`pipeline/cold.rs`); each member keeps its own switch. |
| `VICTORY_COMMITTED_QUERY` | off | flag |  |  |  | =1 asks VirtualQuery whether memory is committed instead of using cheaper tracking. |
| `VICTORY_COMPARE_AVX` | on (=0 turns off) | flag |  |  |  | Compares memory with 256-bit loads where the processor has AVX2. |
| `VICTORY_COMPUTE_WAIT_MS` | 120000 | number |  |  |  | Milliseconds a compute pipeline may be waited for before the draw is dropped. |
| `VICTORY_CONFIG` | n/a | path |  |  |  | Path of the configuration file, else ./victory.toml. |
| `VICTORY_COPIES_IN_PLACE` | on (=0 turns off) | flag |  |  |  | Buffer copies are done on the card at their place in the list. |
| `VICTORY_COPY_ASK` | off | flag |  |  |  | =1 asks first whether the copy destination is committed memory. |
| `VICTORY_COPY_BESIDE` | off | flag |  | live |  | Copies of title memory put bytes beside the write guards. |
| `VICTORY_COPY_MODE` | guarded copies | text |  |  |  | How title copies run: guarded (default), plain, or none. |
| `VICTORY_COPY_OVER_TITLE` | on (=0 turns off) | text |  |  |  | First copy into a title texture zeroes or uploads what unwritten parts hold. |
| `VICTORY_CRASH_SAVE` | n/a | list |  |  |  | Hex rva:len ranges of title memory written to files on a crash. |
| `VICTORY_CRIT` | off | text |  |  |  | The critical path of each frame, stamped: the title's present and submissions, the translators, the lane, the card's completions and the host's present, and the lane's own phases (where its time goes inside a frame: choosing an entry, the submission lock, planning, the sweep, the write-watch asking, refreshes, steps, snapshots, the card's copies, the heaps' records, the send, settles, the present's record, the swap chain's call, the frame meter; columns `lp_<name>_us` and `lpw_<name>_us`, the part spent waiting, and a `lane phases` line), per frame in a ring (a few atomic stores each); a summary line every 5 s (which side bound the frames, what their period is made of, the slack of the others) and, when the value is a path, `<path>.frames.csv` and `<path>.events.csv` for `crit-read.py`. `=1` the lines only. Turns the lane's wait counters and the title's import wrappers on. |
| `VICTORY_CRIT_ASIDE` | on with the trace (=0 turns off) | flag |  |  |  | The trace's collector (`crit::line`: closes the frames of the last second, walks them, writes the two files, says the summary lines) is run by a thread of its own, not by the lane inside the frame meter's lines (spike1: work on the lane in the frames the trace is stamping; with `=0` its cost is the phase `crit_line`). `=0` runs it on the lane as a phase (`crit_line`), as the traces before spike1 did. |
| `VICTORY_CUT_WAITS` | on (=0 turns off) | flag |  |  |  | Cuts lists into host lists at their waits for memory values. |
| `VICTORY_CUT_WRITES` | off | flag |  |  |  | =1 also cuts lists at writes of query results and the like. |
| `VICTORY_D3D12_BACKGROUND` | off | flag |  |  |  | =0 switches off the D3D12 runtime's background shader work. |
| `VICTORY_D3D12_DEBUG` | off | flag |  |  |  | Turns on the D3D12 debug layer so refused pipelines carry its messages. |
| `VICTORY_D3D12_DRED` | off | text |  |  | diag | Turns on device-removed data; light and faults select lighter or fault modes. |
| `VICTORY_D3D12_GBV` | off | flag |  |  | diag | Turns on GPU-based validation of the debug layer. |
| `VICTORY_D3D12_WARP` | off | flag |  |  | diag | Uses the software adapter so wild shader accesses crash the process. |
| `VICTORY_DATA_DIR` | `victory-data\data` beside the game's folder | path |  |  |  | Directory for the data files (per title id: storage, saves, the title's temporary folder, `crashes.log`); overrides the config file's data_dir. A warning is logged if the saves land on the system drive. |
| `VICTORY_DECLARE_ONCE` | on (=0 turns off) | flag |  |  |  | A frame's dispatches are declared once for deferred GPU writes. |
| `VICTORY_DEPTH_TWINS` | on (=0 turns off) | text |  |  |  | Makes extra depth and stencil twin views of typeless textures. |
| `VICTORY_DESC_WHY` | off | flag |  |  |  | Prints a debug line to stderr about descriptor lane handling during translation. |
| `VICTORY_DIRECT_WRITES` | on (=0 turns off) | flag |  |  |  | Writes to title memory go directly instead of the earlier way. |
| `VICTORY_DISPLAY_MODE` | 3840x2160 | text |  |  |  | WxH display size reported to the title. |
| `VICTORY_DRIVER_CACHE` | off | text |  |  |  | =off turns the driver's and runtime's shader caches off for this process. |
| `VICTORY_DROP_EARLY` | off | flag |  | live |  | Leaves out calls that only feed dispatches the host drops. |
| `VICTORY_DSP_CONVOLVE` | off | flag |  | live |  | Computes the audio DSP's mono 1024-frame convolutions from the title's impulse responses (TVs, phone calls, reverb). |
| `VICTORY_DSP_CONVOLVE_CHECK` | on (=0 turns off) | flag |  |  |  | Whether a response is checked to be in the layout read (windows agree with their neighbours in time) before it is used; `=0` takes it as it is. |
| `VICTORY_DSP_CONVOLVE_GAIN` | 2.0 | number |  | live |  | Scale of the computed convolutions (the PR picked 2 by ear; the hardware's own scaling is not known). |
| `VICTORY_DSP_CONVOLVE_SIMD` | on (=0 turns off) | flag |  |  |  | Whether the convolution runs the code compiled for AVX2 where the machine has it. |
| `VICTORY_DSP_IR_DUMP` | n/a | path |  |  |  | Directory where the first 16 audio streams' impulse responses are saved. |
| `VICTORY_DSP_REVERB` | off | flag |  | live |  | Runs convolution audio streams through a stand-in algorithmic reverb. |
| `VICTORY_DSP_REVERB_LAYOUT` | off | text |  |  |  | =interleaved selects the interleaved layout for the stand-in reverb streams. |
| `VICTORY_DSP_REVERB_LEVEL` | 1.0 | number |  | live |  | Output level of the stand-in reverb. |
| `VICTORY_DSP_REVERB_RT60` | 2.0 | number |  |  |  | Reverb tail time of the stand-in reverb in seconds. |
| `VICTORY_DSTORAGE_HALF` | off | flag |  |  |  | =1 submits storage requests in halves as the PC library does. |
| `VICTORY_DSTORAGE_IO` | handles | text |  |  |  | How storage files are read: one, handles, overlapped or direct. |
| `VICTORY_DSTORAGE_LOG` | off | path |  |  |  | File that receives a line for every storage streaming request. |
| `VICTORY_DSTORAGE_RETRIES` | 12 | number |  |  |  | Times a failed write to title memory is retried before the request fails. |
| `VICTORY_DSTORAGE_STAGING_MB` | 256 | number |  |  |  | Floor in megabytes for the staging buffer size the title sets. |
| `VICTORY_DSTORAGE_TRACE` | 0 (off) | number |  |  |  | Level of the storage streaming trace; 0 is off. |
| `VICTORY_DUMP_CONTAINERS` | off | path |  |  |  | Folder where every translated shader container is also written. |
| `VICTORY_DUMP_MATCH` | n/a | text |  |  |  | dir;text list: dumps containers whose line holds one of the texts. |
| `VICTORY_DUMP_PRECOMPILED` | off | path |  |  |  | Folder where precompiled pipeline calls from the title are dumped. |
| `VICTORY_DUMP_PRECOMPILED_MAX` | 4000 | number |  |  |  | Most dumps written by VICTORY_DUMP_PRECOMPILED. |
| `VICTORY_DUMP_TARGETS` | off | text |  |  |  | Saves render targets of captured frames; =stats writes only statistics. |
| `VICTORY_DXIL` | n/a | path |  |  |  | Path of the DXIL validator library used to check emitted shaders. |
| `VICTORY_DYNAMIC_CHUNK` | off (0) | number |  | live |  | A list takes a run of this many dynamic view slots (2 or more, at most 1,024) for several tables it makes afresh and hands them out of it, while the heap has more than an eighth of its dynamic slots free: one search of the heap a run in place of one a table. The run is given back with the list. |
| `VICTORY_DYNAMIC_SLOTS` | computed (254976 on a capped host heap, else up to 1<<20) | number |  |  |  | Number of dynamic descriptor slots added to host view heaps. |
| `VICTORY_EARLY_ALL` | off | flag |  |  |  | =1 starts every title pipeline compiling at creation. |
| `VICTORY_EARLY_TEXTURES_MS` | 12 | number |  |  |  | Milliseconds per frame the early texture upload pass may take. |
| `VICTORY_EFFICIENCY_MODE` | off | flag |  |  |  | =1 leaves the system its choice of efficiency mode for the process. |
| `VICTORY_EMIT_DUMP` | n/a | path |  |  |  | Directory where emitted shaders and validator reports are dumped. |
| `VICTORY_EXACT_BACK` | on (=0 turns off) | flag |  |  |  | Writes back only the changed bytes of a range instead of the whole stretch. |
| `VICTORY_F16_NEAREST` | 2 since integ/validation-24 (off before; `=0` off, `=1` scalar ops) | level | yes |  |  | Rounds 16-bit float results to nearest, as the console does (2 also covers mixed and packed ops). |
| `VICTORY_F32_FTZ` | on since integ/validation-24 (off before; `=0` off) | flag | yes |  |  | Asks the driver for the console float mode: 32-bit denormals flushed to zero (shader model 6.2). |
| `VICTORY_FAIL_DUMP` | n/a | path |  |  |  | Directory where the first containers of each failure reason are dumped. |
| `VICTORY_FAST_CORES` | 2 | number |  |  |  | Stage of asking the system to put threads on fast cores; 0 none, 1, 2. |
| `VICTORY_EPOCH_TARGETED` | off | flag |  | live |  | The readiness notes of a list hold by the textures they depend on and a global epoch (`host/gens.rs`) instead of one epoch every change moves. |
| `VICTORY_FAULT_AROUND` | 0 (off) | number |  | live |  | A write fault opens, with its block, up to n-1 hot blocks beside it (opened by a fault this frame or the last) in one change of protection; 1 only batches the blocks an opening has; at most 64. |
| `VICTORY_FAULT_BOOK` | off | path |  |  | diag | File that receives the fault book's report of blocks and timing. |
| `VICTORY_FAULT_BOOK_AT` | 150,210,270 | list |  |  | diag | Seconds after start at which the fault book is written. |
| `VICTORY_FAULT_SPIN` | 0 (off) | number |  | live |  | Microseconds (at most 1000) a title thread in the write-fault handler looks for a busy guard stripe before it sleeps on it. |
| `VICTORY_FAULT_WAIT` | 0 (off) | number |  | live |  | Microseconds (at most 2000) a title thread in the write-fault handler looks at its block, in place of the busy guard stripe, for another thread to open it. |
| `VICTORY_FETCH_CHECK` | off | flag |  |  |  | =1 checks fetched pieces by hash against what a flight ended with. |
| `VICTORY_FETCH_TRIM` | off (on when VICTORY_RAM_LEAN is 1 or 2) | flag |  |  |  | Shrinks the fetch buffers again when a minute never needed a quarter. |
| `VICTORY_FILL_TITLE` | off | flag |  |  |  | =1 treats small fills of title memory as title data. |
| `VICTORY_FIRSTLANE_OWN` | off | flag | yes |  |  | =1 takes the host wave's own first lane in wave-wide first-lane reads. |
| `VICTORY_FIRST_HALF` | on (=0 turns off) | flag | yes |  |  | Removes first-half interpolants only the second half reads before lowering. |
| `VICTORY_FOLD_VIEWS` | off | flag | yes | live |  | Folds view heap indexing into raw user data in draws and shaders. |
| `VICTORY_FOOTPRINT_STATS` | off | flag |  |  |  | Runs the store footprint analysis on every program and prints stats to stderr. |
| `VICTORY_FRAME_BUDGET` | on (=0 turns off) | flag |  | live |  | The most a title frame waits for host pipelines, all threads and kinds together (`VICTORY_FRAME_BUDGET_MS`): past it the draw or dispatch whose pipeline is not made is dropped at once and the frame goes on (log line `frame proceeded without pipeline`). Added by `fix/wdog2`. |
| `VICTORY_FRAME_BUDGET_MS` | 5000 | number |  |  |  | Length of that window in ms, from the first wait of a title frame (`0`: as the switch off). |
| `VICTORY_ROOM_BOUND` | on (=0 turns off) | flag |  |  |  | Bounds the waits for new card memory and for our own threads (see the first table). |
| `VICTORY_ROOM_GOVERN` | on (=0 turns off) | flag |  |  |  | Lowers the budget the layer counts against while a wait for new card memory runs out or a `MakeResident` takes 300 ms or more (see the first table). |
| `VICTORY_ROOM_WAIT_MS` | 500 | number |  |  |  | The bound of a wait for new card memory (`MakeResident`, the mapping round trip), in ms; `0`: unbounded. |
| `VICTORY_SYNC_WAIT_MS` | 2000 | number |  |  |  | The bound of a wait of a title thread for the lane's line (a present, room, a drain) and for landings, in ms; `0`: unbounded. |
| `VICTORY_FRAME_STATS` | on (=0 turns off; a file name also writes every frame there) | text |  |  |  | Says the time of each presented frame every 5 s: p50, p95, p99, max, the frames over 100, 200 and 500 ms; given a file, also one line of time (ms since 1970) and frame time for every frame. |
| `VICTORY_FULL_CARD_PASS` | on (=0 turns off) | flag |  |  |  | Texture pass puts back every slot needing a new host copy. |
| `VICTORY_FUSE_DISPATCH` | off | flag | yes |  | key (text) | `1`: compute programs are translated in the form of a member of a run of dispatches (they read user data and group id from a record of a table, the root CBV `SLOT_FUSE`); a run of one when nothing joins. Off: the emitted code is the same as without the switch (checked on the corpus, integ/validation-26). |
| `VICTORY_FUSE_RUNS` | off | flag |  | live |  | Needs the programs translated with `VICTORY_FUSE_DISPATCH=1`: the dispatches of one program that follow one another are one table and one dispatch of all their groups (`draw/fuse.rs`). |
| `VICTORY_GAME_DIR` | n/a | path |  |  |  | Directory of the title's files. |
| `VICTORY_GPU_LOAD_MS` | 0 (off) | number |  |  |  | Milliseconds of artificial card load added per frame. |
| `VICTORY_GPU_RO_CHECK` | off | flag |  |  |  | Verification for `VICTORY_GPU_RO_SKIP`: declares full ranges and warns if the compare finds a changed piece in title memory the title asked for GPU-read-only. |
| `VICTORY_GPU_RO_SKIP` | off | flag |  | live |  | Leaves the pages the title asked for with read-only GPU protection (`PAGE_GRAPHICS_READONLY/EXECUTE/EXECUTE_READ`) out of the ranges shaders are declared to write (the CPU constant ring at the head of the big heap): fewer fills, merges and flight waits. Port of Mikael Jarvinen's VIctory-NVIDIA #1014 (+16% fps on a 3080, one run per arm). |
| `VICTORY_GPU_TIMING` | off | flag |  |  | diag | Timestamps each noted command and reports card time by command. |
| `VICTORY_GPU_TIMING_FILE` | n/a | path |  |  |  | File that receives the table of card time by title queue. |
| `VICTORY_GROUP_SKIP` | off | flag |  |  |  | =1 leaves the barrier wait out for groups that do not need it. |
| `VICTORY_GROUP_SYNC` | 2 (every barrier waits) | number | yes |  |  | Which group barriers wait for the whole group: 0 none, 1 title's only, 2 all. |
| `VICTORY_GUARD_ASK` | off | flag |  |  |  | =1 asks the guard sets every time instead of remembering. |
| `VICTORY_GUARD_CHUNK` | 0 (off) | number |  |  |  | Blocks per call while a guard lock is held; 0 means one call. |
| `VICTORY_GUARD_HOLES` | on (=0 turns off) | flag |  |  |  | Guard range walk looks past holes instead of the first address only. |
| `VICTORY_GUARD_HANDOFF` | 0 (off) | number |  | live |  | Microseconds (at most 5,000) a helper that lets go of the guards' stripes between two runs of blocks waits for the threads that want them to take them first. |
| `VICTORY_GUARD_HOT` | off | number |  | live |  | Milliseconds a block that a write fault opened in each of the last 3 frames stays open (counted written at each asking), instead of the 3 ms of `VICTORY_GUARD_REST` (0 to 2000). |
| `VICTORY_GUARD_PIN` | 0 (off) | number |  | live |  | Frames (at most 600) a block that a write fault opened in each of the last 3 frames, and whose page has another view, stays open after its last fault, while it is asked about at most `VICTORY_GUARD_PIN_NOTES` (6, read once) times a frame; `VICTORY_GUARD_PIN_ALL=1` (read once) pins blocks with no other view too. |
| `VICTORY_GUARD_REST` | on, 3000 (=0 turns off) | number |  | live |  | Microseconds guard takers rest; value must be above 1. |
| `VICTORY_GUARD_SHARDS` | 0 (one lock) | number |  | live |  | Number of stripes the write guards are divided in, at most STRIPES. |
| `VICTORY_HALF_EXIT` | on (=0 turns off) | flag | yes |  |  | Exchanging host waves clear their exchange dword when leaving a loop. |
| `VICTORY_HEAPS_EARLY` | on (=0 turns off) | flag |  | live |  | Asks for a descriptor round ahead of a submission's preparing (on by default since integ41d, LEV41-SCR; in `VICTORY_AB` the A phase is off and the B phase on). |
| `VICTORY_HEAP_PASS_ASIDE` | on (=0 turns off) | flag |  |  |  | Heap pass is done aside where possible instead of where needed. |
| `VICTORY_HEAP_RECHECK` | on (=0 turns off) | flag |  |  |  | Uploaded textures are looked at again for changes. |
| `VICTORY_HEAP_RECHECK_EVERY` | off | number |  |  |  | Frames between looks at an uploaded texture; diagnostic. |
| `VICTORY_HEAP_SPARSE` | off | flag |  |  |  | Per-slot arrays of host view heaps take memory only for used slots. |
| `VICTORY_HEAP_SPREAD` | on (=0 turns off) | flag |  |  |  | Spreads the looks at heap slots over passes, each slot every sixteenth. |
| `VICTORY_HEAP_FENCE` | off | flag |  | live |  | The card's queue, not the submitting thread, waits for the heaps' records of a submission sent ahead (a fence the heap-sync thread signals); a round is also asked for as the submission comes into the line. |
| `VICTORY_HEAP_PRIVATE` | off | flag |  | live |  | The placed shader-visible descriptor heaps are made private write-watched memory in place of their views as soon as the title makes them, so the title's threads take no write faults on the heap. |
| `VICTORY_HEAP_ROUND` | 16 | number |  | live |  | Passes after which every buffer slot of the view heap is looked at again for no write. |
| `VICTORY_HEAP_SYNC` | on (=0 turns off) | text |  |  |  | Whether descriptor heaps are synced; =all mirrors every new record at once. |
| `VICTORY_HEAP_SYNC_ASIDE` | on (=0 turns off) | flag |  |  |  | Heap sync is done beside the rest of the preparing. |
| `VICTORY_HEAP_SYNC_BACKOFF` | 2 | number |  | live |  | Doublings of the wait between early sync rounds after quiet rounds. |
| `VICTORY_HEAT` | off | flag |  | live |  | Moves copies of title memory between the PC's memory and the card's at run time by what the lists bind of them (perf/gpu6): a thread looks every `VICTORY_HEAT_EVERY_MS` at the bytes each copy was bound for per frame, makes a copy with a card side of the hottest copies that have none (buffers left out by the cap, windows outside buffers), fills it from title memory ahead in the ranges bound and swaps it into the tables, and gives back cold ones. Only copies no shader is declared to write move. A governor decides every move: the card's use may not pass `VICTORY_HEAT_LINE` percent of the layer's budget (the system's less what DLSS and frame generation keep) less `VICTORY_HEAT_MARGIN_MB`, the textures keep `VICTORY_HEAT_TEX_KEEP_MB` over the floor under which they get no level, and the promoted bytes stay under `VICTORY_HEAT_MB`; a refused move is counted. Live in the A/B: off, the next pass puts back what it promoted. The heat line (every ~5 s) says moves, refusals by reason, the card's use against the line, and what is hot and cannot move (pair with `VICTORY_BUS_USE=1`). |
| `VICTORY_HEAT_BIND_US` | 1 | number |  |  |  | What a bind of a range costs a frame besides its bytes, in microseconds, in the ranking of `VICTORY_HEAT` (the latency of the first loads of a pass). |
| `VICTORY_HEAT_COLD_S` | 10 | number |  |  |  | Seconds a copy on the card must go unbound before `VICTORY_HEAT` may give it back for a hotter one. |
| `VICTORY_HEAT_EVERY_MS` | 500 | number |  |  |  | Milliseconds between the passes of `VICTORY_HEAT` (50 to 60,000). |
| `VICTORY_HEAT_LINE` | 96 | number |  |  |  | The share of the layer's budget, in hundredths (50 to 100), that the card's use may reach with a promotion in it (`VICTORY_HEAT`). |
| `VICTORY_HEAT_MARGIN_MB` | 128 | number |  |  |  | Megabytes kept under that line (`VICTORY_HEAT`). |
| `VICTORY_HEAT_MB` | 256 | number |  |  |  | The most megabytes of card memory the copies promoted by `VICTORY_HEAT` hold at once. |
| `VICTORY_HEAT_MIN_SCORE` | 20 | float |  |  |  | The least microseconds a frame per MiB of card memory a copy must cost the bus to be promoted (`VICTORY_HEAT`). |
| `VICTORY_HEAT_MIN_US` | 8 | float |  |  |  | The least microseconds a frame, at the bus's rate, a copy must cost to be promoted (`VICTORY_HEAT`). |
| `VICTORY_HEAT_PER_TICK` | 8 | number |  |  |  | The most copies one pass of `VICTORY_HEAT` promotes (1 to 256). |
| `VICTORY_HEAT_SWAP` | on (=0 turns off) | flag |  |  |  | Lets `VICTORY_HEAT` give back cold copies that the first-come rule put on the card, to make room for hotter ones; off, only what it promoted itself. |
| `VICTORY_HEAT_TEX_KEEP_MB` | 256 | number |  |  |  | Megabytes the textures keep over the floor under which they get no level while `VICTORY_HEAT` promotes (their tail floor, `VICTORY_TEXTURE_TAIL_MB`). |
| `VICTORY_HEAT_TICK_MB` | 48 | number |  |  |  | The most megabytes one pass of `VICTORY_HEAT` promotes. |
| `VICTORY_HEAP_SYNC_EARLY` | 4 | number |  |  |  | Milliseconds between early heap sync rounds; 0 means none. |
| `VICTORY_HEAP_TEXTURES` | on (=0 turns off) | flag |  |  |  | Lets texture uploads use heap-placed textures during baking; =0 skips this path. |
| `VICTORY_HELD_LEVELS` | on (=0 turns off) | flag |  |  |  | Keeps host texture copies from the first mip level their views show, not whole. |
| `VICTORY_HELPER_OWN` | on (=0 turns off) | flag | yes |  |  | Pixel-shader helper lanes read their own value where the console reads the first lane's. |
| `VICTORY_HOLDER_INDEX` | off | flag |  | live |  | Finds the writers meeting a copy range through an address index instead of scanning. |
| `VICTORY_HOST_LDS_KIB` | off | number | yes |  |  | Tells the translator the host allows this many KiB of group shared memory (default 32). |
| `VICTORY_HOST_MAX_WAVE` | off | number | yes |  |  | Translate as for a host whose waves have at most this many lanes (for example 32). |
| `VICTORY_HOST_MESH_OUTPUT_KIB` | off | number | yes |  |  | Tells the translator mesh shaders may output this many KiB (default 32). |
| `VICTORY_HOST_RDNA` | off | flag | yes |  |  | Translate as for an AMD RDNA host (only the exact value 1 turns it on). |
| `VICTORY_HOST_WAVE` | off | number | yes |  |  | Same as the host max wave setting: translate for a GPU with waves of at most this many lanes. |
| `VICTORY_IMAGE_WATCH` | off | text |  |  | diag | Debug aid: watches named words at given offsets of the loaded image and reports changes. |
| `VICTORY_INDIRECT_BATCH` | on, 2 | number |  |  |  | How indirect clamps are batched: 0 each on its own, 1 and 2 batch (2 across dispatches). |
| `VICTORY_INDIRECT_CARD_BUDGET` | on (=0 turns off) | flag |  |  |  | Keeps the indirect-argument budget in card memory instead of CPU-mapped memory. |
| `VICTORY_INDIRECT_FOLD` | off | flag |  | live |  | Folds a run of indirect executions into one job. |
| `VICTORY_INDIRECT_LOOK` | off | flag |  |  |  | Notes indirect runs for inspection; also on when VICTORY_INDIRECT_RUNS=1. |
| `VICTORY_INDIRECT_REST` | off | flag |  |  |  | When one indirect record is oversized, the records after it are also dropped instead of still running. |
| `VICTORY_INDIRECT_RUNS` | off | flag |  |  |  | Makes consecutive indirect draws of a list one execution of all of them. |
| `VICTORY_INDIRECT_WIDE` | on (=0 turns off) | flag |  |  |  | Allows indirect dispatch counts up to 2^20 on AMD cards instead of 65535. |
| `VICTORY_INDIRECT_WINDOW` | on (=0 turns off) | flag |  |  |  | Clamps indirect buffers one window at a time. |
| `VICTORY_INPLACE` | off | number |  |  |  | Places windows of guest private memory as host heap buffers instead of copying (level 1 or 2). |
| `VICTORY_INPLACE_MB` | 4096 | number |  |  |  | Most guest memory in MiB that may be in place (locked) at once. |
| `VICTORY_INPLACE_PROBE` | off | number |  |  |  | Runs the in-place probe and memory census (1), and opens a guest part briefly (2). |
| `VICTORY_INPLACE_PROBE_MB` | 64 | number |  |  |  | Size in MiB of the memory the in-place probe tests (capped at 1024). |
| `VICTORY_JOIN_COPIES` | on (=0 turns off) | flag |  |  |  | Takes a copy step in a list along when joining list parts into one host submission. |
| `VICTORY_JOIN_LISTS` | 96 | number |  |  |  | Most lists that may be joined into one host submission. |
| `VICTORY_JOIN_PARTS` | on, 8 | number |  | live |  | How many list parts are joined into one host submission; 1 turns joining off. |
| `VICTORY_JOIN_RAMP` | off | flag |  | live |  | After a present, lets joined parts ramp up in number instead of taking the full count. |
| `VICTORY_JOIN_RAMP_FIRST` | 1 | number |  |  |  | With the join ramp on, how many parts the first submission after a present may join. |
| `VICTORY_JOIN_WAITS` | off | flag |  | live |  | Takes along a part behind a wait met in a way not seen before. |
| `VICTORY_JOIN_WIDE_MB` | off | number |  | live |  | Joins parts whose upload fills read up to this many MiB; 0 refuses such parts. |
| `VICTORY_KEEP_CHECK` | off | flag |  |  |  | Verifies what the snapshot keeping does not take and counts the misses. |
| `VICTORY_KEEP_FAST` | off | flag |  | live |  | Looks at a slot's kept resource without its lock when it is the same again. |
| `VICTORY_KEEP_FREED` | on (=0 turns off) | flag |  |  |  | Keeps freed scratch chunks instead of giving them back. |
| `VICTORY_KEEP_LOOP_SKIPS` | on (=0 turns off) | flag | yes |  |  | Keeps the early-outs and skips over loops in the translated shader. |
| `VICTORY_KEEP_REMARK` | on (=0 turns off) | flag |  |  |  | Re-marks snapshot copies as current again after they are used; =0 turns that off. |
| `VICTORY_KEEP_SHOWN` | 1 | number |  | live |  | When a slot gets a view of another texture: 0 show nothing, 1 keep a similar one, 2 any same-dimension one. |
| `VICTORY_KEPT_PARTIAL_FLUSH` | off | flag |  | live |  | A title copy flushes only the pending refreshes that read a page it writes; the others stay pending. |
| `VICTORY_KEEP_SNAPSHOTS` | on (=0 turns off) | flag |  |  |  | Keeps snapshots of declared memory ranges between submissions instead of taking each afresh. |
| `VICTORY_KEEP_SNAPSHOTS_MB` | 1024 | number |  |  |  | Megabytes of snapshots kept between submissions. |
| `VICTORY_KEEP_VIEWS` | on (=0 turns off) | flag |  |  |  | Keeps a replaced view alive until its use ends instead of nulling it at once. |
| `VICTORY_KEPT_SKIPS_WIDE` | on, safe classes at integ/validation-22 (=0 off, =all every class); off unless =1 or =all in integ/validation-23 | text | yes |  |  | Takes the kept loop skips in their wave-wide form (with VICTORY_KEEP_LOOP_SKIPS); a hang suspect, off in integ/validation-23. `=audited` (integ/validation-27, fix/defrag1, with the hang guard on): the form is audited as the program has it, then made wide. |
| `VICTORY_KEPT_SKIPS_ONLY` | off | text | yes |  |  | (integ/validation-27, fix/defrag1) With `VICTORY_KEPT_SKIPS_WIDE=audited`: the program tags (seven hex digits, comma list) the audited kept skips' form is taken for. Env only. |
| `VICTORY_KERN_CSV` | off | path |  |  |  | With `VICTORY_KERN_STATS`, appends the sampler's numbers as one CSV row per 5 s to this file (put it on G:). |
| `VICTORY_KERN_GPU` | on with `VICTORY_KERN_STATS` (=0 leaves them out) | flag |  |  |  | The sampler's counters of the card (`GPU Adapter Memory`, `GPU Process Memory`, `GPU Engine`): the system walks every process's engines for them, so a row that reads the frame should say whether they were on. |
| `VICTORY_KERN_STATS` | off | flag |  |  |  | KERN1: a thread (`victory-kern`) says every 5 s where the machine's kernel time goes: busy cores split into user, DPC, interrupt and other kernel (system-wide, from the system's per-processor tables), what every process (ours, System by the kernel module its threads start in, the rest by name) was charged and what no process was, our threads by role (title, ours, driver) user and kernel apart, page faults and hard faults, and the system's counters (PDH) for page faults by kind, exceptions, the card's memory and engines. |
| `VICTORY_KEYS` | off | list |  |  |  | Scripted key presses: seconds:key pairs separated by commas, held for the set time. |
| `VICTORY_KEYS_FILE` | off | path |  |  |  | File whose contents give the keys held right now, re-read at most every 10 ms. |
| `VICTORY_KEY_LANES` | on (=0 turns off) | flag |  | live |  | A table's key (the hash of its descriptors' records, per draw) is hashed apart for each record, four at a time, not as one chain of multiplications; same tables found. |
| `VICTORY_KNOWN_HOLES` | on (=0 turns off) | flag |  |  |  | Treats placeholder views as known for what they are, to cut lock waits. |
| `VICTORY_LAND` | on (=0 turns off) | flag |  |  |  | Lands writes from card back to guest memory in bulk instead of piece by piece. |
| `VICTORY_LAND_ANYTIME` | on (=0 turns off) | flag |  |  |  | Lands writes through a mapping at any time instead of through the guest address. |
| `VICTORY_LAND_AHEAD` | on (=0 turns off) | flag |  | live |  | The landing merge asks for its bytes ahead (the card's, the copy's, title memory: 1 KiB in front, and the head of the next piece); same bytes, fewer stalls. |
| `VICTORY_LAND_ASIDE` | on (=0 turns off) | flag |  | live |  | Lands a submission's lists aside, on another thread, saving time on the submitting thread. |
| `VICTORY_LAND_BESIDE` | on (=0 turns off) | flag |  |  |  | Writes views of guest pages through one of our own mappings. |
| `VICTORY_LAND_ECHO` | on (=0 turns off) | flag |  | live |  | Compares pages 4 KiB at a time and sends up only those that differ from what landed. |
| `VICTORY_LAND_LAZY` | off | flag |  |  |  | Makes the tail's landing lazy: the guest is told the copy is owed and it lands later. |
| `VICTORY_LAND_OWN` | off | flag |  | live |  | Leaves the pieces of shader-written copies that nothing but the title's CPU can read on the card: guarded, landed only when something reads or writes them. |
| `VICTORY_LAND_OWN_FORCED` | 8 | number |  |  |  | How many landings of a copy's kept pieces our own readers may force before the copy lands eagerly for good. |
| `VICTORY_LAND_OWN_MB` | 384 | number |  |  |  | Megabytes of kept pieces' bytes; over it, pieces land as before. |
| `VICTORY_LAND_OWN_UNTAKEN` | off | flag |  | live |  | With VICTORY_LAND_OWN, also keeps pieces that other copies lie over when none of those copies ever took their bytes. |
| `VICTORY_LAND_PATCH` | off | 1, 2 |  | live |  | The thread that landed pages beside the guards takes them into the other copies over them (copies shaders never write, seen to take landed pages), while the pages are in the cache, and stamps them; `=2` only counts. |
| `VICTORY_LAND_QUIET` | off | flag |  |  |  | Leaves large copies out of landings. |
| `VICTORY_LAND_QUIET_MIN_KB` | 1024 | number |  |  |  | Smallest copy in KiB that quiet landing leaves out. |
| `VICTORY_LAND_SKIP` | off | flag |  |  |  | Skips landing blocks the guest already had (counted either way). |
| `VICTORY_LAND_TAIL_THREADS` | off | number |  | live |  | Threads for the tail of a landing; 0 uses the ordinary landing threads (max 16). |
| `VICTORY_LAND_TAKEN` | on (=0 turns off) | flag |  |  |  | Counts a block with one landed copy as taken so the next refresh does not copy it again. |
| `VICTORY_LAND_THREADS` | cores/4, 1 to 4 | number |  |  |  | Number of landing threads (1 to 16). |
| `VICTORY_LAND_UNWATCH` | on (=0 turns off) | flag |  | live |  | (perf/landown2; on by default since integ41d, LEV41-SCR lane -2.43 ms; in `VICTORY_AB` the A phase is off and the B phase on) Takes the pages a landing wrote through the title's address off the kernel's write watch, in the journal's hold, and tells the copy it holds them only after comparing its CPU side with title memory: the refresh then reads none of them. A write of the title's before the reset is found by the compare, one after it by the bit. |
| `VICTORY_LANE_ALLOC` | off | flag |  | live |  | (perf/lane7) A thread cache in front of the process heap for the lane and its helper threads: a block under 4 KiB that one lets go of is the next of its size it asks for. |
| `VICTORY_LANE_CORE` | off | flag |  | live |  | Pins the lane thread to one logical processor of one core and moves others off it. |
| `VICTORY_LANE_HIGH` | off | flag |  | live |  | Gives the lane thread the highest priority of the process. |
| `VICTORY_LATE_WAIT` | on, 3 | number |  |  |  | Late-wait stage 0 to 3: when to settle flights; 1 and 2 are earlier stages, 3 is on top. |
| `VICTORY_LATE_WAITS` | off | flag |  |  |  | Makes timed waits sleep to the next tick, as before. |
| `VICTORY_LATE_WAIT_LISTS` | 256 | number |  |  |  | Most lists a late wait may leave in flight. |
| `VICTORY_LATE_WAIT_WRITES` | on (=0 turns off) | flag |  |  |  | Settles a flight's declared writes lazily; =0 settles them as soon as sent. |
| `VICTORY_LAZY_PRELUDE` | on (=0 turns off) | flag |  |  |  | Makes a list's prelude lazily instead of together with the list. |
| `VICTORY_LAZY_TEXTURES` | on (=0 turns off) | flag |  |  |  | Makes host textures when first used instead of when the guest creates them. |
| `VICTORY_LANE_WAITS` | on in diagnostics builds (=0 off, =1 on) | flag |  |  | diag | Counts the lane's waits by reason and by whom, and logs `lane waits per frame` lines with percentiles (perf/lanewait1). |
| `VICTORY_LEAN_CARD` | on (=0 turns off) | flag |  | live |  | Finds copies whose CPU side changed through a queue instead of looking at all of them. |
| `VICTORY_LEAN_STEPS` | on (=0 turns off) | flag |  | live |  | Holds each buffer once for all steps of a table instead of once per step. |
| `VICTORY_LEGACY_ASSUME` | off | flag | yes |  |  | Writes legacy multiplies as the host product where no factor can be infinity or NaN. |
| `VICTORY_LENT_HEAP` | on (=0 turns off) | flag |  |  |  | Lends the biggest descriptor heap to dispatches that need it; =0 gives them none. |
| `VICTORY_LEVELS_MIN_KB` | 1024 | number |  |  |  | Smallest texture in KiB made level by level on demand (minimum 64). |
| `VICTORY_LEVELS_ON_DEMAND` | on (=0 turns off) | flag |  |  |  | Makes host texture copies in card memory level by level on demand, through tiled resources. |
| `VICTORY_LEVELS_RETRY` | on (=0 turns off) | flag |  | live |  | Lets a level-capped texture retry upload when room appears; =0 brings the old rule back. |
| `VICTORY_LIBRARY_HANDLE` | on (=0 turns off) | flag |  |  |  | Keeps the pipeline library file handle open after mapping. |
| `VICTORY_LIBRARY_LOCK` | off | flag |  |  |  | Serializes pipeline library calls, one at a time. |
| `VICTORY_LIBRARY_MAP` | on (=0 turns off) | flag |  |  |  | Reads and writes the pipeline library through a file mapping instead of buffers. |
| `VICTORY_LIBRARY_TRIM` | on (=0 turns off) | flag |  |  |  | Trims the library's mapped pages from the working set once used. |
| `VICTORY_LIBRARY_STATIC_SAMPLERS` | off | flag |  |  |  | `=1` loads and stores pipelines with static samplers in the pipeline library too (the behaviour up to integ/validation-24: the driver's place table for static samplers is baked into a stored pipeline and differs between processes, so a loaded one may sample through another sampler; ported from the other fork's a6a302ec9). |
| `VICTORY_LIGHT_REFRESH` | on (=0 turns off) | flag |  |  |  | Skips refreshing view memory that nothing has written since. |
| `VICTORY_LINES_ASIDE` | on (=0 turns off) | flag |  |  |  | Writes the copy statistics lines on a worker thread; =0 writes them on the present thread. |
| `VICTORY_LIST_LIFETIMES` | off | number |  |  |  | A descriptor slot holds no COM reference, lock or retire of its own: it is one word (the address of what it shows), the process holds one reference for each resource shown anywhere and lets it go to the retire queue when a sweep (every `VICTORY_LIFETIMES_MS`, 250) finds no slot showing it. `=1` on, `=2` also validates (a let-go resource waits for its fence in a limbo and a slot found pointing at it is logged as an error; always on in debug builds). Read once, when a heap is made (process pairs, not the A/B); see `descriptor/lifetimes.rs`. |
| `VICTORY_LIST_NICE` | off | number |  | live |  | Runs list-translating threads this many priority levels below the guest's; 0 is normal. |
| `VICTORY_LIST_POOL` | on (=0 turns off) | flag |  |  |  | Reuses command lists from a pool instead of making and dropping each. |
| `VICTORY_LIST_SLOTS` | off | list |  |  | diag | Hash prefixes of pixel shaders whose draws get their slots listed in the frame listing. |
| `VICTORY_LIST_OPS` | off | number |  |  |  | Diagnostics: per frame, how often and how long each operation of the list translators ran (view_at, shadow lookup, hosted, keep, make_listed, make_twinned, readable, tables, bind, make_resident, loose, placed_at, staging, retire); `=2` also says, from one call in sixteen, how much of that time the thread was on a processor and how much it was blocked. |
| `VICTORY_LIST_URGENT` | off | flag |  | live |  | The lane, idle at lists not translated yet, has the recordings no translator thread has taken go first in the queue (perf/lanewait1). |
| `VICTORY_LIST_VIEWS` | on (=0 turns off) | flag |  | live |  | Makes a view its tables hold once per list instead of once per table. |
| `VICTORY_LOCK_ASIDE` | off | flag |  | live |  | Tables grown by one thread are made with their lock let go (claims); retired host resources queue per thread. |
| `VICTORY_LOCK_STATS` | off | flag |  |  |  | Per global lock: taken, waited for, ms waited, in a line every 5 s. |
| `VICTORY_MAPPING_STRIPES` | off | flag |  | live |  | The readers' lock of title memory in stripes by address (live since perf/map1: while the A/B names it a change holds both locks). |
| `VICTORY_LIVE_FILE` | off | path |  |  | diag | (integ/validation-23, diag) File read once a second; its `skip=<hash>,...` lines add programs to the skipped list while the title runs. |
| `VICTORY_LOCAL_EXIT` | off | flag | yes |  |  | Translates console wave64 loops as two host waves of 32 that leave together (=1 screen programs, =2 broader). |
| `VICTORY_LOG` | n/a | text |  |  |  | Log filter for the tracing output; falls back to RUST_LOG, for example crate=trace,info. |
| `VICTORY_KEEP_STALLING_SKIPS` | off | flag | yes |  |  | `=1`: a skip over a loop that never ends with no lane left stays in the forms without skips. |
| `VICTORY_LDS_FIRST_INIT` | off | flag | yes |  |  | `=1`: a thread group's shared-memory set-up by its first thread is done whether that thread's lane runs there or not. |
| `VICTORY_LOOPS_WAVE` | off | flag | yes |  |  | `=1` (`=2` every compute program): console wave64 loops are left by each host wave together (water tile generation and tiled light on 32-lane hosts). |
| `VICTORY_LOOPS_WAVE_ONLY` | off | list | yes |  |  | With `VICTORY_LOOPS_WAVE`: only the programs named by a word of their container (comma-separated). |
| `VICTORY_LOOP_LIMITS` | off | list | yes |  |  | Table of per-program, per-stage iteration limits for translated loops. |
| `VICTORY_LOOP_NOTES` | off | flag | yes |  |  | Translated loops that hit their iteration limit leave a note in the faults buffer. |
| `VICTORY_LOOP_WHY` | off | flag | yes |  |  | Prints one stderr line per translated loop, saying why it has its limit. |
| `VICTORY_EXPOSURE_BIAS` | unset | number |  | live |  | A number of stops from -4 to 4 added to both limits of the title's exposure value; unset or 0 leaves the title's own. |
| `VICTORY_LUX` | unset | number |  | live |  | A value from 1 to 1024 forced as the target of the title's lux block; unset leaves the title's own range. |
| `VICTORY_MAKE_ASIDE` | on (=0 turns off) | flag |  | live |  | Makes a buffer's copy aside from its lock; =0 makes it under the lock. |
| `VICTORY_MAPPED_BY_PAGE` | off | flag |  |  |  | Reads which pages of a texture are mapped by page, without the walk. |
| `VICTORY_MAPPED_BY_VIEWS` | on (=0 turns off) | flag |  |  |  | Finds which pages of a texture are mapped from the views, not by asking the host. |
| `VICTORY_MAP_FRESH` | off | flag |  | live |  | Gives pages the guest commits one at a time their own mapping, not a shared one (live since perf/map1). |
| `VICTORY_MAP_NOOP` | off | flag |  | live |  | New (perf/map1): a mapping call that changes nothing (unmapping where no view is, pages shown as asked) is answered under the views' lock alone: no readers' lock, no host call, nothing told. |
| `VICTORY_MAP_TELL` | off | flag |  | live |  | New (perf/map1): the runtime looks for the views a change takes away under the shared lock of the views and takes the write lock only when there is one. |
| `VICTORY_MAP_LEAN` | on (=0 turns off) | flag |  |  |  | When a page is both committed and mapped to the GPU, do each step once instead of twice. |
| `VICTORY_MAP_THREADS` | on, 1 | number |  |  |  | Threads that map a group of pages side by side; auto picks 1 or 16 by load. |
| `VICTORY_METER_ASIDE` | on (=0 turns off) | flag |  | live |  | The frame meter's lines are said by a thread of ours and not by the thread that presents (perf/crit2; on since integ/validation-37, CRIT2-M1: display -2.31 +-0.86 ms/frame). |
| `VICTORY_MIRROR_FAST` | off | flag |  | live |  | Descriptors the title copies are mirrored by runs, without the lock of the pending slots once the host heap is made. |
| `VICTORY_MASK_NUMBERS` | on (=0 turns off) | flag | yes |  |  | In the retry translation of a program refused for a mask read as data, allow mask numbers. |
| `VICTORY_MASK_WHY` | off | flag |  |  |  | Prints why a mask has no value of its own, for finding mask refusals. |
| `VICTORY_MEMORY_CARD_MB` | 4096 | number |  |  |  | Most MiB of title memory kept by address on the card before falling back to PC memory. |
| `VICTORY_MEMORY_CARD_OVER` | off | flag |  |  |  | With 1, skip asking the card video memory budget before placing memory copies on the card. |
| `VICTORY_MEMORY_DUMP` | off | path |  |  | diag | Folder where title memory arenas are copied out when a file named go appears there. |
| `VICTORY_MEMORY_FAULT_PAGES` | on, 8192 | number |  |  |  | Most pages taken from shader faults over the whole run. |
| `VICTORY_MEMORY_MAP` | on (=0 turns off) | flag |  |  | diag | Walk the address space to log the memory map line. |
| `VICTORY_MEMORY_STATS` | on (=0 turns off) | flag |  |  |  | Log per-call counts and pages of memory-module calls. |
| `VICTORY_MESH_TEST` | off | text |  |  |  | Experiment on mesh draws: skip, scissor (one pixel) or keep:<hex> to issue only matching ones. |
| `VICTORY_NAN_SAFE` | off (0 = no bits) | number | yes |  |  | Set of bits (decimal or 0x hex) choosing where min/max and compares keep NaN-safe behaviour. |
| `VICTORY_NONFINITE_LIMIT` | 60000 | number |  |  | diag | Magnitude from which a channel counts as extreme when scanning captured pictures for non-finite values. |
| `VICTORY_NOTES` | on, 2 | number |  |  |  | How many notes a copy keeps; clamped 1..64. |
| `VICTORY_NOTES_VOID` | off | text |  |  |  | With range, void only the notes in the written range instead of all of the copy. |
| `VICTORY_ONE_PAD` | on (=0 turns off) | flag |  |  |  | Present all host pads as one player instead of each as its own. |
| `VICTORY_DUALSENSE` | auto | text |  |  |  | PlayStation pads (DualShock 4, DualSense) read over HID: unset reads them only while XInput lists no pad, `1` beside XInput's pads, `0` neither them nor generic joysticks (feat/input1, tasks\input1.md). Ported from VIctory-NVIDIA. |
| `VICTORY_JOYSTICK` | on (=0 turns off) | flag |  |  |  | Generic DirectInput pads (the joystick API) read as a console pad while XInput and the PlayStation pads list none; mapping of the common generic layout, not tried on hardware (feat/input1). |
| `VICTORY_MOUSE_CAPTURE` | off | flag |  |  |  | While the title's window has focus the pointer is hidden and kept in it, and the mouse reaches the title as a GameInput mouse device. Ported from VIctory-NVIDIA#989; whether the title reads a mouse is not known. |
| `VICTORY_MOUSE_WARP` | off | flag |  |  |  | With `VICTORY_MOUSE_CAPTURE`: puts the pointer back at the window's centre after each sample. |
| `VICTORY_ONE_CALL` | off | flag |  | live |  | A submission joined of several parts is given to the queue in one call of `ExecuteCommandLists`, not one for each part. |
| `VICTORY_ONE_PASS` | off | flag |  | live |  | Prepare a submission from one pass over the steps instead of four walks. |
| `VICTORY_OPEN_ONE_VIEW` | on (=0 turns off) | flag |  | live |  | Open only the guarded block a write faults on instead of all views of it. |
| `VICTORY_OPUS_PITCH` | off | flag |  | live |  | Resample audio packets to the pitch the title asks for (48000.0 is unity; above 64 is Hz over 48000). |
| `VICTORY_OVERLAY_HOST` | off | flag |  | live |  | The host side of `VICTORY_TABLE_OVERLAY`: the list keeps a base table for each overlaid group and a call makes only the entries that differ from it. |
| `VICTORY_OWED_CHECK` | off | flag |  |  |  | Compare what a lazy landing wrote with what was fetched. |
| `VICTORY_PAGE_PARTS` | on (=0 turns off) | flag |  |  |  | Check written pages in smaller parts than the 64 KiB page. |
| `VICTORY_PAGE_REFRESH` | 2 (=0 old walk, =1 shadow) | text |  | live |  | Refreshes driven by pages the title wrote: 0 the old walk, 1 shadow mode, 2 driven mode (default 2 since integ/validation-40). |
| `VICTORY_PAGE_WRITES` | on, 1 | text |  |  |  | What to do with writes the guards miss: 0 count only, 1 bits 1 and 2, slots, all; default bit 1. |
| `VICTORY_PAIRS` | n/a | list |  |  |  | Tool parameter: shader label substrings (vs+ps,vs+gs+ps) to translate in the victory tool. |
| `VICTORY_PAIR_CLAMP` | on (=0 turns off) | flag | yes |  |  | Bound the shared-memory access of paired host waves with a clamp. |
| `VICTORY_PAIR_LEAN` | on (=0 turns off) | flag | yes |  |  | Use the cheaper wave-pair meetings instead of two meetings per access. |
| `VICTORY_PAIR_SYNC` | on (=0 turns off) | flag | yes |  |  | Allow wave-pair meeting waits with own counters; off refuses the forms needing them. |
| `VICTORY_PANEL` | off | flag |  |  | diag | Draw the run numbers on the picture. |
| `VICTORY_PAST_LOG` | off | flag |  |  |  | Log each title slot past the host heap once with what its record names. |
| `VICTORY_PATCH_CLZERO` | on (=0 turns off) | flag |  |  |  | Patch the cache-line-zero instruction once instead of emulating it each time. |
| `VICTORY_PATCH_WAITS` | on (=0 turns off) | flag |  |  |  | Patch the wait instructions once instead of emulating them each time. |
| `VICTORY_PC_DXC` | n/a | path |  |  |  | Path of the PC dxc.exe used to validate or dump DXIL; else the newest SDK one. |
| `VICTORY_PEEK` | off | text | yes |  |  | Program hash and code offsets whose values are left as notes for debugging. |
| `VICTORY_PENDING_FLIGHT` | off | flag |  |  |  | Mark copies as written from the moment a flight is pending. |
| `VICTORY_PICKED_MB` | 32 | number |  |  |  | MiB of picked buffers looked at in turn per frame. |
| `VICTORY_PICKED_WRITES` | off | number |  |  |  | Stage 1 declares what is found as written, 2 also lands it. |
| `VICTORY_PIPELINE_AHEAD` | automatic: on while the process compiles more than it loads (=1 always, =0 never) | flag |  |  |  | Queue a pipeline at bind time, ahead of the draw or dispatch. |
| `VICTORY_PIPELINE_BOOK` | off | flag |  |  |  | Keep the pipelines the title creates, to make host pipelines ahead of later runs. |
| `VICTORY_PIPELINE_BOOST` | off | flag |  | live |  | Raise the level of pipelines being made, per pipeline at its time. |
| `VICTORY_PIPELINE_LOWEST` | on (=0 turns off) | flag |  |  |  | Run pipeline workers below the title own threads. |
| `VICTORY_PIPELINE_NOW_FIRST` | on (=0 or `VICTORY_COLD_START=0` off) | flag |  |  |  | Of the requested pipelines a worker takes first one a draw of this frame or the one before asked for (also in the resolves' lane); else the oldest. |
| `VICTORY_PIPELINE_PREPARE` | off | flag |  | live |  | Begin the next submission refreshes on another thread while the current one is sent. |
| `VICTORY_PIPELINE_PRIORITY` | on (=0 turns off) | flag |  | live |  | Pipelines the title waits on or touches go first in the queue. |
| `VICTORY_PIPELINE_RAM_FREE_MB` | 1536 (0: no limit) | number |  |  |  | The free physical memory below which an extra pipeline worker or a ray-tracing resolve starts no new compile. |
| `VICTORY_PIPELINE_SLOW` | on (=0 turns off) | number |  |  |  | Limit how many slow programs are made at once, a quarter of the workers. |
| `VICTORY_PIPELINE_WAIT_ADAPT` | off | flag |  | live |  | Let the per-frame pipeline wait budget follow how the waits end. |
| `VICTORY_PIPELINE_WAIT_FRESH` | off | flag |  | live |  | A draw does not wait for a pipeline the library does not hold when compiles take longer than the wait has left (perf/hitch1). |
| `VICTORY_PIPELINE_WAIT_FLOOR_MS` | 100 | number |  |  |  | Lowest the adaptive pipeline wait budget may fall to, in ms. |
| `VICTORY_PIPELINE_WAIT_MS` | 500 | number |  |  |  | Waiting allowed per title frame for host pipelines, over all threads, in ms. |
| `VICTORY_PIPELINE_WAIT_SHARED` | on (=0 turns off) | flag |  |  |  | Count the pipeline wait budget over all threads together. |
| `VICTORY_PIPELINE_WIDE` | automatic: the extra workers exist (=0 none) and take pipelines while a thread waits for a compute pipeline or a cold start has more queued than the general workers | flag |  |  |  | Extra pipeline workers (the processors beyond the general ones, at most 16 in all). |
| `VICTORY_PIPELINE_WORKERS` | on, 2/3 of logical CPUs | number |  |  |  | Number of threads making host pipelines; clamp 1..64. |
| `VICTORY_PLACE` | off | number |  | live |  | Where threads run and at what priority: 1 the lists one level below and the lane highest, 2 the lane alone on a core, 3 the title's two busiest threads each on a core (CPU sets, soft), 4 those cores whole, 5 3 plus the helpers at normal, 6 3 plus our heavy threads (helpers, lists, pipeline pool) kept off the siblings of the critical threads' processors, 7 title first: no priority touched; the lane has its own core while it is on the path, the critical title threads and the thread that presents share one processor on each of K other cores, whose siblings the heavy threads of ours never use (`VICTORY_SMT_LANE`, `VICTORY_SMT_ECO`, tasks\smt1.md). |
| `VICTORY_PLACE_DIAG` | on (=0 turns off) | flag |  |  | diag | The line every 10 s of where the busiest threads run. |
| `VICTORY_PLACE_EVERY_MS` | 2000 | number |  |  |  | Milliseconds between the placer's looks (250 to 60000), read once. |
| `VICTORY_PLACE_TITLE` | 2 | number |  |  |  | How many of the title's threads are critical for `VICTORY_PLACE` 3 and up (0 to 4), read once. |
| `VICTORY_PLACED_CACHE` | on (=0 turns off) | flag |  | live |  | A thread keeps the resource the table of placed textures gave it for a (address, description), and does not take the table's lock again for it; same resource. |
| `VICTORY_PLACED_CONSTANTS` | off | flag |  | live |  | A constant buffer that reads bytes the list's own placed copy wrote is snapshotted on the card instead of filled from the title's ring behind flights (the 22.7 ms flight wait of the lane). Port of k0ma2k15's VIctory-NVIDIA #34. |
| `VICTORY_PLACED_FILLER` | off | flag |  |  |  | Keep filler fields of a placed resource description in the lookup key. |
| `VICTORY_PLACED_ORDER` | off | flag |  | live |  | Order placed copies by where they stand in title memory. |
| `VICTORY_PLACED_PARTIAL` | off | flag |  | live |  | A constant that placed copies touch without the most recent covering all of it is also read in place (with `VICTORY_PLACED_CONSTANTS`, perf/lane6). |
| `VICTORY_PLAN_DENSE` | on (=0 turns off) | flag |  | live |  | A table plan answers which declared resource sits at a descriptor from an array by descriptor number, not by a binary search; same entry. |
| `VICTORY_POKE` | off | list |  |  | diag | Debug aid: write bytes at given RVAs, form rva:byte,... in hex, into title data. |
| `VICTORY_POOL_COMPACT` | off; on in the fluid mode (`=0` off) | flag |  |  |  | (integ/validation-27; checked only with frame generation, so on only with it) Keeps the blocks of textures dense (VRAM2): pieces are cut from the fullest block with room, and while the card is under pressure the blocks with the fewest bytes in use are emptied once a second (`VICTORY_POOL_COMPACT_MB` of textures each), their textures made again in the others and shown after their upload ran; a block that stays after a minute is left alone for two. Gives back the 1.2 to 1.9 GB the blocks hold free at the window spot. |
| `VICTORY_POOL_COMPACT_MB` | 48 | number |  |  |  | MB of textures the compaction makes again each second (`VICTORY_POOL_COMPACT=1`). |
| `VICTORY_POOL_FIT` | off (on with `VICTORY_POOL_COMPACT`) | text |  |  |  | `best`: a piece of a texture block is cut from the fullest block that has room, not from the first. |
| `VICTORY_POOL_SLACK_MB` | 256 | number |  |  |  | MB the blocks of textures keep free (the empty spare blocks among them) before the compaction empties one more block. |
| `VICTORY_POP_ALL` | off | flag |  |  | diag | Compare every frame for popping textures instead of the asked time ranges. |
| `VICTORY_POP_FOLDER` | off | path |  |  | diag | Folder for the pictures around a frame where a texture pops. |
| `VICTORY_POP_WATCH` | off | list |  |  | diag | Time ranges in seconds, from-to, in which presented frames are checked for popping textures. |
| `VICTORY_POOL_CONCURRENT` | off | flag |  | live |  | Batches of several callers (the lane and the relay) are at a pool of kept threads at once, not one at a time (perf/lanewait1). |
| `VICTORY_PRECISE_BARRIERS` | off | flag |  | live |  | Hold the title UAV waits as precise barriers. |
| `VICTORY_PRECISE_LOOK` | off | flag |  | live |  | Make and keep precise write ranges beside the declarations. |
| `VICTORY_PRECISE_WAITS` | n/a | flag |  |  |  | Names a stage of the precise barrier model. |
| `VICTORY_PRECISE_WRITES` | off | flag |  | live |  | Declare buffer views as the precise ranges a shader writes. |
| `VICTORY_PRELUDE_FOLD` | off | flag |  | live |  | The state preludes of a submission are one list ahead for the textures no earlier list of it names (perf/driver1). |
| `VICTORY_PROP_COUNT` | off | flag |  |  | diag | Counts per frame the bytes landed GPU to title memory, refreshed title memory to copies and their overlap (landed to be taken by another copy), with the CPU of each from the landing stamps; one line with the frame line. |
| `VICTORY_PRECOMPILED` | off | text |  |  |  | Answer pipelines from precompiled pieces: 1, fsr or upscaler for the upscaler, all for any. |
| `VICTORY_PRECOMPILED_CALLER` | n/a | text |  |  |  | Module name (lower case) that marks a call as coming from the upscaler. |
| `VICTORY_PRESENT_ASIDE` | off | flag |  | live |  | The swap chain's Present, and the markers Streamline is told after it, are made by a thread of its own; the next present waits for it (perf/lane6). |
| `VICTORY_PRESENT_RESCUE_S` | 8 | number |  |  |  | (fix/hang41) Seconds in the swap chain's `Present` (or without a frame after a timeout of Streamline's workers, plus 2) before frame generation is asked off from a thread of its own and held off for a while; `0`: no rescue. Acts only on a Present that has not come back. |
| `VICTORY_PRESENT_BOUND` | auto (`0` never, `1` always) | text |  |  |  | (fix/hang41) The swap chain's `Present` is made by the thread `victory-present` (as `VICTORY_PRESENT_ASIDE=1`) and the lane waits at most `VICTORY_PRESENT_BOUND_S` (3) for the one before it: a Present that has not come back leaves the frames after it out (a line in the log) instead of holding the lane and the title. `auto`: as before, until Streamline says a worker timed out or a present was rescued; from then on aside. `1`: always (A/B not made: `VICTORY_PRESENT_ASIDE` measured null, -0.23 +-0.51 ms). |
| `VICTORY_PRESENT_BOUND_S` | 3 | number |  |  |  | (fix/hang41) How long the lane waits for the Present of an earlier frame before it leaves this frame's out (1 s at least). |
| `VICTORY_PRESSURE_LEGACY` | off | flag |  |  |  | Use the memory bounds of a 32 GiB PC on every PC. |
| `VICTORY_PRESSURE_HOG` | off | text |  |  |  | Pilot only: `<free MiB>,<start s>,<hold s>` commits and touches memory, 256 MiB at a time, from `start` seconds after the first sweep until the PC's free memory is at most `free` MiB (never past 2 GiB of commit left), holds it `hold` seconds and gives it back, to make a pressure event on purpose. |
| `VICTORY_PROBE_WATCH` | off | number |  |  | diag | Seconds between samples of the host volumes at a present; 0 is off. |
| `VICTORY_PROCESS_PRIORITY` | on (=normal or 0 turns off) | text |  |  |  | Run the process above normal priority; normal or 0 keeps the starting priority. |
| `VICTORY_PROFILE` | off | number or list |  |  | diag | Sampling profiler. A rate (`1000`): the whole-process profiler (the `victory-profile` thread): every 1/rate s it stops each thread of the process that used cycles since it was last seen (ours, the title's, the driver's), unwinds its stack by the `.pdata` of each module and counts it in a tree of fixed size (no allocation or lock while a thread is stopped). Writes `VICTORY_PROFILE_FILE` (folded stacks, count = samples), `.cycles` (the same in thousands of cycles) and `.txt` (run numbers, modules with their PDB GUID, threads, groups, top 50 self and inclusive functions of each group) every `VICTORY_PROFILE_SECS` and at exit. Marks `[fault]` (stack passes `KiUserExceptionDispatcher`), `[syscall]`, `[spin]` (at a `pause` or in a wait loop), `[truncated]`. Read with `prof-read.py` against the PDB of `victory-diag.exe`. A list `from,to,ms,file[;...]` is the first profiler: the 28 busiest threads, between two times, written at the end. |
| `VICTORY_PROFILE_DEPTH` | 32 | number |  |  | diag | Frames kept of a stack by the rate profiler (2 to 64); a deeper stack is cut at the outer end and marked `[truncated]`. |
| `VICTORY_PROFILE_DUTY` | off | list |  |  | diag | `on,off` seconds: the rate profiler samples for `on` seconds, then stops for `off`, alternating from the start, and writes the windows in the report (to read its own cost from the census lines of the two). |
| `VICTORY_PROFILE_FILE` | `profile.folded` beside the run's capture folder (`VICTORY_CAPTURE`), else in the cache folder | path |  |  | diag | The folded file of the rate profiler; `.cycles` and `.txt` are written beside it. |
| `VICTORY_PROFILE_FROM` | 0 | number |  |  | diag | Seconds after the title starts at which the rate profiler begins (leave the load out): `VICTORY_PROFILE=1000 VICTORY_PROFILE_FROM=240 VICTORY_PROFILE_TO=360` takes 120 s of the window spot of a warm run. |
| `VICTORY_PROFILE_FOR` | off | number |  |  | diag | Seconds the rate profiler lasts from the moment it begins (`VICTORY_PROFILE_FROM` or the start file); then it writes its files and ends. |
| `VICTORY_PROFILE_LINES` | 200000 | number |  |  | diag | Stacks of the heaviest, by cycles, that the folded files keep (the tables count them all). |
| `VICTORY_PROFILE_MIN_KC` | 300 | number |  |  | diag | Thousands of cycles a thread must have used since its last sample to be sampled again by the rate profiler (about 0.14 ms of CPU on the test PC). Stopping a thread costs the thread itself 60 to 120 thousand cycles (measured: median 58k, p90 124k), so any lower and a thread that waits would look busy because it was sampled; a thread that runs less is sampled when what it used adds up to this, and each sample carries all of it. |
| `VICTORY_PROFILE_NODES` | 1048576 | number |  |  | diag | Nodes of the rate profiler's tree of stacks (24 bytes each and 8 for the table): its memory is fixed at the start (about 32 MB); a sample that finds no room counts for the deepest node it reached (`lost_samples`). |
| `VICTORY_PROFILE_SECS` | 15 | number |  |  | diag | Seconds between the writes of the files of the rate profiler (at least 1; one more at exit). |
| `VICTORY_PROFILE_START_FILE` | off | path |  |  | diag | The rate profiler begins when this file exists (the driver of a run makes it when the world is reached: `pilot2-prof.ps1`), instead of at `VICTORY_PROFILE_FROM`. |
| `VICTORY_PROFILE_TO` | off | number |  |  | diag | Seconds after the title starts at which the rate profiler writes its files and ends (later than `VICTORY_PROFILE_FROM`). |
| `VICTORY_QUEUE_WAIT` | on (=0 turns off) | flag |  |  |  | Queues wait for fences. |
| `VICTORY_QUICK_FIND` | on (=0 turns off) | flag |  | live |  | Keep the table of found buffers. |
| `VICTORY_QUICK_MIRROR` | on (=0 turns off) | flag |  |  |  | Skip the mirror step in descriptor copies. |
| `VICTORY_QUIET_COMPARE` | off | flag |  | live |  | Compare copies against the CPU side and note only what differs. |
| `VICTORY_QUIET_COPIES` | on (=0 turns off) | flag |  | live |  | Keep working buffers of upscalers from being copied whole at every refresh. |
| `VICTORY_R11G11B10_AS_F16` | off | flag |  |  |  | Make R11G11B10 targets and volumes as 16-bit float RGBA stand-ins. |
| `VICTORY_UPLOAD_FLUSH` | off | number |  |  |  | (perf/memown1, MEMOWN1) `<MiB>` (at most 2048): once the blocks of staging fell, the host made no upload buffer for 5 s and the PC has that much and 3 GiB more free, one upload buffer of that size is made and dropped at once (at most one in 30 s), to see whether the driver lets go of the write-combined memory it holds for upload buffers already freed (the memory map's allocations of about 64 MB with none of our buffers in them). A probe: it commits its size for a moment. Read once. The memory line `memory, ram3` counts the flushes. MEMOWN1. |
| `VICTORY_RAM_GOVERN` | off | flag |  | live |  | The PC's free memory limits the texture staging (blocks of upload memory are made only while the free memory after them stays over 3 GiB, 1.5 GiB for a texture a draw waits for) and what is kept for reuse is trimmed by level (4 GiB free of 40: soft; 2 GiB: tight; 1 GiB or the system's low-memory signal: critical). RAM2. |
| `VICTORY_RAM_IDLE` | off | flag |  |  |  | (perf/ram3, RAM3) `1`: after `VICTORY_RAM_IDLE_S` seconds (20) in which no upload buffer was made, what is kept for reuse is let go of whatever the PC has free: scratch chunks no list holds and memory the submissions send up with down to 128 MB each, empty blocks of staging down to 1 (the first buffer made takes the caps off again). Starts the thread of `VICTORY_RAM_GOVERN` for this switch alone. Read once. The memory line `memory, ram3` counts the bytes let go. RAM3. |
| `VICTORY_STAGING_DRAIN` | off | flag |  |  |  | (perf/ram3, RAM3) `1`: while the staging pool made no block for 10 s, the sparsest blocks of staging (blocks of 64 MiB of the PC's memory held by a few staging pieces that textures keep) are chosen to be emptied (nothing is cut from them) and the staging buffers in them that no list holds and nothing used for 3 s are let go; the texture makes one again, in another block, at its next sample (a detiling and an upload). Read once. The memory line `memory, ram3` counts blocks chosen, stagings let go and their bytes. RAM3. |
| `VICTORY_RAM_LEAN` | off | number |  |  |  | Memory caps level: 1 the caps, 2 caps and finer windows. |
| `VICTORY_RAM_TOTAL_GB` | off | number |  |  |  | Make the host take the PC for one with this many GiB of RAM. |
| `VICTORY_RANGE_VALID` | off | flag |  | live |  | Validate copies by the log of changes instead of counts. |
| `VICTORY_RAW_VIEWS` | on (=0 turns off) | flag | yes |  |  | Keep a raw twin of every buffer view so shaders picking buffers by computed index can read them. |
| `VICTORY_RDNA_FLOAT` | on, all bits | number | yes |  |  | Set of bits (decimal or 0x hex) of RDNA float behaviour used when the host is an RDNA card. |
| `VICTORY_READY_ONCE` | on (=0 turns off) | flag |  | live |  | Skip entries already found ready instead of going through all of them at every draw. |
| `VICTORY_READ_BACK` | on (=0 turns off) | flag |  |  |  | Make the read-back footprint copies of buffers nobody wrote. |
| `VICTORY_READ_PROBE` | off | flag |  |  |  | Probe pages of buffers only shaders touch to see if the title CPU reads them. |
| `VICTORY_READ_WATCH` | n/a | flag |  |  |  | Names a past run option in a comment. |
| `VICTORY_REAL_OCCLUSION` | off | flag |  |  |  | Run occlusion queries on the host instead of faking them. |
| `VICTORY_RECHECK_REPORT` | off | `all` |  |  |  | `all` logs every texture found changed after its upload at warn (the old log); unset warns only for late findings. |
| `VICTORY_RECHECK_SOON` | on (=0 turns off) | flag |  |  |  | Recheck again in the next frame instead of after four. |
| `VICTORY_TEX_WATCH` | off | `1`, `2` |  | live |  | (fix/texidx2, TEXIDX2) Textures picked by index whose title memory is written after their upload are told of at once: a slot found as it was at a look of the pass is armed (the journal is asked about its pages, view memory and all the views of its pages are guarded, private memory is read through the kernel), and a write through ANY view of the pages makes the slot due in that frame's pass, which uploads it again if its whole memory differs from the host copy's; the fingerprint looks stay as the backstop. `1` every texture, `2` guards view memory only for slots found changed late (the rest only where the kernel keeps written pages: no fault). At most 128 arms and 512 askings a pass; a slot found written again and again is parked 8 to 64 frames. Counts in the memory line (`VICTORY_TEX_WATCH=` line). Pilot rows of tasks/texidx2.md. |
| `VICTORY_TEX_WATCH_PARK` | on (=0 turns off) | flag |  |  |  | With `VICTORY_TEX_WATCH`: `0` never parks a slot found written every frame (the worst case of faults, for the A/B). |
| `VICTORY_TEX_RECHECK_LATE` | off | number |  | live |  | (fix/texidx2) A slot found changed by a late look (16 frames or more after its upload) keeps being looked at every that many frames while resident, after the schedule's last look; `1` is 120. Without it such a slot is never looked at after the fifth look. |
| `VICTORY_TEX_ONSCREEN` | off | flag |  |  |  | (perf/texup2, TEXUP2) The texture pass puts first the slots whose view's first level dropped since it last looked (the title streamed finer levels in: a face going from level 3 to 0) and the slots the shaders were seen to sample lately (`VICTORY_LOD_FEEDBACK=1` windows), and tells their textures they were read lately (`Tiled::note_sampled`, so the card gives them levels as it does a texture a draw reads through a table); the rest keep their order. |
| `VICTORY_ROOM_PRIO` | off | flag |  |  |  | (perf/room2, ROOM2) Room for the textures on screen, taken from the ones that are not. Implies `VICTORY_TEX_ONSCREEN`; needs `VICTORY_LEVELS_ON_DEMAND=1`. On screen = its finer levels arrived, the shaders were seen to sample it (`VICTORY_LOD_FEEDBACK=1`) or a draw read it through a table, within `VICTORY_ROOM_PRIO_ONSCREEN_S`. Such a texture is given the levels a card with 1.5 GB more room would give, past the line of the texture room, only while the card stands under `VICTORY_ROOM_PRIO_PERCENT` of its budget and no more than `VICTORY_ROOM_PRIO_MB` of tiles are held that way (the coarsest levels first), never while the governor (`VICTORY_ROOM_GOVERN`) has the budget lowered; its waiting levels are asked for again first. When on-screen textures wait and the card has no room, the large levels of textures not on screen for `VICTORY_ROOM_PRIO_IDLE_S` go back to the pool (the longest silent first, only ones something once said were looked at), after every submission begun or queued by then has finished. One frame line counts tiles reclaimed, tiles granted by priority and levels still denied. |
| `VICTORY_ROOM_PRIO_MB` | 512 | number |  |  |  | (ROOM2) The most megabytes of tiles held past the cap of everyone for textures on screen at once, and the most the card may stand past the line for them. |
| `VICTORY_ROOM_PRIO_PERCENT` | 95 | number |  |  |  | (ROOM2) The share (50 to 97) of the card's budget up to which an on-screen texture is given levels past the cap of everyone (the tail rule of the others goes to 97). |
| `VICTORY_ROOM_PRIO_ONSCREEN_S` | 12 | number |  |  |  | (ROOM2) Seconds (3 to 300) a texture counts as on screen after the last sign of it. |
| `VICTORY_ROOM_PRIO_IDLE_S` | 20 | number |  |  |  | (ROOM2) Seconds (5 to 3600, and at least 5 more than the previous) without a sign of a texture before its large levels may be taken back for the ones on screen. |
| `VICTORY_ROOM_PRIO_BLIND` | off | flag |  |  |  | (ROOM2) Also take levels back from textures nothing ever said were looked at (silence is no proof without `VICTORY_LOD_FEEDBACK=1`). |
| `VICTORY_RECORD` | off | path |  |  | diag | Folder where a frame of D3D12 work is recorded for replay. |
| `VICTORY_RECORD_ALWAYS` | off | flag |  |  | diag | Record every trigger instead of one capture. |
| `VICTORY_RECORD_AT` | n/a | text |  |  | diag | When to record: seconds or f<frame>; else a file trigger. |
| `VICTORY_RECORD_FRAMES` | 1 | number |  |  | diag | How many frames to record. |
| `VICTORY_REFRESH_AHEAD` | on (=0 turns off) | flag |  |  |  | Bring the copies a submission shaders write up to date together on several threads, ahead of its steps. |
| `VICTORY_REFRESH_CHECK` | off | flag |  |  |  | Checks after each refresh that title memory pages match the card copy, reporting differences. |
| `VICTORY_REFRESH_FRONT` | on (effectively, via VICTORY_JOIN_PARTS default 8; needs >=4 CPUs) | flag |  |  |  | Refreshes everything a submission needs in one go on several threads before its steps. |
| `VICTORY_REFRESH_LPT` | off | flag |  |  |  | Orders refresh work longest-piece-first so the last piece of work to finish waits less. |
| `VICTORY_REFRESH_FASTGATE` | off | flag |  | live |  | (perf/refresh1) With `VICTORY_PAGE_REFRESH=2`: a copy that holds no page in its ledger, was taken whole once and has no range declared to shaders is told to need no look from its own atomics and one look at the coverage. |
| `VICTORY_REFRESH_INLINE` | off | number |  | live |  | (perf/refresh1) A flush of a submission's refreshes expected to take at most that many microseconds (`=1`: 150), with no texture due, is done by the submitting thread alone instead of waking the kept threads. |
| `VICTORY_REFRESH_NARROW` | off | number |  | live |  | Splits each copy's refreshes into narrow spans separated by gaps (1 = 64 KiB, else that many KiB). |
| `VICTORY_REFRESH_NOTES` | on (=0 turns off) | flag |  | live |  | Skips re-looking at ranges whose write stamps stand and whose bits are set. |
| `VICTORY_REFRESH_PIECES` | off | number |  | live |  | (perf/ahead1) The refreshes in front of the steps go to the threads in pieces, costliest first: a copy's spans in runs of about 80 microseconds, a span expected to take 300 or more cut at page lines into up to 8 pieces, a texture one piece; at most `=<n>` pieces of one copy run at once (`=1`: 3). |
| `VICTORY_REFRESH_SIZING` | off | flag |  |  |  | Sizes each refresh to the span the touches of a flush refer to instead of by address. |
| `VICTORY_RELAUNCHED_FROM` | n/a | text |  |  |  | Internal hand-off: handle number of the old process, set in the environment of a relaunched copy. |
| `VICTORY_RELAY` | on (stage 2; =1 stage 1; =0 off) | number |  |  |  | Lands what shaders wrote back to title memory on a thread of its own. |
| `VICTORY_RELAY_COPY` | on (=0 turns off) | flag |  |  |  | Lands the relay's fetches over the card's copy queue instead of the drawing queue. |
| `VICTORY_REMAKE_NAMED` | off (0) | number |  | live |  | A table made afresh for a program that reads it by the descriptors it names alone (no computed index, no overlay) makes only those (1: the tables that reach past the host's slots; 2: all); the key says which were named. |
| `VICTORY_REMAKE_PROFILE` | off | flag |  |  |  | Times the tables the draws read in place too (entries and ns), so the `title view heap remakes` line prices a remake against them. Read once. |
| `VICTORY_REMAP_BATCH` | off | flag |  | live |  | (live since perf/map1) Does the title's page-mapping calls by groups of 64 pages (whatever `VICTORY_MAP_THREADS` is) and tells the GPU side of each group by runs of pages, its views at once, not page by page. |
| `VICTORY_REPLAY_COUNT` | off | flag |  |  |  | Counts what reusing recorded lists could save, without reusing anything. |
| `VICTORY_REPLAY_GBV` | off | flag |  |  | diag | Replay tool: also turns on GPU-based validation of every shader access under the debug layer. |
| `VICTORY_REPLAY_PEEK` | off | flag |  |  | diag | Replay tool: peeks at the state at every diverging command, not only when several kinds differ. |
| `VICTORY_REPLAY_TRACE_UPLOAD` | off | flag |  |  | diag | Replay tool: uploads textures one part at a time, waiting on each, to name a hanging part. |
| `VICTORY_RESIDENCY_PRIORITY` | off | flag |  |  |  | Sets D3D residency priorities on allocations by class. |
| `VICTORY_RESIDENT_BATCH` | on (=0 turns off) | flag |  | live |  | Makes residency calls for a batch of objects together instead of one call or round trip each. |
| `VICTORY_RESOLVE_ASYNC` | on (=0 off) | flag |  |  |  | The ray-tracing resolves are made in a lane of their own and a dispatch of one is dropped, never waited for, while its pipeline is made (not with `VICTORY_BVH_BUILDER=1`). |
| `VICTORY_RESOLVE_WORKERS` | all but a quarter of the workers | number |  |  |  | How many workers make ray-tracing resolves at once with `VICTORY_RESOLVE_ASYNC` (`0`: every one). |
| `VICTORY_RETIRE_BATCH` | on (=0 turns off) | flag |  | live |  | The threads that translate lists put the resources their descriptor slots let go in the line of retired objects 32 at a time (and at the end of a recording), not one lock and one count each. |
| `VICTORY_REUPLOAD_WHEN_FULL` | on (=0 turns off) | flag |  |  |  | Keeps bringing textures that have a host copy up to date while the card has no room. |
| `VICTORY_RIPE_BLOCKS` | 12 | number |  |  |  | Number of blocks kept ready in the pool lists before pieces are cut from fresh ones. |
| `VICTORY_ROOT_SRV_DIRECT` | off | flag |  |  |  | Goes back to root descriptors for buffer views instead of the bounded descriptor-table path. |
| `VICTORY_ROOT_UAV_MB` | no limit | number |  |  |  | Caps in MB the view, refresh and copy-back of a root unordered-access view. |
| `VICTORY_ROOT_VIEW_MB` | no limit | number |  |  |  | Caps in MB the size taken for a root shader-resource view of a title buffer. |
| `VICTORY_RT_RESOLVE` | follows `VICTORY_BVH_BUILDER` (off without it; =1 keeps the programs without the builder) | flag |  | live |  | Whether the ray-tracing hit-shading compute programs run; left out (never made, their dispatches dropped before they are recorded) they save their compile time and, with no structures built, change nothing in the picture: no ray hits, nothing to shade. With the builder they always run. Live in `VICTORY_AB` (naming it makes the programs: arm A is the default, off, arm B runs them). |
| `VICTORY_SAFE_COPY` | on (=0 turns off) | flag |  |  |  | Copies title memory with a fault-tolerant routine instead of the kernel's write. |
| `VICTORY_SAMPLER_TABLE` | **on** (integ/validation-30; `=0` restores the static samplers) | flag |  |  |  | `=1` binds the immediate samplers of the title's pipelines through one-descriptor tables of the sampler heap (a region of 64 slots at the end of each host sampler heap holds the same descriptions the static samplers would) instead of as static samplers of the root signature, so that nothing the NVIDIA driver puts into a stored pipeline (the place of each static sampler in its own table) depends on the process; the pipelines that have them go into the pipeline library again (`VICTORY_LIBRARY_STATIC_SAMPLERS` is then of no matter for them). The translation does not change (no shader cache entry is made again); the library names of these pipelines are new (a tag in the key), and `victory warm` makes them again (the tag is in its fingerprint). Falls back to static samplers, pipeline by pipeline, when the root signature with tables is refused or a border colour has no float form; a draw is dropped (logged once) when the bound sampler heap has no room for the region. |
| `VICTORY_SAME_RECORDS` | on (=0 turns off) | flag |  | live |  | Skips writing records into title memory that already hold the same bytes. |
| `VICTORY_SCISSOR_TEST` | off | text |  |  |  | Experiment on the title's scissor rectangles; only the value full enables it. |
| `VICTORY_SCRATCH_POOL` | on (=0 turns off) | flag |  |  |  | Keeps scratch chunks in a shared pool instead of per list (4 MiB chunks). |
| `VICTORY_SCRATCH_SPARE_MB` | 1024 on a PC of more than 32 GiB (when keep_freed), else 128; lean 128 | number |  |  |  | Megabytes of scratch chunks kept while no list holds them. |
| `VICTORY_SCREEN_WAIT_MS` | 10000 | number |  |  |  | Longest wait in ms for screen-size compute passes to compile before they are skipped. |
| `VICTORY_SCREENSHOT_KEY` | on (=0 turns off) | flag |  |  |  | (feat/svc1) F12, with a window of ours in front, saves the frame being presented as a PNG in the `screenshots` folder beside the title's storage (the data directory, never C:); the console's capture call (`XAppCaptureTakeScreenshot`) saves into the same folder. Works in every build. |
| `VICTORY_SECTION_FILE` | off | text |  |  |  | (perf/commit1) `=<directory>`, or `=1` for `section-pages` in `VICTORY_CACHE_DIR`: the title's physical pages are sections over sparse temporary files there (deleted with the section) and not over the page file, so the PC's commit is charged nothing for them (a pagefile-backed section is charged for every page committed in it, 4.4 GB at rest in the dayroom, and never gives one back: a view of a section cannot be decommitted, and a reset or discard leaves the charge). The cost is disk, not commit: dirty pages go to the file when the system wants the memory. Not made with `VICTORY_ZEROCOPY` (the card opens only pagefile-backed sections as heaps) or on Wine. The `memory, commit` line (diagnostics) says what the PC has committed, what the process holds and what the sections charge. Read once. |
| `VICTORY_SECTION_WINDOW` | on (=0 turns off) | flag |  |  |  | Writes through a long-lived mapped window of a section instead of a new view per write. |
| `VICTORY_SEND_BAR` | off | flag |  |  |  | Keeps send memory in the card's memory, written by the CPU across the bus. |
| `VICTORY_SECTION_MB` | off | number |  |  |  | Makes the physical pages the title asks for (one request of ~6.1 GiB) in sections of at most this many MiB each (2 is the tested value), so that a map or unmap of a page waits for the lock of a small section and not of one with hundreds of thousands of views. Read once; compared between processes, not live. Port of CLHelper's VIctory-NVIDIA #44. |
| `VICTORY_SEND_CHANGED` | off | flag |  |  |  | Sends up only the dwords of a page that changed since the last send. |
| `VICTORY_SEND_COPYQ` | off | flag |  | live |  | Sends submission bytes over the bus on a copy queue. |
| `VICTORY_SEND_COPYQ_MB` | 64 | number |  |  |  | Most video memory in MB the copy-queue stages take together. |
| `VICTORY_SEND_COPYQ_MIN_KB` | 512 | number |  |  |  | Least a submission must send, in KiB, to use a copy-queue stage. |
| `VICTORY_SEND_THREAD` | off | flag |  | live |  | (perf/stage6) A thread of its own makes the lane's calls that give the card a submission, in the order given; other users of the host queue wait for what was given before them. |
| `VICTORY_SHAPE_CACHE` | off | flag |  | live |  | A thread keeps the numbers of placed views' shapes it asked for; no lock, no tree walk for a shape seen. |
| `VICTORY_SEND_OWN` | on (=0 turns off) | flag |  |  |  | Takes the bytes a submission sends into memory of its own when it is prepared. |
| `VICTORY_SEND_SPARE_MB` | 768 (256 with VICTORY_SEND_BAR=1); lean 128 | number |  |  |  | Megabytes of send memory kept while no submission holds it. |
| `VICTORY_SHADER_CENSUS` | off | path |  |  |  | Appends a line of instruction counts per emitted program to the given file. |
| `VICTORY_SHADER_LOOP_LIMIT` | none (the stages' own limits) | number | yes |  | diag | Forces one iteration limit on every translated loop; decimal or 0x hex, at least 1. |
| `VICTORY_SHADER_OPT` | 63 (every clean-up pass but bit 64) | number | yes |  |  | Picks which clean-up passes run over translated shader code; 0 none, else a pass bitmask. |
| `VICTORY_SHADER_SAVE` | off | path |  |  |  | Saves each shader as given and as translated into the given folder. |
| `VICTORY_SHADER_SOURCE_HASH` | n/a | text |  |  |  | Compile-time hash of the translator source set by build.rs, embedded with env!. |
| `VICTORY_SHADER_SWITCHES` | n/a | list |  |  |  | Compile-time list of the VICTORY_ names found in translator source, set by build.rs. |
| `VICTORY_SHOW_AFTER` | on (=0 turns off) | flag |  |  |  | Shows a stand-in texture until the submission with its upload has finished. |
| `VICTORY_SKIP_BVH_SKINNING` | off | path |  |  |  | Leaves out skinning dispatches listed in a hash file (=1 beside the exe, =@path elsewhere). |
| `VICTORY_SKIP_BINK` | off (`1` skips the movies that play once, `all` those that loop too) | text |  |  |  | (ext/victory-nvidia, by C-GDev and CuteBooty) The title's own Bink DLL still opens each movie, but a skipped movie is put on its last frame before its first is shown, so the title's own end-of-movie check ends it at once (logos, intros; looping menu backgrounds stay dark with `all`). Unset: no import is rebound. |
| `VICTORY_SKIP_CPU_CHECK` | off | flag |  |  |  | Bypasses the start-up check that the CPU supports AVX2. |
| `VICTORY_SKIP_PIPELINES` | off | list |  |  | diag | Skips draws and dispatches of pipelines using the listed 16-digit shader hashes. |
| `VICTORY_SLOT_CHECK` | off | flag |  |  | diag | Starts a thread that walks the view heap and reports slots left stale. |
| `VICTORY_SLOT_HOLDS` | on (=0 turns off) | flag |  |  |  | Has a constant-buffer view slot hold its buffer and scratch memory, not only the list. |
| `VICTORY_SNAPSHOT_POOL` | 1024 | number |  |  |  | How many snapshot buffers are kept for reuse. |
| `VICTORY_SMT_ECO` | off | flag |  | live |  | With `VICTORY_PLACE=7`: the list translators and the pipeline workers (the threads nothing waits for) are marked EcoQoS (`ThreadPowerThrottling`, execution speed); put back when off, when the mode changes, or while a thread of them is starved. |
| `VICTORY_SMT_LANE` | 1 | number |  |  |  | With `VICTORY_PLACE=7`: 0 the lane has no core of its own, 1 it has one while it is on the path (above 0.4 core of processor time to get it, under 0.3 to lose it), 2 always; read once. |
| `VICTORY_SNAP_ASIDE` | on (=0 turns off) | flag |  | live |  | Gives snapshots to kept threads and waits for them before sending, saving about 3.5 ms. |
| `VICTORY_SPANS_RUN` | off | flag |  | live |  | The heap pass joins runs of slots that show one host copy before making the copies' spans. |
| `VICTORY_SPARSE_TABLES` | off | flag |  | live |  | The host side of `HostShader::sparse`: of a table made afresh for a program that reads it only at the entries it names, only those entries are made (an indirect dispatch's fresh tables span 62.9 slots for 19.8 entries it names). |
| `VICTORY_SPLIT_BLOCKED` | off | number |  |  |  | Sends the parts before the first part that waits on flights first (1); 2 only counts. |
| `VICTORY_SPLIT_LISTS` | off | flag |  |  |  | Lets a split cut also fall inside lists, with at least VICTORY_SPLIT_MIN of them. |
| `VICTORY_SPLIT_MIN` | 2 | number |  |  |  | Least number of lists the second part must have for VICTORY_SPLIT_LISTS to cut. |
| `VICTORY_SPLIT_WAITS` | on (=0 turns off) | flag |  |  |  | Splits a queue submission's waits so parts go on while others wait, instead of holding whole submissions. |
| `VICTORY_SPIN_SAMPLE` | off | number |  |  |  | Diagnostics: every this many ms (1-1000) looks at where the title's busy threads are and says each 5 s how much of their processor time is in wait loops (monitorx/mwaitx). |
| `VICTORY_STACKS` | off | list |  |  |  | Prints every thread's stack at each listed time, in seconds from start. |
| `VICTORY_STAGE_A` | off | flag |  | live |  | Offers the next submission's refreshes before the steps of the one being prepared. |
| `VICTORY_STAGE_A_DEEP` | off | flag |  | live |  | (integ/validation-23) Also refreshes the copies of the entry after the next while the next is prepared. |
| `VICTORY_STAGE_A_LOOKAHEAD` | off | flag |  | live |  | (integ/validation-27) Stage A prepares the oldest submission of the line whatever its queue, past the signals and met waits that stand before it on its own queue. Needs `VICTORY_STAGE_A_STEPS`. |
| `VICTORY_STAGE_A_PICK` | off | flag |  | live |  | (perf/stage7) Names and pins the submission the lane does next while the oldest is held by an unmet wait for a memory value (with `VICTORY_STAGE_A_LOOKAHEAD`). |
| `VICTORY_STAGE_A_RELAX` | 0 (off) | number |  | live |  | (integ/validation-23) Bits of what stage A's thread may also do: note-only host steps, reads, planes, bounded waits for flights. |
| `VICTORY_STAGE_A_SWEEP_DUE` | on since integ/validation-38 (`=0` off) | flag |  | live |  | (perf/stage7) Stage A declines a submission for the lane's sweep only when the sweep is due. |
| `VICTORY_STAGE_A_STEPS` | off | flag |  | live |  | Has a thread of ours prepare the next submission's whole front part while the previous one is sent. |
| `VICTORY_STAGE_A_WHOLE` | off | flag |  | live |  | (perf/stage6) The second thread of stage A does the whole stage A of the entry after the next when its footprint leaves the next's alone. |
| `VICTORY_STAGE_A_WHOLE_GPU` | off | flag |  | live |  | (perf/stage6) Also for entries that declare what shaders write. |
| `VICTORY_STAGING_HOLD_MS` | 0 (off) | number |  | live |  | Milliseconds an empty texture-staging block is held before being let go. |
| `VICTORY_STAGING_SPARE` | 8; lean 2 | number |  |  |  | Number of empty texture-staging blocks kept. |
| `VICTORY_STALE_TEXTURES` | on (start-of-block rule; =0 off) | text |  |  |  | Rule for when a view the title writes makes older views of other memory stale. |
| `VICTORY_STATE_FILTER` | off | number |  | live |  | Skips telling the host list state it already has (1); 2 tells it always but counts. |
| `VICTORY_STEPS_MERGE_READS` | off | flag |  | live |  | Records each list's reads in one go, whole or joined. |
| `VICTORY_STEP_ARENA` | off | flag |  | live |  | The tables of a card-steps planning keep their room from one planning to the next on the thread (perf/steps1). |
| `VICTORY_STEP_MERGE` | off | flag |  | live |  | Merges neighbouring copies with nothing between into one copy (live since perf/driver1: read at each list of the card's steps). |
| `VICTORY_STEP_PLAN` | off | flag |  | live |  | A submission with no copy among its steps is planned in one pass (`plan_fills`), its fills' lists found by address (perf/steps1). |
| `VICTORY_STEP_VIEWS` | off | flag |  | live |  | The slots of the card's steps retire the buffers they gave up in batches (perf/steps1). |
| `VICTORY_STORE_BESIDE` | off | flag |  | live |  | Writes title stores to a second place beside the title memory. |
| `VICTORY_STREAM_NOTICE` | on (=0 turns off) | flag |  |  |  | Tells the GPU side which pages a storage read wrote so earlier texture uploads are redone. |
| `VICTORY_STREAM_PRIORITY` | on (=0 turns off) | flag |  |  |  | Raises a below-normal streaming thread to above-normal priority. |
| `VICTORY_STREAM_REUSE` | on (=0 turns off) | flag |  |  |  | Reuses audio and storage stream buffers instead of making and freeing each time. |
| `VICTORY_STREAM_STATS` | on (=0 turns off) | flag |  |  |  | Logs audio and storage streaming statistics every few seconds. |
| `VICTORY_STUCK_S` | 6 | number |  |  |  | (fix/hang41) Seconds the title may stand without beginning a frame (or a `Present` of ours without returning, 4 at most) before a thread of ours puts the stack of every thread in the log (`STUCK n (why): thread ...`, `module+rva`; three dumps a stand, twelve a process); `0`: no such thread. |
| `VICTORY_STRICT_JOINS` | off | flag | yes |  |  | Marks joins read through other joins strictly when lowering, instead of the shortcut. |
| `VICTORY_SUBMIT_DEPTH` | 64 | number |  |  |  | How many submissions may be in the line when a submit call returns. |
| `VICTORY_SUBMIT_FRAMES` | 1 | number |  | live |  | How many presents may be in the line when a present returns. |
| `VICTORY_SWEEP_SLICE` | off | flag |  | live |  | The sweep is made in slices (steps: memory, pool, library, shadow, texture, resource, compaction; a part of each table a call, paced by a bucket of `VICTORY_SWEEP_SLICE_US` microseconds a frame, 1500, at least 100, grown up to four times as a round ages), with flights in the air and no settle; staging buffers go through `retire` (perf/sweep1).
| `VICTORY_SWEEP_SLICE_US` | 1500 | number |  |  |  | Microseconds of the sweep's work a frame with `VICTORY_SWEEP_SLICE` (not live; at least 100).
| `VICTORY_SWEEP` | on (=0 turns off) | flag |  |  |  | Once a second lets go of host objects that nothing names any more. |
| `VICTORY_SWEEP_FORCE_MS` | 1500 | number |  | live |  | Milliseconds after the last sweep that a submission behind flights stops everything to make another (perf/lane6). |
| `VICTORY_SYNC_FOLD` | off | flag |  | live |  | The list that brings the copies in the card's memory up to date is sent in the call of the submission's own lists, first in it (perf/upload1). |
| `VICTORY_SYNC_STAT` | off | flag |  |  | diag | Counts the title's waits and wakes (`Sleep`, `SwitchToThread`, `WaitFor*`, `SetEvent`, `WaitOnAddress`, the condition variables) and says the rate a second every 5 s (not live: it decides which imports are bound). |
| `VICTORY_TABLED_TEXTURES` | on (=1 turns off) | flag |  |  |  | Drops slots that draws read through tables from the queue of textures picked by index. |
| `VICTORY_TABLE_READY` | off | flag |  | live |  | A list does not bring a shader view of a table entry up to date again for the same record (`mirror_known`, the list's epoch, the world of the copies, the tested depth target) while nothing changed; counted in the line "table entries brought up to date per frame". |
| `VICTORY_TABLE_OVERLAY` | off | flag | yes |  |  | A program reads its descriptor tables as an overlay of a base table and a few entries of the call (`USER_TABLE_OVERLAY`), when it can (no sampler, no dynamic index, entries 0 to 31). |
| `VICTORY_TAKE_PARTS` | on (=0 turns off) | flag |  | live |  | Takes only the parts of a page written since last taken instead of the whole page. |
| `VICTORY_TARGET_FPS` | off | number |  |  |  | Rewrites the title's settings file for a frame rate of 15, 20, 30 or 60 before start. |
| `VICTORY_TEST_TITLES` | none (the config file's test_titles) | list |  |  |  | Path list of test titles, overriding the config file; split like PATH. |
| `VICTORY_TEXTURE_AWAY_MS` | 3000 | number |  |  |  | Milliseconds a texture's memory must stay unmapped before its host copy is let go. |
| `VICTORY_TEXTURE_BACK` | on (the four default kinds; 0 none) | list |  |  |  | Copies back into title memory textures of listed kinds that shaders write. |
| `VICTORY_TEXTURE_BUDGET_MB` | none (share of the card budget) | number |  |  |  | Limits in MB the bytes of host texture copies instead of the card-budget share. |
| `VICTORY_TEXTURE_CATCHUP` | on (=0 turns off) | flag |  |  |  | Gives a backlog of texture slots three times the per-frame byte and time budget. |
| `VICTORY_TEXTURE_PACE_MS` | off | number |  | live |  | Target frame time in ms (20 to 5000) for the texture catch-up: the pass takes a share (1/16 to 1) of its bytes and time that follows how slow the frames are (down 30 % at most a frame when slower, up 15 % when faster). Time to the final textures against frame time; the opening cutscene (190 to 310 MB of textures a frame, 0.92 ms for each) is where it matters (CUT6). The code is `texpace.rs` (named `pace.rs` before integ39; `pace.rs` is now fix/fgpace1's displayed-frame stamps). |
| `VICTORY_TEXTURE_COPY` | off | flag |  |  |  | Fills textures through the kernel's copy instead of in place. |
| `VICTORY_TEXTURE_FILL` | on (=0 turns off) | flag |  |  |  | Fills a texture staging buffer from the pages present when a no-wait refresh finds a page missing. |
| `VICTORY_TEXTURE_GUARD` | on (=0 turns off) | flag |  |  |  | Uses the write watch to skip texture hash checks when no write was seen in the range. |
| `VICTORY_TEXTURE_HOT` | on (=0 turns off) | flag |  |  |  | Recently read textures are checked for change on every frame instead of every eighth frame. |
| `VICTORY_TEXTURE_KEEP` | on (=0 turns off) | flag |  |  |  | Keeps idle textures resident longer while the card has room, instead of a flat 5 s idle rule. |
| `VICTORY_TEXTURE_NO_WAIT` | on (built-in default 1) | flag |  |  |  | Texture upload goes on without waiting for the recording that copies from it. |
| `VICTORY_TEXTURE_ONCE` | on (=0 turns off) | flag |  |  |  | Texture memory is opened to the title once per refresh instead of repeatedly (fewer write faults). |
| `VICTORY_TEXTURE_POOL` | on (=0 turns off) | flag |  |  |  | Pools texture allocations; =0 makes each one an allocation of its own. |
| `VICTORY_TEXTURE_PRIORITY` | on, mode 1 (0 off, 2 also counts untouched textures cold) | number |  |  |  | Gives card tiles to hot textures first; mode 2 also treats never-sampled textures as cold. |
| `VICTORY_TEXTURE_RECLAIM` | on (=0 turns off) | flag |  |  |  | Takes tiles back out of cold textures when the card is short of room. |
| `VICTORY_TEXTURE_ROOM_PERCENT` | 90 (clamped 50 to 97); 80 in the fluid mode | number |  |  |  | Percent of the card's memory budget textures may fill before levels are capped. |
| `VICTORY_TEXTURE_SAME` | on (=0 turns off) | flag |  |  |  | Asks whether a texture upload is unchanged before copying it again. |
| `VICTORY_TEXTURE_SQUEEZE` | on (=0 turns off) | flag |  |  |  | Caps texture level sizes by the card's current headroom instead of a fixed rule. |
| `VICTORY_TEXTURE_TAIL_MB` | 1024 (0 = 128, as before TEXRES1; at most 97 % of the budget) | number |  |  |  | (fix/texres1) How far past its line the card may stand (MB) while a texture short of room still gets the tail of its chain (one tile of 64 KiB: the packed levels and the one-tile levels), so it shows a blurred mip. Past it no level at all is given and the texture is black until the card has room. Before, 128 MB: with the fluid mode's room (80 %) the card stood past that for minutes after the world's entry and the walls were black (FDD-1, FDD-3). |
| `VICTORY_ROOM_ENTRY_PERCENT` | off (0; 50 to 97) | number |  |  |  | (fix/texres1) The share of the budget that is the line of the texture room while 1,024 or more slots of the texture queue are due (a world's first minutes), if above `VICTORY_TEXTURE_ROOM_PERCENT`. The fluid mode can have 80 for the run and 90 here for the entry. |
| `VICTORY_BAKE_ROOM_PERCENT` | 0 (0 = off; 50 to 97) | number |  |  |  | (fix/red1) The share of the budget that is the line of the texture room for the pass ahead of a decoration bake (the title's one-shot draws of posters, tints and tattoos into textures; the bake keeps what it drew), when above `VICTORY_TEXTURE_ROOM_PERCENT`. Other passes keep their line. Off by default since integ/validation-35b: at 97 the card ran past its VRAM budget (2,619 Streamline "out of VRAM (39)" warnings against 0, p99 +38 %; REG1) and fix/texres1 alone cures the red jumpsuit (TR-1a/1b). Kept for the A/B. |
| `VICTORY_TEXTURE_STAGE_MB` | by video memory: 96, 192, 256 or 384 | number |  |  |  | Megabytes of texture staging allowed per frame; unset picks by the card's memory budget. |
| `VICTORY_TEXTURE_STAGE_MS` | 250 | number |  |  |  | Milliseconds per frame the texture staging pass may spend before leaving the rest for later frames. |
| `VICTORY_TEXTURE_SWEEP` | on (=0 turns off) | text |  |  |  | Lets idle texture levels go in sweeps; =0 lets nothing go, =whole sweeps everything each time. |
| `VICTORY_TEXT_ENTRY` | off (asks the user) | text |  |  |  | Answer for the on-screen text entry dialog: default, cancel, or anything else asks the user. |
| `VICTORY_THIN` | on (built-in default 1) | flag |  |  |  | Records command lists on worker threads (thin lists). |
| `VICTORY_THIN_THREADS` | 8 (clamped 1 to 32) | number |  |  |  | Number of worker threads that record thin lists. |
| `VICTORY_THREAD_DIMENSIONS` | on (=0 turns off) | flag |  |  |  | Dispatch counts given in threads are converted to groups instead of being taken as groups. |
| `VICTORY_THREAD_PRIORITY` | 1 | number |  |  |  | Priority scheme of our threads against the title's: 0 all equal, 1 default, 2 leftovers to ours. |
| `VICTORY_TILE_GPU` | n/a (console's own pipe and packer counts) | text |  |  |  | Overrides the tile configuration (pipes,packers) that the XOR swizzle texture layouts use. |
| `VICTORY_TILE_TRIM` | off | flag |  |  |  | Trims the card memory the system counts against us for tiled textures. |
| `VICTORY_TIMELINE` | off (unset) | path |  |  | diag | Writes a timeline of a few frames to a file, optionally with start times and frame count. |
| `VICTORY_TIMELINE_AT` | 60 | number |  |  | diag | Seconds after which the timeline recording starts at the next present. |
| `VICTORY_TIMELINE_FRAMES` | 3 | number |  |  | diag | Number of frames the timeline records. |
| `VICTORY_TITLE_AFFINITY` | off (`pass`) | text |  |  |  | Answers the title's calls that pin its threads (`SetThreadAffinityMask`, `SetThreadIdealProcessor(Ex)`, `SetThreadGroupAffinity`): `free` does not pin, `spread` maps the console's cores 0-7 onto the host's cores before any core's second processor. Read once; two processes for an A/B. |
| `VICTORY_TITLE_POOLS` | off | text |  |  |  | Patches the title's start-up so its memory pools are sized as on the bigger console (series-x). |
| `VICTORY_TITLE_PRIORITIES` | on (=0 turns off) | flag |  |  |  | Remaps the title's thread priorities; =0 passes them through as the title sets them. |
| `VICTORY_TITLE_STATS` | off | text |  |  |  | `1`, or a path (which also writes `<path>.frames.csv` and `<path>.threads.csv`): where the title's own frame goes (the present thread's run, waits in its imports and the rest; every title thread's run, waits, ready share, wake processors and sibling load; page faults; runnable threads; hypervisor and large-page facts; what the title does with its threads' affinity and priority). Binds wrappers to the title's wait and processor imports. |
| `VICTORY_TITLE_STATS_HZ` | 20 (1 to 200) | number |  |  |  | How often the table of threads is looked at for `VICTORY_TITLE_STATS`' ready shares. |
| `VICTORY_TITLE_TAIL` | on (=0 turns off) | flag |  |  |  | Descriptor slots past the table read the title's tail data instead of what a table put there. |
| `VICTORY_TRAIL` | on (=0 turns off) | flag |  |  |  | Keeps and reports a trail of recent events; =0 keeps and says nothing. |
| `VICTORY_TRANSLATE_ONLY` | n/a (all containers) | list |  |  | diag | Tool parameter: comma list of hash prefixes, translates only those shader containers. |
| `VICTORY_TRANSLATOR` | n/a | text |  |  |  | Compile-time stamp (hash of translator sources) set by build.rs and hashed into the shader cache key. |
| `VICTORY_TRIGGER_RUMBLE` | on (=0 turns off) | flag |  |  |  | The trigger motors' level also drives the main motor on its side at half level (the host pads have no trigger motors); =0 drops the trigger motors. |
| `VICTORY_UNDER_THREADS` | 6 (clamped 1 to 16) | number |  |  |  | Threads in the pool that makes landings under the title's memory. |
| `VICTORY_UNDER_TRY` | off | flag |  | live |  | Copies whose locks are free go first, copies a landing holds go last. |
| `VICTORY_UNDER_WIDE` | on (=0 turns off) | flag |  | live |  | Compares pages of merged under-writes on several threads instead of the submitting thread. |
| `VICTORY_UNDER_WORDS` | on (=0 turns off) | flag |  |  |  | Sends the changed words under a copy instead of the changed bytes. |
| `VICTORY_UNIFORM_LOADS` | 0 | number | yes |  |  | Treats loads at lane-uniform addresses as alike in every lane (1 LDS reads, 2 buffer loads too). |
| `VICTORY_UNWATCHED_FRAMES` | 1 | number |  | live |  | Refreshes copies of memory that is not write-watched every N frames; 1 is every frame. |
| `VICTORY_UPCOPY_CHECK` | off | flag |  |  |  | Diagnostic that compares what is sent up to a card copy against what the card holds. |
| `VICTORY_UPLOAD_AHEAD` | on (built-in default 1; =0 turns off) | flag |  | live |  | Reads, detiles and copies texture uploads ahead on threads of ours. |
| `VICTORY_UPLOAD_DIRECT` | off | flag |  | live |  | The refreshes of copies in the card's memory write what they take into upload memory too, and the submissions send from it where they can (perf/upload1). |
| `VICTORY_UPLOAD_HELD_ONLY` | off | flag |  | live |  | Upload copies only the texture levels the title holds. |
| `VICTORY_UPLOAD_RANGES` | off | flag |  | live |  | Reads, hashes, detiles and uploads only the levels the title holds of a texture with levels on demand: the ranges of its memory those levels take, not the whole span (the opening cutscene read 190 to 375 MB of title memory a frame for textures whose held levels are 7 % of their bytes); the staging buffer's other levels are left untouched, the texture pass counts the bytes read; implies `VICTORY_UPLOAD_HELD_ONLY` (TEXUP1). |
| `VICTORY_UPLOAD_LEVELS` | off | flag |  |  |  | (perf/texup2, TEXUP2) A texture made level by level remembers, per level, the digest of the title memory the card was written from; the texture pass reads the held levels of a slot that is due and uploads only the levels whose bytes changed (none: no upload), the refresh reads, hashes and detiles only those, and the step that gives tiles gives them only to those (levels without tiles are always written; levels that share tiles go together); implies `VICTORY_UPLOAD_RANGES`; not live (a copy's digests are noted only while it is on); the frame meter says the uploads by what made them. |
| `VICTORY_UPLOAD_LOW` | on (=0 turns off) | flag |  |  |  | Upload buffers come from low addresses; =0 uses the process heap. |
| `VICTORY_VIEW_BYTES` | on (=0 turns off) | flag |  |  |  | Fills in byte sizes of descriptor views; =0 leaves them null. |
| `VICTORY_VIEW_AT_CACHE` | off | flag |  | live |  | A thread answers the view a record names from a table of its own, which it drops entries from as the title frees or reuses them, instead of through the lock of the table of views. |
| `VICTORY_VIEW_CACHE` | 0 (off) | number |  | live |  | Keeps buffer views from one recording to the next; 2 also compares each with one made again. |
| `VICTORY_VIEW_COPY` | on (=0 turns off) | flag |  |  |  | Makes view copies in a staging descriptor heap instead of in place. |
| `VICTORY_VIEW_EXTENT` | on (=0 turns off) | flag |  |  |  | Copies up the whole extent a view shows rather than only the view's range. |
| `VICTORY_VIEW_GUARD` | on (=0 turns off) | flag |  |  |  | Write watch guards the other views of the same memory, not each address alone. |
| `VICTORY_VIEW_INDEX` | off | flag | yes |  |  | Root SRVs are read through the view heap by an index placed in the user data. |
| `VICTORY_VIEW_INLINE` | on (=0 turns off) | flag |  |  |  | Views stay inline in their records rather than each becoming a table entry. |
| `VICTORY_VIEW_LIMIT` | n/a (host probes the heap limit) | number | yes |  |  | Tool parameter: translates as on a host whose view heap has this null slot. |
| `VICTORY_VIEW_THREADS` | 4 (6 for the records pool; clamped 1 to 16) | number |  |  |  | Threads that make descriptors and records. |
| `VICTORY_VRAM_CLAMP_MB` | off | number |  |  |  | A budget of this many MB in every place the layer reads the card's budget, if it is lower than the system's: starves the layer's accounting on purpose (the system is not starved). |
| `VICTORY_VRAM_HOLD` | off | flag |  |  |  | Keeps the hot allocations in the card's memory: residency priorities on every hot allocation (maximum for render targets and depth, high for the other textures made whole and the card buffers), the trim of heaps with no tile, and the limit of the card's whole use past the budget (`VICTORY_VRAM_OVER_MB`, 400 here). |
| `VICTORY_VRAM_HOG_MB` | off | number |  |  |  | Holds this many MB of the card's own memory from the first submission, at maximum priority: another application's share, which the system really lacks (starves the card on purpose). |
| `VICTORY_VRAM_OS` | on (=0 turns off) | flag |  |  |  | Reads the kernel's statistics of this process's video memory (demoted bytes by priority class, allocations in a segment they do not prefer, evictions) and says them in the `vram os` line every 5 s; asks the system for budget change events. |
| `VICTORY_VRAM_OVER_MB` | off (400 with `VICTORY_VRAM_HOLD`) | number |  |  |  | How far past the system's budget the card's whole use may stand, in MB, before the texture room says no (free room inside blocks and heaps does not count against it). |
| `VICTORY_WAIT_ADDR` | off | flag |  | live |  | Blocks the title's wait loops on the address they watch (`WaitOnAddress`) after a few passes. |
| `VICTORY_WAIT_ASK` | off | flag |  |  |  | Asks whether memory is committed before waiting on it. |
| `VICTORY_WAIT_FORCE` | on (=0 turns off) | flag |  |  |  | Forces the held wait to finish across frames; =0 keeps it held. |
| `VICTORY_WAIT_BOOST` | off | flag |  | live |  | The relay thread and the heap-sync thread run at the highest priority while the lane waits for them (perf/lanewait1). |
| `VICTORY_WAIT_NICE` | off | flag |  | live |  | Replaces the title's busy-wait loops with eased waits. |
| `VICTORY_WAIT_ORDER` | off | flag |  | live |  | Gives a flush's copy refreshes to the threads costliest first. |
| `VICTORY_WATCH2` | off | number |  | live |  | Frames in a row (1: 3) a block must fault for it to be made private write-watched memory in place of its views (0 and unset: off, which puts every run back). |
| `VICTORY_WAIT_RESIDENT` | on (=0 turns off) | flag |  |  |  | Waits for named heaps or blocks to be resident on the card. |
| `VICTORY_WALLS_TRACE` | off | number |  |  |  | Logs read requests that fail (1) or all requests (2). |
| `VICTORY_WARM_SECONDS` | n/a (no limit) | number |  |  |  | Tool parameter: the shader warm-up stops taking new shaders after this many seconds. |
| `VICTORY_WARP` | off | flag |  |  |  | Uses the WARP software adapter for the shader test host. |
| `VICTORY_WATCH` | off | list |  |  | diag | Logs the 32-bit value at each listed RVA whenever it changes, polled every 5 ms. |
| `VICTORY_WATCHDOG_HOLD` | on (=0 turns off) | flag |  |  |  | Holds the title's watchdog byte so the watchdog stays paused; =0 leaves it alone. |
| `VICTORY_WATCHDOG_HOLD_MAX_S` | 900 | number |  |  |  | Seconds the watchdog pause is kept without a heartbeat. |
| `VICTORY_WATCH_LARGE_XMEM` | off | flag |  |  |  | Gives the title's blocks of 1 MiB and more from `XMemAllocDefault` a write-watched reservation (between 4 GiB and 2^40, like its other 64-bit memory), so the GPU side asks the kernel which pages were written instead of copying the block whole (the 21 MB upscaler buffer: 6.5 ms and 41 MB a frame "copied whole" in the processes where `quiet_skip` fails). Read once; compared between processes. Port of shreezzz's VIctory-NVIDIA #1038, with the address bounds Exopus asked for. |
| `VICTORY_WAVE_DEEP_SKIPS` | on (=0 turns off) | flag | yes |  |  | Wave-wide form that drops skips with scalars followed, so more code runs in every lane. |
| `VICTORY_WAVE_LOCAL` | on (=0 turns off) | text | yes |  |  | Gives each host wave its own wave for programs not run by every lane; =idiom refuses approximate ones. |
| `VICTORY_WAVE_OWN_BITS` | on (=0 turns off) | flag | yes |  |  | Allows a wave OR where not every lane runs, using each lane's own bits. |
| `VICTORY_WAVE_WHY` | off (any value prints) | flag |  |  |  | Prints to stderr why a program keeps 64-lane waves and why waterfall checks failed. |
| `VICTORY_WAVE_WIDE` | off for most programs, on for two named kernels (=1 forces on, =0 off) | flag | yes |  |  | Translates console waves run as two host waves in the wave-wide form with barriers in branches. |
| `VICTORY_WAVE_WIDE_AUTO` | off (=1 every program, or a comma list of program names) | list | yes |  |  | Takes the wave-wide form before "without skips, scalars followed" where the forms before it stopped at an exchange of the two host waves that only a deep-only skip keeps from some lane (the cascade-shadow rasters); refused where it puts a translator group barrier in a loop. |
| `VICTORY_WAVE_WIDE_FIRST` | a built-in list of one program | list | yes |  |  | Comma list of program names that take the wave-wide form before any approximate local form. |
| `VICTORY_WER` | off | flag |  |  |  | (fix/crashc) Lets Windows Error Reporting run after a crash, as before: by default the process ends itself (TerminateProcess with the exception code) once `crashes.log` is written, so a machine with WER `LocalDumps` set up writes no dump to `%LOCALAPPDATA%\CrashDumps` on C:. Also leaves the error mode alone (`SEM_NOGPFAULTERRORBOX` is set otherwise). Read once at start-up. |
| `VICTORY_WHOLE_CHECK` | off | flag |  |  |  | Diagnostic that checks a long range before it is copied whole. |
| `VICTORY_WIDE_BACK` | on (built-in default 1; =0 turns off) | flag |  |  |  | Copies back across ranges on several threads. |
| `VICTORY_WIDE_FILLS` | on if 4 or more CPUs (=0 turns off) | flag |  |  |  | Fills of several copies are done on several threads. |
| `VICTORY_WIDE_MERGE` | off | flag |  |  |  | Merges landings into title memory on several threads. |
| `VICTORY_WIDE_REFRESH` | on if 4 or more CPUs (0 off, 1 forces) | flag |  |  |  | Gives each copy's refresh to its own thread. |
| `VICTORY_WIDE_SPIN` | 0 | number |  | live |  | Microseconds a wide wait spins awake before sleeping; 0 does not spin. |
| `VICTORY_WIDE_TEXTURES` | on if 4 or more CPUs (=0 turns off) | flag |  |  |  | Uploads textures of several lists on several threads. |
| `VICTORY_WIDE_WHOLE` | on (=0 turns off) | flag |  | live |  | Copies a long unwatched range whole on several threads. |
| `VICTORY_WINDOWS_BAR_MB` | 0 (off) | number |  |  |  | Megabytes of window memory mapped through the bus and filled by the CPU. |
| `VICTORY_WINDOWS_OWN` | off | flag |  |  |  | Windows in the air read the bytes they were prepared with. |
| `VICTORY_WINDOW_KB` | 4096 (1024 with VICTORY_RAM_LEAN=2) | number |  |  |  | Grid in KiB that title-memory windows are cut on; a power of two from 64 to 4096. |
| `VICTORY_WINDOW_MAX` | n/a (no limit) | text |  |  |  | Limits the title's window size to WIDTHxHEIGHT when smaller than the display. |
| `VICTORY_WINDOW_TAILS` | off (on with VICTORY_RAM_LEAN=2) | flag |  |  |  | Windows of asks without a length begin at the ask instead of the grid line. |
| `VICTORY_WRITE_SITES` | off (unset) | path |  |  |  | File naming title write sites that are made to look first (flags, registers). |
| `VICTORY_YIELD_EASE` | off | flag |  | live |  | Turns a title thread's long run of `Sleep(0)`/`SwitchToThread` into 1 ms sleeps. |
| `VICTORY_WRITE_SKIP` | on (=0 turns off) | flag |  |  |  | Skips comparing ranges known not to have been written since the last pass. |
| `VICTORY_XMA_DUMP` | off (unset) | path |  |  | diag | Directory the audio decoder saves its input context words and streams to. |
| `VICTORY_ZEROCOPY` | off | number |  |  |  | Zero copy (perf/zero-copy): 1 the title memory the title declares read-only to the GPU (its page protection: constant rings, dynamic data) is read by the GPU in place through a heap opened on the title's own pages, no copy in the card's memory, no send up, no guard; given only to ranges the title is seen to write (the bytes sent up into it); 2 also title buffers of upload heaps with no unordered access. Process-level (read once); tasks zerocopy1. |
| `VICTORY_ZEROCOPY_SECTIONS` | on with VICTORY_ZEROCOPY (=0 keeps reserved) | flag |  |  |  | With VICTORY_ZEROCOPY the title's physical pages are made in sections committed whole (SEC_COMMIT; reserved if the host cannot commit that much), so the GPU side can open them as one heap; 0 keeps them reserved, and view memory stays copies. |
| `VICTORY_ZEROCOPY_OBSERVE` | 90 | number |  |  |  | Frames a declared range is watched (bytes sent up into it) before it is given to the GPU in place; 0 gives it at its first ask. |
| `VICTORY_ZEROCOPY_MIN_UP_KB` | 16 | number |  |  |  | KiB a frame the title must write into a declared range (sent up) for it to be given in place. |
| `VICTORY_ZEROCOPY_CELL_MB` | 64 | number |  |  |  | The most MiB one in-place cell holds; a longer declared range is cut in cells on a grid of this size. |
| `VICTORY_ZEROCOPY_MB` | 512 | number |  |  |  | The most MiB of title memory the zero-copy classes hold in place at once. |
| `VICTORY_ZEROCOPY_MIN_KB` | 64 | number |  |  |  | With VICTORY_ZEROCOPY=2: the least KiB of a title buffer of an upload heap to be placed. |
| `VICTORY_ZEROCOPY_BUFFER_MB` | 64 | number |  |  |  | With VICTORY_ZEROCOPY=2: the most MiB of such a buffer. |
| `VICTORY_XMA_MMCSS` | off | flag |  | live |  | The XMA decoding thread joins the multimedia scheduler's "Pro Audio" task, above ordinary threads when every core is busy. |
| `VICTORY_XMA_PRIORITY` | highest | text |  |  |  | Audio decoder thread priority: normal, critical, anything else highest. |
| `VICTORY_XOR_READBACK` | on (=0 turns off) | flag |  |  |  | (integ/validation-23) Lands the read-back of textures the title reads on the CPU in the XOR tile modes too. |
| `VICTORY_XOR_UPLOAD` | on (=0 turns off) | flag |  |  |  | Uploads XOR-swizzled textures by the tile configuration; =0 refuses them. |

Names that appear only in tests, as placeholders or in comments (no behaviour): `VICTORY_A`, `VICTORY_B`, `VICTORY_BCPACK_CASES`, `VICTORY_BCPACK_TABLES`, `VICTORY_BENCH_CBV`, `VICTORY_BENCH_CONTAINER`, `VICTORY_BENCH_CS`, `VICTORY_BENCH_DUMP`, `VICTORY_BENCH_FILE`, `VICTORY_BENCH_GROUPS`, `VICTORY_BENCH_HOLES`, `VICTORY_BENCH_N`, `VICTORY_BENCH_REPS`, `VICTORY_BENCH_S`, `VICTORY_BENCH_THREADS`, `VICTORY_BENCH_USER`, `VICTORY_BENCH_VIEWS`, `VICTORY_BENCH_WARP`, `VICTORY_BENCH_WAVE`, `VICTORY_BLOCK_WAY`, `VICTORY_CONSOLE_DXC`, `VICTORY_DIFF_ONLY`, `VICTORY_EXIT_CHILD`, `VICTORY_HOST_LOCK_CHILD`, `VICTORY_NONE_SUCH`, `VICTORY_NO_SUCH_LIST`, `VICTORY_PROBE`, `VICTORY_REF_PS`, `VICTORY_REF_VS`, `VICTORY_SAVE_CHILD`, `VICTORY_SAVE_OP`, `VICTORY_SAVE_STOP`, `VICTORY_TEST_D3D_DEBUG`, `VICTORY_TEST_DUMP`, `VICTORY_TEST_KEEP`, `VICTORY_TEST_ROUNDS`, `VICTORY_TILES_TEST_CARD`, `VICTORY_TRAP_LOG`, `VICTORY_XMA_REFERENCE`, `VICTORY_XMA_STREAMS`.
