# Ray tracing in this fork: what the title does and what has been built

Status, 2026-11-27 (main ea965a797 and the branch that adds the notes below):
**with `VICTORY_BVH_BUILDER=1` rooms get their indirect light** (runs light-10,
light-11, n19 on a 7900 XTX), for some 40 ms more of the card's time a frame
there (the dorm: 75 of 90 ms busy against 34 of 64). Off by default. The first
whole run on an RTX 4060 (8 GB) reached the world and the cell with the builder
on: some 15 % more a frame then (the card was the limit), 4.5 GB more of the PC's
memory, the card's memory over its budget, dark dots in the window and a face
turned from the light still black. Since then the title's hang watchdog is
paused for our stalls (the crashes before the world were that) and
the fault limit below is 4 times higher; no run of the builder has been made
since, so what follows says what the code does, not that the picture is right.
**`VICTORY_AMBIENT=1`** puts an estimate of that light in its place for next to
nothing, and rests by itself once the builder has run (below).

Update, 2026-11-28 (`integ/validation-23`): the builder is still off by default, and the picture is still wrong with it
on. The title's builder (53 compute pipelines) runs with `VICTORY_BVH_BUILDER=1`, and the traversal is an emulation of
`image_bvh_intersect_ray` in DXIL (bit-exact in 311 cases checked, no `RayQuery`); DXR was ruled out (the layer does not
see the geometry, and 64 loops read node bytes). With it the card works about 16 ms and the lane about 18 ms more and
the PC uses about 3 GB more. The main suspect for the wrong picture is overlapping dynamic structures: the title reads
the compacted size of a structure one or two frames before the card writes it (8 of 65 were whole in a run of 2026-11-25).
`VICTORY_BVH_SIZES=off|wait|predict|both` (below) is the experiment: `predict` writes the size learned for a structure into
its slot before the title reads it, and a frame-by-frame model says it misses only the first two questions of each
structure; it has not been run in the game. The test of a box emulated in DXIL misses a ray parallel to an axis on the
maximum face. The ray-tracing pair below is on by default since 2026-11-28 (the poster is the console's pale score with it,
purple without; about 10 ms a frame).

## What the builder switch changes

Without it the title still dispatches every trace, shading and probe program of
its ray-traced light, and they run on structures that were never built (the
static ones are shipped packed and only the builder unpacks them), so rays find
nothing. With `VICTORY_BVH_BUILDER=1`:

| | off (default) | on |
|---|---|---|
| the builder's 53 stages (unpack, build, refit, copy) | dropped | run, all or none per frame |
| the programs that shade ray hits (~1,000 pipelines, 540 to 800 dispatches a frame) | left out (no host pipeline, nothing recorded: every ray misses, they write nothing); `VICTORY_RT_RESOLVE=1` makes and runs them (all miss) | run |
| the probe ray activation (1 dispatch a frame) | runs; `VICTORY_ACTIVATE_RAYS=0` leaves it out: tiles of the screen probes are then never marked and keep what they held, which shows as blocks of the picture's tiles (and runs without it showed the white-out) | runs; `VICTORY_ACTIVATE_RAYS=0` leaves it out |
| trace programs (probes, visibility buffer, irradiance cache, shadows, reflections) | run on empty structures | run on the built ones |
| title memory by address (`memory.rs`) | only what a stray trace touches | the arenas: about 1 GB in 19 arenas in a run of the opening; by the code each page is twice in the PC's memory (reserved and staged) and once on the card, twice while shader writes are compared (`shadow::Card::before`) |
| the indirect-light stand-in (`VICTORY_AMBIENT`, `VICTORY_AMBIENT_AIR`) | applies | runs as a floor under the traced light (RTB4; `VICTORY_AMBIENT_RT=0`: it rests once the builder has run, which left a cell wall at ~28 % of its linear light) |

Cost of the hit-shading programs being made by default: about 1,000 compute pipelines, ~10 minutes
of compiling on a cache that has never made them (a cache warmed before this default has none of
them: the book of pipelines records what a run makes, so the first run writes them down and every
run after warms them; `known::seed_compute` could seed them without a run but nothing calls it).
A compute dispatch waits for its pipeline (up to `VICTORY_COMPUTE_WAIT_MS`, 120 s, the frame's own
requests made first), so on a cache that has never made them the first minutes of the world stall
while they compile: warm the cache once (a warm-first run) before measuring or playing. Runs measured
with both on (the builder off, warm): 96 to 109 ms a frame, the card 63.5 to 87.7 ms working, no
slower than with both left out.

The builder is the title's own, from its structure-builder library: bottom levels
from vertex and index buffers (skinned and animated meshes from the output of the
title's skinning programs, refitted every frame), top levels from instance
descriptors, with the compacted size read back by the title. The fork does not
make any DXR structure. So **anything that skips the skinning that only feeds the
structures (upstream #3536, `VICTORY_SKIP_BVH_SKINNING`) must stay off with the
builder on**: the structures of characters would be built from stale vertices.

## What the title does

The title's indirect light (probes, bounce, reflections) and the
shadows of its lamps and sun are ray traced. Without them, anything the sun
does not hit directly is black: interiors, the shadowed side of a face, rooms
lit only by lamps.

The title does not use a ray-tracing API:

- Traversal is ordinary compute-shader code: a per-thread stack in shared
  memory, and loads through raw 40-bit addresses of title memory.
- The static world's acceleration structures ship pre-built in the title's
  data, in the console GPU's native node format (64-byte nodes: box nodes with
  four children and 16-bit float bounds, 128-byte box nodes with 32-bit float
  bounds, triangle nodes, instance nodes). They are unpacked on the GPU.
- A set of builder programs (from the title's `XboxBvhBuilder.dll`, 52 compute
  programs) builds and refits the dynamic structures on the GPU every frame.
- Only the per-node test is hardware: the instructions
  `image_bvh64_intersect_ray` and `image_bvh_intersect_ray`. One call tests a
  ray against a box node's four children (returning the hit children, nearest
  first) or against a triangle node (returning the intersection's numerator,
  denominator and barycentric numerators).

So mapping this onto the host's own ray tracing (DXR) is not practical: the
layer would have to know the geometry behind structures the title never
describes to it, and the traversal loops live in 64 of the title's own
programs. This fork runs the title's builder and traversal as translated
shaders and emulates the one instruction.

## What this fork adds

1. **The builder programs translate** (all 52, with host pipelines on the RX
   7900 XTX; the title creates 53 such pipelines). They pass buffer addresses in a spilled parameter table
   rather than in descriptors. Added: the spilled user-data table, root
   unordered-access views (translator and host binding), byte and 16-bit buffer
   accesses, and several control-flow shapes.
2. **Title memory by raw address from shaders.** A directory with one entry per
   64 KiB of title address space leads a shader to the layer's host copy of
   that memory; loads, stores, atomic add/sub and float min/max go through it.
   Before a dispatch the host makes ready the memory its root views and root
   constants name.
3. **The ray test, emulated in DXIL.** Four slab tests and a sorting network
   for box nodes; a watertight ray/triangle test for triangle nodes; both forms
   of the instruction. A plain Rust reference lives in
   `crates/victory-shader/src/bvh.rs`; tests run the emitted DXIL on the GPU
   over 311 ray/node cases and compare with the reference bit for bit.
4. **The trace and shading programs translate** (59 of 64 trace programs, and
   the irradiance-cache shading program). This needed lane masks treated as
   plain numbers on some paths, and exact forms for programs written for
   64-lane waves running on a GPU with 32-lane waves.
5. **A safety rule on the host side.** The builder's stages run only while
   every builder pipeline the title has created has a host pipeline; otherwise
   none run (`VICTORY_BVH_BUILDER=1` asks for it; `VICTORY_BVH_QUARANTINE=1`
   also keeps the builder's stores out of title memory, for a first test). A
   partly working builder wrote garbage bounds into title memory and crashed
   the title.

## The structures (from dumps of the arenas, `VICTORY_MEMORY_DUMP`)

- Header, 64 bytes: dword 0 the version 6 in the low half and marks in the high
  (0x8000 bottom level, 0x4 compacted, 0x2 rehydrated, 0x100 still packed),
  dword 1 the size in 64-byte nodes, 3 the number of elements, 4-9 the bounds,
  10 the offset of the box nodes, 12 the root's node pointer, 13 the offset of
  the elements, 14 the offset of the parent table (from the header; the static
  ones' index counts the leaves too, so it is negative).
- An instance is 128 bytes at the top level's offset 13: a 3x4 matrix in dwords
  0-11, id and mask, flags, the root pointer (bit 30 set for static ones), the
  bottom level's address in 256-byte units.
- The static world's structures are shipped **packed ("dehydrated")** and
  unpacked in place, once, by DecompressHeader, Box32/Box16Rehydration and
  LeafRehydration when they have been streamed in (3,000 in the opening).
- Dynamic ones are built, their compacted size read back by the title from a
  small buffer, and copied to a place of that size.

## How title memory by address is held (`memory.rs`)

Pages of 64 KiB in arenas on the card, whole title buffers in their own copies,
pages with small title buffers as windows of title memory. The module's
comment has the rules. In short: what the builder stores stays on the card
(only small title buffers it was given to write come back); a packed structure
goes up whole when the builder comes to it; title buffers take its stores only
after it was given them as an unordered access view.

| variable | does |
|---|---|
| `VICTORY_BVH_BUILDER=1` | the builder's stages run; the hit shading and the probe activation are not left out; the stand-in rests |
| `VICTORY_BVH_CALLS=1` | RTB1 (`bvhcalls.rs`): the title's calls to the builder library are counted (the library takes the D3D12 ray-tracing API's descriptions: geometry descs with vertex and index buffers, instance descs, refit flags). A line every 10 s: builds and refits, bottom and top levels, geometries, triangles, vertices, instances, distinct structures, unpackings, size questions. Counting only: the wrappers call the library's own methods with the title's arguments. Works with the builder off. Read before sizing anything that keeps real structures on the card |
| `VICTORY_BVH_GEOMETRY_READY` | RTB2 stage 2a (`geoready.rs`, `bvhcalls.rs`, `memory.rs`): with the builder on (default on then, `=0` off), the library's unpack and batched-build wrappers name the geometry descriptions' index, vertex and transform buffers and the next builder dispatch makes their pages ready; before, a structure unpacked while those pages were missing kept zero triangles. Host only (no cache key). A line every 10 s: ranges named, MB made ready, late pages. Idea from VIctory-NVIDIA's #3265 |
| `VICTORY_RT_RESOLVE=1` | without the builder: the programs that shade hits are made and run (all miss; about 1,000 pipelines, 13 to 15 minutes of compiling on a cache that has never made them). The default follows the builder: left out without it, run with it |
| `VICTORY_BVH_INVERTED_MISS=1`, `VICTORY_BVH_FAULT_READS=1`, `VICTORY_BVH_COHERENT_GLC=1` | RTB3 stages 2b-2d, translator switches that act only with the builder on (re-implementations of VIctory-NVIDIA #3067, #2108, #3063): the box test misses an inverted box (the empty slots the builder leaves no longer come first), a node test asks for the page of its node only where it reads it, and the builder's memory views are plain except in programs whose ISA sets `glc` or `dlc`. All in the shader cache key by the text of the variable; off, nothing changes in the code written. |
| `VICTORY_SHADER_LOOP_LIMIT_OF=<hash>:<limit>,...` | RTB3 stage 2d: every loop of the programs named has that limit (the builder's rehydration programs: lanes past a structure's last node go round up to 255 times). Ids only in the environment. |
| `VICTORY_BVH_MISS=1` | without the builder: every node test misses without reading the node (a box has no child, anything else is the triangle miss), so a walk ends where it began and the programs that walk structures read no title memory and note no page found empty. The answer for nodes of zeros (what unbuilt structures hold) is the same, tested on the card and WARP; off by default; part of the shader cache's key |
| `VICTORY_ACTIVATE_RAYS=0` | the probe activation is left out (on by default, with or without the builder) |
| `VICTORY_MEMORY_FAULT_PAGES=<n>` | the most pages taken from faults in a run (8192; it was 2048 and was spent in seconds) |
| `VICTORY_MEMORY_CARD_OVER=1` | a copy by address goes on the card even when the card is over its budget (else it is in the PC's memory, read over the bus: the log says so, `a copy is in the PC's memory`) |
| `VICTORY_BVH_FENCES=0` | no fences around the builder's buffer atomics (beloooo's 72e748ea has them too) |
| `VICTORY_BVH_SIZES_WAIT=1` | submissions that ask for structures' sizes are waited for (off: no help, slow); the same as `VICTORY_BVH_SIZES=wait` |
| `VICTORY_BVH_SIZES=off\|wait\|predict\|both` | with the builder: what is done about the compacted sizes the title reads (`sizes.rs`): nothing, wait for the card, write the learned size into the slot before the title reads it, or both (off) |
| `VICTORY_BVH_LEAN=1` | RT3, with the builder: the arenas have tiers (a hard share of the card, `VICTORY_BVH_CARD_MB`, 640; the rest in the PC's memory), the directory is always on the card, dynamic pages go to the card first, the compacted sizes are predicted unless `VICTORY_BVH_SIZES` says another; the pages taken from faults are limited to 65,536 unless `VICTORY_MEMORY_FAULT_PAGES` says another; the log says what the tiers did (`title memory by address, tiers`) |
| `VICTORY_BVH_PAGING=1` with `VICTORY_BVH_PROBE=1` | RT3: pages move between the tiers by use. `PROBE` is a translation switch: a directory entry may carry a flag (`MEMORY_PROBE`) and a program that reads such a page notes its number in the faults list as it reads, so the host learns which pages are used without any access lost; one queue and enhanced barriers are needed |
| `VICTORY_BVH_LAZY=1` | RT3 (live in the A/B): the pages of a range the builder was given to write are looked at once, the sweep does the rest |
| `VICTORY_BVH_BOUNDS=0` | the builder's accesses are not bounded |
| `VICTORY_BVH_TRACE=1` | logs what sizes are asked, when they came, and the copies (diagnostics) |
| `VICTORY_BVH_QUARANTINE=1` | nothing it stores comes back to title memory |
| `VICTORY_MEMORY_CARD_MB` | the most of it on the card (4096) |
| `VICTORY_MEMORY_DUMP=<folder>` | a file `go` there writes the arenas out (diagnostics) |
| `VICTORY_UPLOAD_LOW=0`, `VICTORY_LENT_HEAP=0` | lists' upload memory above 2^40, no view heap for lists without one, as before |

Every ten seconds the log has a line "title memory by address: ..." with pages,
dispatches, faults and what came.

## Known gaps

What stands between the builder and being on by default on an 8 GB card
(2026-11-27; the numbers are of the first whole run, which was on a build from
before the work on the card's time):

- **The card's memory.** The title's own copies already take the card to its
  budget in the world (7.4 to 7.6 GB in use against about 7 GB of budget), so a
  copy by address finds no room, and is made in the PC's memory, read over the
  bus with every step of every ray (`VICTORY_MEMORY_CARD_OVER=1` asks the card
  for it anyway; the first of them are said in the log).
- **The PC's memory:** 4.5 GB more in that run (the arenas above account for a
  part; the rest was not split).
- **The card's time:** 40 ms more a frame on a 7900 XTX; on the 4060 the first
  run took the cell from some 410 to 474 ms with the card the limit. The frame
  is limited by the submitting thread at about 90 ms with the GPU at about
  55 ms, so there are some 30 ms to give before the card is the limit again.
- **The fault limit.** A page that a shader finds empty is taken from the next
  frame on, but only 2,048 of them in all in a run, and a run with the builder
  had them spent in seconds, with 700 to 1,400 entries a frame in the fault
  list after (some of pages that are not memory of the title, which are turned
  down, and some of pages that are: how many of each was not counted). It is
  8,192 now (`VICTORY_MEMORY_FAULT_PAGES`); the
  periodic line of `memory.rs` counts the pages the limit turns away.
- **The first dispatch** of the builder makes its 53 programs on the title's
  thread (up to some minutes on a cold cache): the title's watchdog is held for
  it. A cache that has the builder's programs and the hit shading is needed
  first (a run with the builder and `VICTORY_PIPELINE_BOOK=1`, or `victory warm`
  with `VICTORY_BVH_BUILDER=1`, which does not leave the passes out).

- Dynamic structures overlap each other (8 of 65 good in run light-10, 48 of
  275 in light-15). Part of the cause, run light-11's trace (`VICTORY_BVH_TRACE=1`): the title asks for a new
  structure's compacted size, reads it one or two frames later without looking
  whether it is there, takes memory of that size and has the structure copied
  into it. Our submissions land up to two frames late; the title read what the
  slot held before, another structure's size, and the copy wrote over the
  neighbours. Waiting for a submission that asks (`VICTORY_BVH_SIZES_WAIT=1`)
  did not mend it and costs some 20 ms a frame (light-15): the title asks in
  every frame, and what it read was as old as before. Open.
- What a structure that was written over says of its size sent the builder's
  copy of it through gigabytes of other structures; bounded now
  (`VICTORY_BVH_BOUNDS`). Pages touched that are not there: 2,500 a frame
  before, 90 after (the dorm).
- The card's time in the dorm with the builder (timing run light-13, title's
  commands 84 ms): `CopyForBVHUpdate` 13.3 ms in 63 dispatches (before the
  bound), traces 24 ms (`RaytraceVBuffer` 7.9, screen probes 6.4, irradiance
  cache 3.5, primary probes 2.3, shadows 1.6).
- Captures made on 2026-11-25 (builder on or off) hang the card in a replay
  (cause unknown; do not try).
- (Mended: the five shadow-mask trace programs now translate, with a host
  table of addresses by slot.)
- An access to a page that is not there is lost (a read gives zero, a store is
  dropped).
- Not publicly documented, and assumed: the instruction's rounding, the order
  of two boxes entered at the same distance, and the result for a ray exactly
  through an edge.

## Without rays: the stand-in (`crates/victory-gpu/src/ambient.rs`)

Without structures every ray misses. The title's program that resolves the
diffuse light of its screen probes (`CS_ScreenProbes_TemporalResolve_*`, list
184 of a frame) then leaves the sky's light outdoors, nothing indoors, and in
blocks of tiles what the probes' memory held. `VICTORY_AMBIENT=<share>` raises
it to an estimate right after that program: the title keeps, for its own screen
traces, the light visible surfaces send out (`CS_CacheScreenSpaceRadiance`,
1280x720, the frame before); its mean in 64x36 cells is gathered at 160x90
points, each cell weighted by the share of the surroundings it covers, as a
directional value; each pixel takes it between the points by depth, with its
normal and a shade in creases. So level and tint follow the hour, the room and
its lamps. What the program left counts up to four times the estimate.

Where it can be put, and the crease shade, are beloooo's (VIctory-Belobug-AMD
06031237, 4f45ab88, cd9f78ce); `VICTORY_AMBIENT=constant:<level>` is that
fork's constant.

| variable | does |
|---|---|
| `VICTORY_AMBIENT=<share>` | the estimate, 1 all of it (unset: 0.8, from `defaults.rs`; `=0` leaves the title's own) |
| `VICTORY_AMBIENT=<share>,floor:<level>` | the estimate, and nowhere less than the constant (the estimate is the mean of what visible surfaces send out, so a room only a sun patch lights stays near black) |
| `VICTORY_AMBIENT=constant:<level>` | the same light everywhere |
| `VICTORY_AMBIENT_SHADE=<strength>,<metres>` | the creases (1,0.6) |
| `VICTORY_AMBIENT_AIR=<multiple>[,max:<level>]` | what the air scatters is bounded by a multiple of the light around (and by the constant `<level>`: the multiple alone grows with the room) (off: the brown veil in the day room stays with it, light-14) |

It rests once the builder has run (`pipeline::builder_lights`), also for the
frame or two the builder sits out after a stage it could not bind: the title's
own light then has the structures of the frames before, and the stand-in added
to it would flash. Before the builder's first run, or when it cannot run (a
program of it has no host pipeline), the stand-in is what lights the rooms. In
a run with the builder the light of the title feeds its fog and its diffusion
as it was made to, so nothing of the stand-in's fog, floor or air limits is
in the picture: the launcher's `VICTORY_AMBIENT` and `VICTORY_AMBIENT_AIR` can
stay as they are.

The title has several variants of the resolving program (seven in its
shaders). They have the diffuse light and the depth at the same shader
registers but at other places in their tables, so the stand-in finds them
by register in each program's own resource list. A program it cannot follow
says why once (`stand-in for the indirect light: skipped`), the first
dispatch it raises says `applied`, and every 256th frame a line per program
counts, since the last one, the dispatches raised and the ones not and why
(`ambient coverage:`).

## Where to look

- `crates/victory-shader/src/bvh.rs`: the reference for the node test.
- `crates/victory-shader/src/emit/lower.rs`: the lowering of the two
  instructions and of memory by address (`Lower::memory`).
- `crates/victory-shader/src/resource.rs`: address tracking for descriptors
  and raw addresses.
- `crates/victory-gpu/src/pipeline.rs`, `draw.rs`: the builder rule and the
  host side of root views and title memory.

## RT3: what the builder costs on an 8 GB card, and the tiers (`VICTORY_BVH_LEAN`)

The structures are the title's own, built and refitted by its own builder, and its 64 programs walk them through raw addresses: nothing here
is a ray-tracing acceleration structure of the host, so there is nothing to compact, evict or refit on our side. What the layer controls is
where the bytes are and what it spends to keep them. In the run that had the builder on the 8 GB card (the only one with the memory layer's
lines) the arenas were 1,230 MB in 21 arenas, the card had room for 592 of them (the layer keeps below its budget and the title's textures had
filled it), and every arena made after that was in the PC's memory, read by the card over the bus with every step of every ray; a skinning list
that read its copy that way took 50 ms against 4.5 on the card. The builder's 259 dispatches a frame call `memory::ready` under one lock, and
the call looked at 1,750 pages a frame (4-5 ms).

What RT3 builds, all of it off by default and behind `VICTORY_BVH_LEAN`:

1. **Tiers and a budget** (`bvhres.rs`, `memory.rs`): a card tier up to `VICTORY_BVH_CARD_MB` that the layer's own budget does not refuse, a
   host tier beyond it; a new page goes to the card while the share has room, static pages up to 70 % of it, so that the dynamic pages (the
   skinned meshes' structures, read and written every frame) that come later are not left in the PC's memory; the directory is always on the card.
2. **A reference bit that loses no access** (`VICTORY_BVH_PROBE`, `MEMORY_PROBE`): the host flags a rotating set of pages in the directory; the
   shaders read them as always and note their numbers; the host reads the notes once a frame. Which pages the rays use was never known; this
   says it, per tier, in the log (`pages used N % on the card ... in the PC's memory`), whether or not paging is on.
3. **Demand paging between the tiers** (`VICTORY_BVH_PAGING`): a page of the PC's memory that is used takes the place of a page of the card
   that has not been used in three flagged periods in a row. A move is one list: the card copies the page's bytes at the start of the first list
   of the frame that comes to memory by address (a barrier on each side), the directory is changed at that list's submission and its refresh sends
   the entry before the list runs, so the new place is read only by what runs after the copy and the old one by what ran before; nothing waits and
   nothing reads a place that is not filled. One queue (not `VICTORY_ASYNC_COMPUTE=2`) and enhanced barriers are needed, else no paging.
4. **Lazy look at the builder's ranges** (`VICTORY_BVH_LAZY`, live in the A/B).
5. **The sizes** are predicted (`sizes.rs`) unless `VICTORY_BVH_SIZES` says another.

What is not built, and why: a rebuild-once-and-refit scheme, `PREFER_FAST_TRACE`, a distance or instance cull and lower-detail geometry all
need the builder's inputs (vertex and index buffers, instance descriptors, prebuild information), which are inside the title's library, not
visible to the layer (RT2 section 3); the title already refits its skinned meshes every frame, ships the static world packed and rehydrates it
once. The builder on the async compute queue is the title's own lists on `VICTORY_ASYNC_COMPUTE=2`; paging stays off with it.

RTB4 (builder on, dark walls): with the builder on the stand-in used to rest, and a cell wall was at ~28 % of the linear light it has with the stand-in (luma 37 against 66; the stand-in is 68 % of that wall's light, gi3b): the title's traced light added next to nothing. `VICTORY_AMBIENT_RT` is now on with the builder (`=0` restores the rest; live in the A/B). A log line every 10 s, `indirect executions of the ray-tracing hit shading per frame ...: N run, M dropped`, says whether the hit shading, which runs with the builder (`make::hits_run`), is really executed or dropped at its indirect call.
