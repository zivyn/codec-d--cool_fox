# Playing it

A guide for someone who downloaded a release and wants to play: how to run it, what works, what does not, and what to do
when something goes wrong. For how it works inside, see the [README](../README.md), [switches.md](switches.md) and
[architecture.md](architecture.md).

**Honest summary.** The game starts, runs and plays on an 8 GB NVIDIA card (RTX 4060 class) with 32 to 40 GB of RAM, but
slowly (about 11 to 15 frames a second rendered, about twice that shown with frame generation), the first start takes
minutes, and the picture is darker and colder than the console's. The prologue, from the cell to the store, is what has been
tested. **Nothing after the store has been played on a current build**, so expect surprises there. This is a work in
progress, not a finished port.

This guide describes `integ/validation-49c` (`49bc1d283`), the candidate for the next `main`. The current `main` is
`integ/validation-48`; the text says where 49c differs. A build older than that lacks some of the parts below. Anything
marked **(unverified)** was written from the code and our notes, not seen working on a PC.

## Requirements

- **The game, your own copy:** a complete dump of the Xbox Series title, in a folder on a drive with room to spare. Nothing
  from the game is in this download, and none of it may be added to this repository (the [asset policy](asset-policy.md)).
- **Windows 10 or 11, 64-bit**, a CPU with AVX2, and a Direct3D 12 graphics card with shader model 6.6 and mesh shader
  support (an NVIDIA RTX card, in practice; AMD and Intel are not tested, **unverified**).
- **Memory:** the test PC has 40 GB. The game process holds about 20 GB while playing and up to about 27 GB during the first
  start. 32 GB of RAM is a sensible floor and 40 GB is comfortable; with 16 GB it probably does not fit (**unverified**).
  Keep the Windows page file on (system managed) and close browsers and other big programs before the first
  start.
- **Video memory:** tested on 8 GB. Frame generation is turned on automatically only when the card's memory budget is at
  least 6,500 MB, so a 6 GB card runs without it. Less than 8 GB has not been tried.
- **Disk:** the cache is about 1.5 GB on the test PC after a few runs (shaders 0.5 GB, pipelines 0.8 GB, patched game
  images 0.2 GB) and may grow. It can be deleted at any time; deleting it brings back the long first start.
- **For DLSS and frame generation:** a GeForce RTX card (frame generation needs an RTX 40 series or later), recent NVIDIA
  drivers (which version is **unverified**), hardware-accelerated GPU scheduling switched on in Windows (Settings, System,
  Display, Graphics, Default graphics settings), and NVIDIA's own files, fetched once with your yes (below).

The tested PC: RTX 4060 8 GB, Ryzen 5 5500, 40 GB RAM, Windows 11. Only that PC has run it.

## First start

1. Unpack the whole release into one folder: `victory.exe`, `dxil.dll`, `Play-VIctory.cmd`, `get-nvidia-dlss.ps1` (and
   `victory-diag.exe`, which you do not need to play).
2. Run `Play-VIctory.cmd "D:\Games\MyDump"` (or drag your game folder onto the file; or double-click and type the folder
   when asked). Nothing else needs setting.
3. On a GeForce RTX, once, it asks whether to download NVIDIA's DLSS files (about 70 MB, from NVIDIA, never from this
   project). `y` downloads; anything else is a no and it does not ask again. `Play-VIctory.cmd get-dlss` fetches them later.
4. The console prints where everything goes and what it chose (`files`, `upscaling`, `fluid mode`, `build`). Keep that text:
   it is what to send when something goes wrong.

**What happens, and how long.**

- The window opens and the title boots: about 100 seconds before anything moves on a warm start, and much longer on a first
  start. **Most of a first start is the title's own boot** (it loads its data and asks for hardly any shaders while it does),
  not our compile; the shaders the world needs are compiled on top of that and finish around when the world appears. The
  picture may stay black or frozen for long stretches. This is normal, and the title bar says which stage it is in.
- **First start on an empty cache:** about 21 minutes to reach the world, measured on the test PC with a build before
  `integ/validation-36`. Since then the compile runs in parallel and the ray-tracing programs that cannot work without their
  structures are left out. On a weaker PC (8 processor threads, 31 GB) a first start with a build of that kind took about
  12 minutes to the world, and a second start on the same cache about 11: the compile added only about 1.5 minutes, and
  roughly 8 to 9 minutes of both were the title's own boot. Expect 8 to 15 minutes on a first start, **not re-measured on
  the test PC**. The progress is on the **window's title bar**: `COMPILING SHADERS 412/1130 - ABOUT 4 MIN` (pipelines ready
  of pipelines asked for so far; the total grows while the game discovers more). Let it run.
- **Later starts:** about 2.7 minutes to the world, measured. Every start compiles a part of the pipelines again (about two
  minutes of that), so a start is never instant.
- Compiling again from scratch happens after you delete the cache, after a new graphics driver (the driver's own cache is
  new), and after switching DLSS on or off once (the title runs another game image, built on first use).
- Do not start the game twice at once, and do not use the PC for other heavy work during the first start: the compile takes
  most of the processor, and a start that fights another program for memory is slower and can freeze.

**Where the files go.** Everything goes into one folder, `victory-data`, **beside the folder of your game** (a game in
`D:\Games\MyDump` gives `D:\Games\victory-data`), never into your user profile or `%TEMP%`. Inside:

| Folder | Holds | Keep it? |
|---|---|---|
| `cache` | shader and pipeline caches, the patched game image | can be deleted any time |
| `data` | saves, the title's storage, its temporary folder and `crashes.log` (all in a folder named by the game's title id), screenshots | keep it: your saves |
| `home` | NVIDIA's DLSS files | can be fetched again |
| `logs`, `temp` | NVIDIA's own log files, the program's temporary files | can be deleted |

A game folder on `C:` keeps the files on `C:` and the start says so. Two things stay outside: the graphics driver's own
shader cache (`%LOCALAPPDATA%\NVIDIA\DXCache` and `D3DSCache`; the driver's control panel or a junction to another drive
moves it) and the few files Windows PowerShell keeps in your profile when it fetches the DLSS files. Before
`integ/validation-37` the default was `%LOCALAPPDATA%\victory`; that folder is no longer used, but at the first start the `saves` and `storage` of each title in its `data` folder are
copied into the new one (nothing is overwritten or deleted; the start says how many files).

## Controls and controllers

The game sees **one pad**, made of the keyboard and every real pad together, so unplugging a pad never shows "controller
disconnected" and you can play with either at any moment.

- **Xbox pads** (XInput, wired or wireless, up to four): plug in, nothing to set. Rumble works (the triggers' own motors are
  folded into the main ones). Tried in play.
- **DualShock 4, DualSense, DualSense Edge,** by USB or Bluetooth, read directly (no Steam Input or DS4Windows needed).
  Cross is A, circle B, square X, triangle Y, Options is Menu, Create, Share or the touchpad is View. Used only while no
  Xbox pad is plugged in. Written and tested in code, **not yet tried on a real pad by us**. Do not also run a remapper
  that makes the same pad an Xbox pad: you would get it twice.
- **Other gamepads** that Windows lists as a joystick are read in the common generic layout (buttons 1 to 12 as X, A, B, Y,
  LB, RB, LT, RT, Back, Start, L3, R3; triggers on/off only; no rumble). **Unverified**: a pad numbered differently is
  mapped wrong.
- **Keyboard,** always on: arrow keys are the D-pad, W A S D the left stick, I J K L the right stick, Z and C the triggers,
  Enter is A, Backspace B, X and Y are X and Y, Q and E the shoulders, F and H the stick clicks, Tab is View, Esc is Menu.
  The keys are by place on a US keyboard, so AZERTY and Dvorak keep the same positions.
- **Mouse:** the game does not get it by default. `VICTORY_MOUSE_CAPTURE=1` hides the pointer and passes the mouse, but
  whether the game reads a mouse at all is not known (**unverified**).
- Hot-plug works: plug pads in and out while playing.
- Not there: the in-game text keyboard for pads (the keyboard types), the F1 settings menu of another fork.

## Fluid mode: DLSS and frame generation

On a GeForce RTX, with the Series S profile the launcher selects, two NVIDIA features run by default once NVIDIA's files are
in `home`:

- **DLSS Super Resolution** does the game's upscaling (a 720p scene to 1080p, quality mode), in place of the game's own FSR.
  Needs any RTX card.
- **Frame generation (the "fluid mode"):** after every frame the game renders, a generated one is shown, so the screen gets
  twice the frames the game renders. Needs an RTX 40 series or later, all eight of NVIDIA's files (`Play-VIctory.cmd
  get-dlss` fetches them all), a memory budget of at least 6,500 MB, and hardware-accelerated GPU scheduling on. In this mode
  the textures get a smaller share of the card's memory (to leave room for frame generation) and are kept denser.

The start prints one line each, `upscaling` and `fluid mode`, saying what is on or, if not, which condition failed.

**The game's window must be in front.** Frame generation only runs while the game's window is the foreground window: click
away or Alt+Tab and you see only the real frames (the log says "window not focused"); come back and it resumes.

**Latency.** At about 11 rendered frames a second, frame generation holds the real frame back to show the generated one, so
the controls answer later than the doubled frame rate suggests (NVIDIA Reflex is on to take some of it back). If the delay
bothers you:

- press **Ctrl+Shift+F5** with the game's window in front to turn frame generation off and on again (the game still sees
  every key); or
- turn the mode off for good: `VICTORY_FRAMEGEN=0` (this also leaves its three memory settings off).

To turn parts off: `VICTORY_DLSS=0` turns Super Resolution (and with it the fluid mode) off and stops the download
question; the game's own upscaler runs. `VICTORY_FRAMEGEN=0` leaves Super Resolution on and frame generation off. How to set
a variable is in [the switches section](#switches-a-player-may-touch).

Not RTX, no NVIDIA files, or a card below the memory floor: no warning, one line at the start, and the game's own upscaler
runs.

## What is on by default, and why

The executable runs with its best known settings with no variable set (the `Play-VIctory.cmd` launcher adds none of them).
Each of these won a measurement on the test PC before becoming a default, and each can be turned off for a run by setting its
variable to `0` (how: [the switches section](#switches-a-player-may-touch)). At the start, with `VICTORY_LOG=info`, one log
line, `switches on by default in this build`, says what each is as read.

| Switch | What it does | Turn it off |
|---|---|---|
| `VICTORY_HEAP_PRIVATE` (since 46f) | Keeps the title's descriptor tables in memory the operating system can watch, so the game's threads stop taking page faults writing them. About 4 to 7.5 ms off the game's own frame. | `=0` |
| `VICTORY_UPLOAD_LEVELS`, `VICTORY_TEX_ONSCREEN`, `VICTORY_ROOM_PRIO`, `VICTORY_TEX_RECHECK_LATE=120` (since 46f) | The texture levers. Upload only the mip levels whose bytes changed, send the textures on screen first, give them video memory taken from textures that are not on screen, and look again, late, at textures the game rewrites. 68 % less texture upload, the cutscene 7.6 s shorter, finer textures where you look. | `=0` each (`ROOM_PRIO` brings `TEX_ONSCREEN` with it, so turn both off to drop both) |
| `VICTORY_DLSS_ROOM` (since 47) | With DLSS, keeps a margin under the lowest video memory budget of the last 90 seconds, so NVIDIA's code does not refuse an upscaling when Windows' budget flaps. 0 refusals in the last gate runs. | `=0` |
| `VICTORY_COMMIT_RESCUE` (since 50g) | When Windows refuses memory because the PC's commit is full, the game lets go of what it keeps for reuse and asks again before giving up, and holds the title's watchdog while the PC is short of memory. Does nothing while the PC has memory. | `=0` |
| `VICTORY_RESIDENT_ASYNC`, `VICTORY_SHARED_POOL`, `VICTORY_SHARED_POOL_AHEAD=28`, `VICTORY_LOCK_ASIDE`, `VICTORY_LIST_URGENT`, `VICTORY_ALIAS_RUNS`, `VICTORY_UNMAP_LATER`, `VICTORY_FENCE_EARLY` (since 51, the cutscene bundle; mode 3 since 54) | Less stalling in the opening cutscene and the first screens: the game's threads stop waiting for memory to be made resident and for each other's tables, the mapping calls of the title cost less, and fences are set sooner. In the pilot's cutscene runs the seconds spent in frames over half a second fell by about two thirds, with no picture difference. It keeps 28 blocks of 64 MiB (1.8 GB) of the PC's memory made at the first screens (fewer, or none, while the PC is short of memory). | `=0` each (`VICTORY_SHARED_POOL_AHEAD=0` makes no blocks ahead) |
| `VICTORY_MOSAIC`, `VICTORY_RECHECK_MS=2`, `VICTORY_TEX_WATCH_UPLOAD`, `VICTORY_BLANK_DEFER`, `VICTORY_UPLOAD_STABLE` (since 55, the face-defect fix) | A texture that the game fills a moment after it is uploaded (the waitress's face as random colour noise or black in the opening cutscene) is looked at again by the clock, told of a CPU fill at once by the write watch, a texture of all zeros is not uploaded before it is filled (2 s at most), and a re-upload waits for the memory to read the same twice. In the test starts: 0 face defects in 12 starts against 3 in 6 without; no cost in the 12-minute day. | `=0` each |
| `VICTORY_ONE_PASS`, `VICTORY_REFRESH_PRUNE`, `VICTORY_LANE_HIGH`, `VICTORY_PRESENT_THREAD=3`, `VICTORY_TABLE_READY` (since 55, the screen of the frame's work) | Less of the PC's processor time in each frame: a submission is prepared in one walk over its steps, the refresh of the copies leaves out what the game did not write, the thread that submits runs at the highest priority, the screen's present is made by a thread of its own, and a list does not bring the same texture view up to date twice. Each was a win of a pair of test runs; together they were not yet measured as a set. | `=0` each |
| `VICTORY_CARD_BEFORE_PIPE`, `VICTORY_SYNC_FOLD` (since 56, the screen of the submission's copying) | Less waiting of the thread that submits: the bytes of a submission are copied into the card's upload memory by helper threads while the thread records the list that sends them, and that list goes in the same call as the submission's own lists. | `=0` |
| `VICTORY_VRAM_TRIM` (since vgrow1) | Less of the graphics card's memory held for nothing: the scratch of the game's command lists is packed (about 400 MB less after ten minutes of play), and the texture blocks that cannot be emptied are left alone instead of being retried. Long sessions (over about 12 minutes) stay under the card's budget, so DLSS keeps working instead of answering out of memory. | `=0` |
| `VICTORY_VRAM_RELIEF` (since vgrow2) | When the card is at its memory budget the game gives memory back instead of only counting it: empty texture blocks and heaps go back at once, texture blocks that cannot be emptied stop blocking the ones that can, and a heap of rarely looked-at detail levels is emptied so the card can take it back. Only textures nobody looked at for 20 seconds lose detail, and they get it back when they are looked at again. | `=0` |
| `VICTORY_ROOM_GOVERN` | When the card runs short of memory, lowers the budget the game is counted against a little at a time, so textures lose detail instead of the game freezing. Does nothing while there is room. | `=0` |
| `VICTORY_HEAPS_EARLY`, `VICTORY_LAND_UNWATCH`, `VICTORY_PAGE_REFRESH=2` (since 41d and 40) | Move work off the thread that limits the frame: descriptor rounds ahead of a submission, no write watch on pages a landing wrote, and refreshes only of the pages the game wrote. A few milliseconds of frame. | `=0` each |
| The fluid mode (DLSS Super Resolution and frame generation, see above), `VICTORY_AMBIENT_GAIN=1.6`, `VICTORY_TEXTURE_TAIL_MB=1024`, `VICTORY_FRAME_BUDGET` | Upscaling and doubled frames; the stand-in indirect light (the picture would be darker without it); a blurred last mip instead of black for a texture that does not fit; and a 5 second cap on how long a frame waits for a shader, after which the draw is skipped. | See the table at the end |

Off by default, and best left alone unless asked: `VICTORY_XMA_CHAIN` (an audio fix that showed no gain),
`VICTORY_TILE_REST_MS` (a cutscene experiment), `VICTORY_DSP_CONVOLVE` (TV and reverb audio, by ear only), the
ray-tracing structure builder, and most of the 500 other switches in [switches.md](switches.md), which has the default of
each one.

## Saves

- The game saves through the console's save service, which this project provides. Saves are files in
  `victory-data\data\<title id>\saves`, and the title's own settings in `...\storage`. Back them up by copying the `data`
  folder while the game is closed.
- A write is committed in one step, so a crash or a kill during a save leaves the old save or the new one, never half
  (tested with a synthetic title, which kills the process at every step). A file held by a virus scanner or a backup program
  no longer makes the save disappear (a fix since `integ/validation-35`).
- **There is no Continue button.** That is how the game is: it resumes from its last autosave, and the one every run finds
  is "Prologue", which looks like a new game. It loads that autosave at each start (seen in the logs).
- **Unverified:** whether a later checkpoint is written and then resumed. Nobody has yet played far enough on a current build
  to see a second story save. If you do, and a restart starts you at the beginning, that is worth a report (with the log).

## Screenshots

With the game's window in front, **F12** saves the frame being presented as a PNG (SDR) into
`victory-data\data\<title id>\screenshots\shot-<time>-<n>.png`, never on `C:` unless the data folder is. The game's own
screenshot call saves there too. `VICTORY_SCREENSHOT_KEY=0` turns F12 off. Present since `integ/validation-36`. **Unverified:**
written, tested in CI, not yet pressed in the game by us.

## Performance

Measured on the RTX 4060 8 GB with the Ryzen 5 5500, in the prologue, warm cache, 1080p. The table below is from builds up to
`integ/validation-37`; the speed work since (the defaults in the next section) took a few milliseconds off the thread that
limits the frame, and frame generation still shows two frames for each rendered one (factor 1.95 to 2.05 in the last gate
runs). It has not been re-measured as a whole on 49c: expect the same range, a little better.

- **About 85 to 95 ms a frame in the middle of the range, 115 to 125 ms for the slowest one in a hundred:** 10 to 12 frames a
  second rendered. **With frame generation on, about 20 to 23 shown.** The title bar shows both: `VIctory 11 fps (frame gen 22
  fps) 90.0 ms/frame`.
- The limit is the CPU thread that prepares each frame, not the card (the card waits for it for part of every frame). A faster
  CPU core should help; a faster card alone will not.
- The game caps itself at 30. Reaching that, let alone 60, is the goal and is not close.
- **The opening loading cutscene is much slower:** about 250 to 310 ms a frame (3 to 4 a second), in every build since
  `integ/validation-28`. The texture settings that became defaults in `integ/validation-46f` cut about 7.6 seconds and 68 %
  of the texture uploads from it; it is still the slowest part of the game (see the known issues).
- It is smooth enough to look at, not smooth enough to call playable at normal pace in fast scenes. Frame generation helps what
  you see, not how the controls feel.
- Video memory sits at 6.7 to 7.0 GB of the 7.2 GB an 8 GB card offers. Close other programs that use the GPU.

## Known issues

From our defect table and the newest picture comparison against the console video (2026-11-29, builds `integ/validation-46`
to `-48`). "Not seen" means not seen on a current build, not proven gone. Frequencies are per game start, not per picture.
"What is being worked on" is the next experiment, not a promise.

**Picture**

- **A hard-edged dark shape on the left wall of the starting cell** (a head-and-shoulders silhouette, about a tenth of the
  frame). It is there from the first frame of a start and stays for the whole run, or it is not there at all: about 1 start in
  4 on 29 November (4 of 15 starts with a picture). Restarting the game is the only cure. Same camera and same lighting in a
  clean and a blotched start, so it is something the shadow pass leaves behind in some starts. *Being worked on:* a capture of
  the shadow targets at the same moment in every test start, to see what the blotched start has that the clean one has not.
- **The warm bounce light is missing.** In the cell the console's walls, window frame and bunk are warm salmon-pink where the
  sun comes in; ours are cold blue-violet and darker (15 of 15 starts). There is no real indirect light (the ray-tracing
  structures are not built), so a stand-in light is used (`VICTORY_AMBIENT_GAIN`, 1.6 by default). It fixed the hair, suit and
  poster colours, not the warmth. Characters seen from behind stay brown-black where the console's suit is still orange.
  *Being worked on:* a directional warm term from the window side, behind a switch.
- **The dayroom fog.** In the big room after the gate, an orange fog over the room, white "snow" patches on the floor and
  near-black silhouettes. It comes and goes inside one run (the same view clear at 10 seconds, fogged at 60, clear again at
  100 in one test), and was seen in 5 of 5 test starts at some moment. The floor behind the gate bars is blown near white.
  Corridors and the counsellor's office are clean (better than before). *Being worked on:* a five-way comparison of the
  ambient-air setting in that room and a measurement of the exposure.
- **Water:** dark squares on open water and dark slabs along the horizon are expected from the way the water's light
  programs run on a 32-lane card. The fixes are in the build but **off**, and nobody has yet reached the water to see
  (**unverified**).
- **Rare:** blocky hair (not seen on a current build) and objects or textures missing when the game creates more views than
  we allow (a cap of 1,000,000 against the game's 1,245,184).

**The opening cutscene** (the diner, before the cell)

- **It stutters:** 250 to 310 ms a frame, 3 to 4 frames a second, with long hitches, in every build since
  `integ/validation-28`. The texture settings of `integ/validation-46f` took about 7.6 seconds off it. It is the slowest
  part of the game, and nobody has yet found a way to shorten it further.
- **The waitress's face can be a field of random colour noise** (2 of 6 test starts), and the phone close-up can show a torn
  fan of stretched triangles (1 of 6). The first is a texture that is uploaded wrong in some starts; the fix since 55 (`VICTORY_MOSAIC`,
  `VICTORY_RECHECK_MS=2` and three more, on by default) showed 0 noisy faces in 12 starts against 3 in 6 without it. Some shots show smearing on the diner
  walk-in. Frames that are pure white are the scripted fades and the "PROLOGUE" title, not a bug.
- The very first scene ("NINE MONTHS AGO", the car, the close-up of the face) has no console reference to compare with.

**Sound**

- Music and sound effects work. **Sound from TVs and phones is silent and reverb returns are dry**, because the convolution
  that makes them is off (`VICTORY_DSP_CONVOLVE=1` turns it on for a try; its level was set by ear and not measured). A
  possible click at the seams between a voice's pieces is not fixed: the fix for it (`VICTORY_XMA_CHAIN=1`) is off because it
  saved carries but never resumed one in the test, so it changed nothing audible. Whether sound drops out on your PC is
  unmeasured. *Being worked on:* checks of the seams and of the reverb level in the next test runs.
- **No speech voices** (the game's text-to-speech is silent).

**Speed and stability**

- **Slow** (above), and **the cutscene slower still.**
- **The first start is long** (above).
- **Latency with frame generation** (above).
- **A frozen game that exits by itself:** the game has its own watchdog that kills it if its main loop stops for 30 seconds.
  It happened on stalls (a long compile, video memory full); none in the last gate runs. A watch in the build now writes a
  `STUCK` report when the game stops starting frames (see Troubleshooting). If it happens, see "VRAM full".
- **Past the store: untested.** The first street, driving, night, swamp, seaplane and marina have not been run on a current
  build, nor has the save of a later checkpoint.
- **No HDR** (the game runs SDR); the title's own screenshot and text-entry services are simple stand-ins.
- **Only one PC and one card have run it.**

## Troubleshooting

**Where the logs are.** The game writes **no log file of its own**: what it says goes to the console window it was started
from (the launcher sets the level to `warn`, which hides most of the useful lines). To keep a log, start it from a console
with the level raised and the text redirected:

```
set VICTORY_LOG=info
Play-VIctory.cmd "D:\Games\MyDump" > run.log 2>&1
```

A `run.log` of a long session is tens of megabytes: open it with an editor that handles big files, and search it rather than
loading it whole. The files the game does write are all in `victory-data` beside your game folder (table above):
`data\<title id>\crashes.log` (crashes), `data\<title id>\screenshots` (F12), and in `logs` the files NVIDIA's own code writes
(DLSS, frame generation). The window's title bar shows the frame rate and, on a first start, the compile progress.

**The game stands still, with no crash (a hang), and the console says `STUCK`.** A watch in the build looks four times a
second. When the game has not begun a frame for about 6 seconds, or a `Present` call of ours does not return, it writes
`STUCK n (why): thread ...` lines to the console, one per thread with its name and its stack as `module+offset`, at most a few reports a stand and a dozen a run. If a `Present` stays stuck for about 8 seconds it also turns frame
generation off from another thread, which is what a stuck NVIDIA pacer may be waiting for; the game then goes on without the
doubled frames. A `STUCK` block with the game coming back is a hitch you can mention; one that is followed by the game closing
is the most useful thing to send (with `VICTORY_LOG=info` to a file, as above). The game's own watchdog closes it after 30
seconds without a frame regardless. `VICTORY_STUCK_S=0` turns the watch off.

**Black window, or nothing happens for minutes at the start.**

- Look at the **title bar**. `COMPILING SHADERS n/m` means it is working: wait, even 10 to 20 minutes on a first start. Task
  Manager shows the CPU busy.
- Boot takes about 100 seconds before anything moves, even on a warm cache.
- If the title bar shows a frame rate but the picture stays black or wrong after the compile is done, try, one at a time
  (suggestions, **not tested as fixes**): `VICTORY_DLSS=0`, then `VICTORY_FRAMEGEN=0`, and report what the start printed.
- If the CPU is idle, nothing moves for 30 minutes and there is no crash, close it and report it with the log (below).
- The title's start has two prompts with loads between them (a sign-in screen, then a start screen): press Enter (or the pad's
  A) when each appears. Nothing presses it for you, and a screen left waiting looks like a hang.
- If it ends at once with a message in the console, read it first: a wrong game folder ("No game .exe in ...") or
  `victory.exe` not next to the launcher are the usual two. When you double-clicked, the window waits for a key.

**It crashed.**

- `victory-data\data\<title id>\crashes.log` has a line for every crash: what faulted and where. It is the most useful file
  to send. The game's own crash dump (a `.dmp` file) is in the `temp` folder beside it (**unverified** for a fresh install).
- A crash no longer writes a Windows crash dump to `%LOCALAPPDATA%\CrashDumps` on `C:` (since `integ/validation-36`; not yet
  checked on a real crash, **unverified**). If one appears (about 130 MB), you may delete it. `VICTORY_WER=1` brings the old
  behaviour back.

**"VRAM full", slowdown, freezes of many seconds, or the game closing after a freeze.** The card ran out of its memory
budget. In the log (run with `VICTORY_LOG=info`) this shows as `no card copy for a title buffer ...` repeating, or NVIDIA's
`out of VRAM` warnings. Two safeguards are on by default and act by themselves: the room governor (`VICTORY_ROOM_GOVERN`)
takes detail from textures when the card is nearly full, and the DLSS margin (`VICTORY_DLSS_ROOM`) keeps video memory free for
NVIDIA's upscaler. What to try:

1. Close everything else that uses the GPU: browsers with video, overlays, wallpaper programs, other games.
2. Turn frame generation off (`VICTORY_FRAMEGEN=0`): it takes video memory of its own (up to about 0.5 GB).
3. Give textures a smaller share (`VICTORY_TEXTURE_ROOM_PERCENT=70`, for example; textures get blurrier, and this value was
   not tested, **unverified**).
4. Restart: the cache is kept, so the next start is the short one.

**Controller not detected.**

- Xbox pad: it should work at once. Try another USB port or wake a wireless pad; the game takes about a second to see a
  pad again.
- PlayStation pad: close Steam, DS4Windows and other remappers first (they take the pad). Unplug any Xbox pad: the
  PlayStation reader is used only while XInput lists none (`VICTORY_DUALSENSE=1` reads both). With `VICTORY_LOG=info` the
  log says `PlayStation pad connected` or `generic gamepad connected`.
- Another pad type: a pad that is not listed in Windows' "Set up USB game controllers" cannot be read. If it is, tell us its
  name and what each button does.
- The keyboard works the whole time: use it to check the game itself responds.

**"DLSS: an upscaling was answered out of VRAM (39)" in the log.** NVIDIA's code refuses to upscale one frame when the
process is too close to the budget Windows gives it; that frame shows the one before, so you see a repeated or stuttering
frame. The build widens its margin by 64 MB (up to 256) after each such answer, keeps it for two minutes and the line says the
numbers (`dlss room` lines, at `info`). In the last gate runs there were none in about 5 minutes after the world in each of 3
starts; on a card with less than 8 GB, or with a browser or overlay using the GPU, expect them. If they repeat: close what else
uses the GPU, then try `VICTORY_FRAMEGEN=0`, then `VICTORY_TEXTURE_ROOM_PERCENT=70`. Report a run where they come in a stream
(a line count per minute is the useful number). `VICTORY_DLSS_ROOM=0` turns the margin off, and is for a comparison only.

**DLSS or frame generation is not on.** Read the `upscaling` and `fluid mode` lines at the start: they name what is missing
(files, a GeForce RTX, 6,500 MB of video memory, hardware-accelerated GPU scheduling). `Play-VIctory.cmd get-dlss` fetches
NVIDIA's files. It only shows twice the frames while the window is in front.

## Reporting a problem

Open an issue on the project's page, [zivyn/codec-d--cool_fox](https://github.com/zivyn/codec-d--cool_fox/issues). Please
include:

1. **The build** (the `build` line the start prints, or the name of the release) and your card, driver version, CPU and RAM.
2. **What the start printed.** Run it from a console and keep the text:
   `set VICTORY_LOG=info` then `Play-VIctory.cmd "D:\Games\MyDump" > run.log 2>&1` (the launcher uses `warn`, which hides
   most of the useful lines).
3. `crashes.log`, if it crashed, and the `STUCK` lines of the log, if it hung (above).
4. What you did and what you saw, with the title bar's numbers; a screenshot (F12) if the picture is wrong. For the wall
   blotch and the dayroom fog, say whether a restart changed it and at what time into the run you saw it (they are
   per-start and per-moment, see the known issues). Note that an
   issue is public: do not post anything you do not want shared, and never post or attach game files.
5. The files NVIDIA's software wrote, if DLSS misbehaves: `victory-data\logs`.

Do not attach the cache, the saves, or any part of the game.

## Switches a player may touch

The game takes its settings from `VICTORY_*` environment variables, and the good defaults are built in. This is the small
set you might want; every other one (more than 500, mostly for developers) is in [switches.md](switches.md), which has the
default of each. To set one for a run, in a console, in the same window and before starting:

```
set VICTORY_FRAMEGEN=0
Play-VIctory.cmd "D:\Games\MyDump"
```

(PowerShell: `$env:VICTORY_FRAMEGEN='0'` then `.\Play-VIctory.cmd "D:\Games\MyDump"`.) `=0` turns a switch off. A variable set
in the console wins over the built-in default. It lasts only as long as that console window.

| Switch | What it does |
|---|---|
| `VICTORY_GAME_DIR` | The folder of your game dump, instead of the launcher's argument. |
| `VICTORY_CACHE_DIR` | Put the shader and pipeline caches (and the patched game image) in another folder. |
| `VICTORY_DATA_DIR` | Put the saves, storage and `crashes.log` in another folder. Keep it off `C:` if the system drive is short of room. |
| `VICTORY_HOME` | Where NVIDIA's DLSS files are kept and fetched to. |
| `VICTORY_STREAMLINE_DIR` | The folder with NVIDIA's DLSS files, if you already have them elsewhere. |
| `VICTORY_CONFIG` | Path of a `victory.toml` settings file, instead of the one in the current folder. |
| `VICTORY_LOG` | How much is logged; `info` for a bug report (the launcher sets `warn`). |
| `VICTORY_DLSS` | `0` turns DLSS Super Resolution (and the fluid mode with it) off; `1` forces it on. |
| `VICTORY_FRAMEGEN` | `0` turns the whole fluid mode off (frame generation and its memory settings); `1` asks for plain frame generation. |
| `VICTORY_STUCK_S` | Seconds without a frame before the `STUCK` report of every thread's stack (6 by default; `0` turns the watch off). |
| `VICTORY_HEAP_PRIVATE` | `=0` gives the title's descriptor heaps back their old, slower memory (a few ms of frame). |
| `VICTORY_UPLOAD_LEVELS`, `VICTORY_TEX_ONSCREEN`, `VICTORY_ROOM_PRIO`, `VICTORY_TEX_RECHECK_LATE` | The texture settings that are on by default (the section above); `=0` turns each off. Try them off only to see whether one is behind a texture problem. |
| `VICTORY_ROOM_GOVERN`, `VICTORY_DLSS_ROOM` | The two safeguards against a full card (the section above); `=0` turns each off. |
| `VICTORY_MOSAIC` | On by default (`1`, since 55: the noise score the face-defect fix picks the suspicious textures by; `=0` off). `2` also looks again every frame at a noisy source (experimental). |
| `VICTORY_HOTKEYS` | `0` turns the Ctrl+Shift+F5 key off. |
| `VICTORY_FLUID_MIN_VRAM_MB` | The memory budget the fluid mode needs to turn on (6500 by default). |
| `VICTORY_POOL_COMPACT`, `VICTORY_BETWEEN_FIT`, `VICTORY_TEXTURE_ROOM_PERCENT` | The fluid mode's three memory settings; `=0` puts the first two back, a higher percent (90) gives textures more room. |
| `VICTORY_TEXTURE_TAIL_MB` | How far past its limit the card may go before a texture gets no detail at all (1024; `0` is the old, darker behaviour). |
| `VICTORY_AMBIENT_GAIN` | Strength of the stand-in indirect light: 1.6 by default; `1` is dimmer. |
| `VICTORY_SCREENSHOT_KEY` | `0` turns the F12 screenshot key off. |
| `VICTORY_ONE_PAD` | `0` shows each pad as its own player, instead of one merged pad. |
| `VICTORY_DUALSENSE` | `1` reads PlayStation pads even while an Xbox pad is plugged in; `0` turns off PlayStation and generic pads. |
| `VICTORY_JOYSTICK` | `0` turns off the generic (DirectInput) pad reader. |
| `VICTORY_TRIGGER_RUMBLE` | `0` drops the trigger motors' rumble instead of folding it into the main motors. |
| `VICTORY_MOUSE_CAPTURE` | `1` hides the pointer and passes the mouse to the game (does the game use it? unknown). |
| `VICTORY_DSP_CONVOLVE` | `1` computes the TV, phone and reverb audio that is silent by default (experimental). |
| `VICTORY_SKIP_BINK` | `1` skips the game's intro movies (from another fork; **unverified** here). |
| `VICTORY_COLD_START` | `0` turns off the first-start speed-ups and the title bar's compile progress. |
| `VICTORY_COLD_WORKERS` | `0` keeps the compile workers as they were before a first start used all the processors on a PC with 32 GB or less (and rested them when the game no longer waits). |
| `VICTORY_WER` | `1` lets Windows write its own crash dump after a crash (large, on `C:` if it is configured so). |
