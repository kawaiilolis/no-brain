# Game logic regression tests (Step 16b)

`game_logic_test.cpp` tests the pure C++ gameplay logic in `src/game.cpp` / `src/game.h`
without creating a Vulkan device or a window:

- bullet pool (32 slots), firing direction, single-step integration, lifetime / bounds despawn;
- bullet → enemy collisions (HP decrement, one enemy per bullet, Dead / non-Enemy ignored);
- `Dead` as a real FSM state (`enemyStateName`, `fsmNextState`, `setEnemyState`,
  `updateEnemy`, `updateEnemyBehavior`) and `updateEnemyRespawn()` as the only owner
  of the Dead timer and the only way back to `Idle` at home with full HP;
- log contract (captured via `std::cout`): `[Bullet] fired ...`, `[Bullet] hit enemy[i] -> HP h/m`,
  `[Enemy] enemy[i] dead -> respawn in 3.0s`, `[Enemy] enemy[i] respawned at home (x, y) with HP h/m`,
  `[Combat] player hit by enemy[i] -> HP h/m, invuln=X.XXs (overlap edge)` — the dead line is
  emitted once per death and the respawn line once per respawn;
- edge-triggered contact damage: only a non-overlap → overlap transition inside `Attack`
  deals 1 HP; standing inside an Attack enemy never damages twice (even with
  `--invuln-time 0` or after invulnerability expires); contact must break and re-enter;
  `invulnTimer > 0` blocks a fresh edge; at most one hit per frame; `invulnTimer` clamps at 0;
  non-Attack / Dead / non-Enemy / separated / edge-touching contacts never damage;
- win/lose priority (`checkWinLose`), state names, `makeBulletEntity` field copies.

Not covered here (verified by the live run, see the main README): the 8 Hz player blink
(`entityTint` lives in `src/main.cpp` and depends on `simulationTime_` / `gameState_`),
the worker-1-only bullet draw, HP flag wiring in `makePlayerEntity`/`makeEnemyEntity`,
and the MLP/Dead skip in `applyMlpDecisions` (also in `main.cpp`).

## Build and run (standalone, MSYS2 UCRT64 g++)

From the repository root (set `%MSYS2_ROOT%` to your MSYS2 install directory):

```powershell
& "$env:MSYS2_ROOT\ucrt64\bin\g++.exe" -std=c++20 -Wall -Wextra -Isrc tests/game_logic_test.cpp src/game.cpp -o build/game_logic_test.exe
.\build\game_logic_test.exe
```

Exit code `0` = all checks passed; the last line prints `==== N/N checks passed, 0 FAILED ====`.

## Or through CMake (optional target, OFF by default)

`BUILD_GAME_LOGIC_TEST` defaults to `OFF`, so `build.bat` and the normal `all` target are
unchanged (no extra compilation, no extra warnings):

```powershell
cmake -S . -B build-test -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="$env:MSYS2_ROOT/ucrt64" -DBUILD_GAME_LOGIC_TEST=ON
cmake --build build-test --target game_logic_test
.\build-test\game_logic_test.exe
```

`build-test/` is a local scratch directory; it is not used by `build.bat` / `run.bat`.
