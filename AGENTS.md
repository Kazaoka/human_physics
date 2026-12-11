# Project Guidelines (`F:\human_physics` — Human & Dog Physics Simulator)

This workspace is a local-only C++20 + WebGL + WebSocket rigid-body physics simulator (**not** tracked by Git). Every future session and turn must follow the rules below.

## Mandatory Documentation & History Maintenance

Because there is no Git commit history in this workspace, the Markdown files in [`docs/`](./docs/) serve as the single source of truth for specifications, user instructions, and handover state:

- [`docs/HANDOVER.md`](./docs/HANDOVER.md): Current version, verified capabilities, invariants, and quick-start commands.
- [`docs/SPECIFICATION.md`](./docs/SPECIFICATION.md): Architecture, coordinate/solver invariants, Human (16-body) & Dog (22-body digitigrade) specifications, 11 `HumanProfile` presets, and WebSocket protocol.
- [`docs/DEVELOPMENT_HISTORY.md`](./docs/DEVELOPMENT_HISTORY.md): Chronological archive of user instructions, bug reports, design decisions, and version milestones.

**Whenever you complete a code/UI/config change or resolve a significant design/behavior request from the user:**
1. Append a concise entry to [`docs/DEVELOPMENT_HISTORY.md`](./docs/DEVELOPMENT_HISTORY.md) recording the user's instruction/intent, root cause or design decision, modified files, and version.
2. Update [`docs/SPECIFICATION.md`](./docs/SPECIFICATION.md) and [`docs/HANDOVER.md`](./docs/HANDOVER.md) whenever architecture, physical parameters, UI/WebSocket contracts, or the current `VERSION` change.
3. Update [`web/guide.html`](./web/guide.html) when user-visible mechanics or UI workflows change substantially.
4. Perform these documentation updates **before** running `backup_project.bat --no-pause` so every backup ZIP in `backups/` contains synchronized source code and handover documentation.

## Core Physics & Architecture Invariants

- **Zero pre-authored animations & zero external libraries**: All motion must emerge at 120 Hz from `RigidBody`, `RevoluteJoint`, `FloorContactSolver`, and `computeSupportPolygonAndLoads` (static `/MT` CRT build depending only on `KERNEL32.dll` and `WS2_32.dll`).
- **Solver stability rules**:
  - Never add/subtract deltas directly to `Pelvis` `linearVelocity` inside the 18-iteration Gauss-Seidel constraint loop.
  - Never overwrite rigid-body velocities immediately after the constraint loop right before `integratePositions`.
  - Do not alter the limb local frame convention (`+Z_local` proximal anchor, `-Z_local` distal bone axis, `+Y_local` flexion/extension hinge axis).
  - During airborne flight (`inFlightPhase == true`), virtual horizontal and vertical COM support forces must be `0 N`.
- **Natural biomechanics over metric gaming**: Keep `holdingDistanceThresholdMeters = 0.025 m`. Do not sacrifice natural whole-body posture, balance, or joint anatomy merely to chase sub-millimeter effector distance.
- **Backward compatibility**: Default startup mode must remain `CharacterSpecies::Human`, and all 3 CTest suites (`Phase0UnitAndIntegrationTests`, `Phase2AMathUnitTests`, `Phase2BRigidBodyDropTests`) must pass 100%.

## Build, Test, Installer, and Backup Commands

- Build & full test suite:
  `cmake -S F:\human_physics -B F:\human_physics\build`
  `cmake --build F:\human_physics\build --config Release`
  `ctest --test-dir F:\human_physics\build -C Release --output-on-failure`
- Fast dog-only physics suite:
  `.\build\Release\human_physics_physics_tests.exe --dog`
- Version bump + Release build + all CTests + Inno Setup installer (`dist\HumanPhysicsSimulator-Setup-<VERSION>.exe`):
  `powershell -NoProfile -ExecutionPolicy Bypass -File F:\human_physics\installer\build_installer.ps1`
- Source + docs backup archive (`backups\human_physics_v<VERSION>_<timestamp>.zip`):
  `F:\human_physics\backup_project.bat --no-pause`
