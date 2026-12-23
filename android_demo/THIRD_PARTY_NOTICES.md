# Third-Party Software Notices & Licenses

This application uses the following third-party open-source software components.

## MuJoCo (Multi-Joint dynamics with Contact) — Version 4.1.0
- Copyright (c) 2021-2026 DeepMind Technologies Limited
- Licensed under the Apache License, Version 2.0 (the "License");
  you may not use this file except in compliance with the License.
  You may obtain a copy of the License at:
  http://www.apache.org/licenses/LICENSE-2.0
- Source: https://github.com/google-deepmind/mujoco (tag `4.1.0`)
- Local modification: Added `AND NOT ANDROID` guard in `CMakeLists.txt` line 382 to allow
  cross-compiling `libmujoco.so` on Windows host with Android NDK 28.2.

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## MuJoCo Vendored Dependencies
- **Qhull** — Qhull License (BSD-like) — http://www.qhull.org
- **libccd** — BSD 3-Clause License — https://github.com/danfis/libccd
- **lodepng** — zlib License — https://github.com/lvandeve/lodepng
- **tinyxml2** — zlib License — https://github.com/leethomason/tinyxml2
- **tinyobjloader** — MIT License — https://github.com/tinyobjloader/tinyobjloader
- **miniz** — MIT License — https://github.com/richgel999/miniz

The complete Apache License 2.0 text is bundled in `third_party/mujoco/LICENSE`
and inside the APK at `assets/THIRD_PARTY_NOTICES.txt`.
