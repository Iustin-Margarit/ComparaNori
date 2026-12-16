# ComparaNori

**Fast, modern desktop 3D point cloud & mesh processing studio** — built with **Electron**, **WebGPU** (with automatic **WebGL 2 fallback**), **React 19**, and a **C++20 / SIMD native engine**.

Designed to handle datasets from small terrestrial laser scans up to **1 billion+ points out-of-core**, while staying lightweight enough to run on **10+ year old PCs** with zero external runtime dependencies.

![ComparaNori Dark Workspace — WebGPU HQS + EDL and Interactive Scalar Histogram](docs/screenshots/workspace-dark.png)

---

## Highlights

- **WebGPU Compute Point Rasterizer + WebGL 2 Fallback** — High-Quality Splatting (HQS), Eye-Dome Lighting (EDL), 0 ms GPU scalar color ramps & range culling, and hybrid PBR/wireframe triangle mesh rendering. Automatically falls back to WebGL 2 on older or integrated GPUs.
- **Out-of-Core Scale (100M–1B+ Points)** — Parallel Morton-code additive octree with memory-mapped `.cnori` streaming and strict RAM/VRAM LRU budgets. Tested up to **1 billion points** on a 4 GB VRAM / 16 GB RAM laptop.
- **C++20 + Runtime-Dispatched SIMD** — Core binary compiles at portable **x86-64 SSE2** so old CPUs never crash, while hot kernels dynamically dispatch to **AVX2 + FMA3** via runtime `CPUID`. Zero `VCRUNTIME140.dll` dependency (statically linked CRT).
- **Double-Precision Global Shift** — Automatically preserves millimeter accuracy on large UTM / geospatial coordinates across viewing, picking, alignment, comparison, and export.
- **Full Undo/Redo & Non-Blocking UI** — Every heavy operation runs asynchronously in an isolated native `utilityProcess` with real progress and cancellation; edits, transforms, filters, visibility, and folder changes are undoable (`Ctrl+Z` / `Ctrl+Y`).
- **CloudCompare-Style DB Tree & Modern CAD UI** — Drag-and-drop folders and reordering, `Shift`-click range select, `Isolate`, `Ungroup`, automatic folder grouping for multi-scan `.e57`/`.ptx` files, 6 Dark/Light themes, and a built-in **offline searchable User Guide (`F1`)**.

<p align="center">
  <img src="docs/screenshots/workspace-light-gis.png" alt="ComparaNori Studio Light Theme — CSF Ground Classification and 2.5D DEM Hillshade" width="100%" />
</p>

---

## Supported Formats & Tools

| Category | Capabilities |
| :------- | :----------- |
| **Point Cloud I/O** | Read & write **LAS / LAZ (1.0–1.4)** (parallel chunk decompression, CRS GeoKeys, returns, GPS time, RGB), **ASTM E57** (multi-scan + poses), **PLY** (binary LE/BE & ASCII), **Leica PTX**, **PCD** (ASCII / binary / LZF), **XYZ / CSV / TXT / PTS**, and fast-reopen **`.cnori`** cache |
| **Mesh & GIS I/O** | Read & write **OBJ**, **STL** (binary & ASCII), **PLY Mesh**, **glTF 2.0 / GLB**; export **OGC GeoTIFF (Float32 DEM & RGB Hillshade)** and read/write **DXF**, **ESRI Shapefile (`.shp`/`.shx`/`.dbf`/`.prj`)**, and **CSV** contours/polylines |
| **Interactive CAD Tools** | Octree ray point picking & 3D annotations, 2-pt distance/slope, 3-pt angle/area, polyline elevation profiles, real-time 3D **Clipping Box** & **Repeat-Slice**, **Scissors (Polygon / Rect / Lasso)** & **3D Sphere Brush** segmentation, interactive **3D Transform Gizmo**, and 1×/2×/4× PNG render capture |
| **Processing & Features** | Random / Spatial / Octree subsampling, **SOR**, **ROR**, **Noise Filter**, Duplicate Removal, **PCA Normals** (+ MST / sensor orientation), **17 Geometric Features** (curvature, planarity, linearity, roughness, density, verticality, …), **Connected Components**, **Smooth Region Growing**, **Scalar Histogram + Auto-Otsu**, **SF Calculator**, and **Cloud DNA** |
| **Align & Compare** | **1-Click Target-ID Auto-Match** registration, manual **Point-Pair Registration** (Horn/Umeyama), **Apply 4×4 Transform (`Ctrl+T`)**, **Point-to-Point & Point-to-Plane ICP** (Huber/Tukey robust M-estimators, trimmed overlap), **C2C**, **Signed C2M** (SAH BVH), and **M3C2** (with `LoD95%` uncertainty & significant change) |
| **Terrain, GIS & Meshing** | **CSF Ground Classification**, **2.5D Rasterize / DEM / Hillshade / Contours**, **2.5D Cut/Fill Volume**, **2.5D Delaunay Triangulation**, **Screened Poisson Surface Reconstruction**, **RANSAC Primitive Detection** (plane, sphere, cylinder, cone, torus), **3D Facets**, and **Virtual Broom** |

![ComparaNori Built-in Offline User Guide](docs/screenshots/user-guide.png)

---

## Measured Benchmarks vs CloudCompare 2.13.2

Measured on **AMD Ryzen 5 6600H** (6C/12T, AVX2) + **NVIDIA RTX 3050 Laptop** (4 GB VRAM) + **16 GB RAM** on public real-world datasets (CloudCompare 2.13.2 `-SILENT` CLI vs ComparaNori):

| Operation | Dataset | CloudCompare 2.13.2 | ComparaNori | Result |
| :-------- | :------ | ------------------: | ----------: | :----- |
| Open LAZ | Autzen (`10.65M` pts) | `4.80 s` | **`0.90 s`** | **5.3× faster**, exact point count |
| Open E57 | Station018 (`4.07M` pts) | `1.24 s` | **`0.56 s`** | **2.2× faster**, exact point count |
| SOR (`k=6, 1σ`) | Autzen (`10.65M` pts) | `5.70 s` | **`1.27 s`** | **4.5× faster**, ±0.03% parity |
| Normals (`r=0.1 m`) | Station018 (`4.07M` pts) | `27.6 s` | **`9.75 s`** | **2.8× faster** (incl. MST orient) |
| CSF Ground (`2 m` cloth) | Autzen (`10.65M` pts) | `279–293 s` | **`13.7 s`** | **~20× faster** |
| C2C Distance | ICP pair (`199k → 138k`) | `0.85 s` | **`0.44 s`** | **1.9× faster**, exact mean & σ |
| Signed C2M | Stanford Bunny (`40k → 69k tris`) | `0.57 s` | **`0.006 s`** | **93× faster**, 5-decimal parity |
| M3C2 (`D=0.5, d=0.5`) | ICP pair (`199k → 138k`) | `20.81 s` | **`6.35 s`** | **3.3× faster** |
| Rasterize / DEM (`1 m`) | Autzen (`10.65M` pts) | `19.32 s` | **`3.38 s`** | **5.7× faster** |
| 2.5D Volume (`1 m`) | Stadium UTM (`694k` pts) | `0.06 s` | **`0.015 s`** | **4× faster**, `0.036%` volume match |

**Out-of-core scale (measured on the same 4 GB VRAM / 16 GB RAM laptop):**
- **500M points** (default budget & 2 GB old-PC budget) and **1B points** navigate smoothly at **≤ 14.4 ms P90 frame time (60+ FPS)** under WebGPU HQS + EDL while keeping GPU VRAM under `1.14 GB` and engine RAM strictly within budget.
- **`.cnori` 100M-point cold open:** first interactive frame in **28–47 ms**.

---

## System Requirements

| | Minimum (Old / Low-Spec PC) | Recommended |
| :- | :-------------------------- | :---------- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **CPU** | Any 64-bit x86-64 CPU with **SSE2** (verified under Intel SDE Penryn/Nehalem/Sandy Bridge) | Multi-core x86-64 CPU with **AVX2 + FMA3** |
| **RAM** | 4–8 GB (adaptive out-of-core streaming) | 16 GB+ |
| **GPU** | Any GPU with **WebGL 2** support (automatic fallback) | WebGPU-capable GPU (Direct3D 12 / Vulkan, 4 GB+ VRAM) |
| **Runtime** | **None** — self-contained (zero VC++ redistributables needed) | — |

---

## Download & Installation (Windows)

Grab the latest release from **GitHub Releases**:

- **`ComparaNori-<version>-setup-x64.exe`** — Standard Windows installer (Start Menu & optional Desktop shortcut).
- **`ComparaNori-<version>-portable-x64.exe`** — Single-file portable executable (no installation required).
- **`SHA256SUMS.txt`** — Checksums to verify your download in PowerShell:
  ```powershell
  Get-FileHash .\ComparaNori-0.1.0-portable-x64.exe -Algorithm SHA256
  ```

> **Note on Windows SmartScreen:** Because this is an independent open-source project without a paid Authenticode certificate, Windows SmartScreen may show *"Windows protected your PC"* on first run. Verify the SHA-256 hash against the release page, then click **More info → Run anyway**.

---

## Keyboard Shortcuts

| Shortcut | Action |
| :------- | :----- |
| `Ctrl+O` / `Ctrl+S` | Open file(s) / Save selected entity |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+K` | Command Palette (jump to any tool, operator, or entity) |
| `Ctrl+T` | Apply 4×4 Transformation dialog |
| `F1` / `Ctrl+,` | Open Offline User Guide / Open Settings |
| `F` / `P` / `H` | Focus camera on selection / Toggle Perspective–Orthographic / Hide–Show |
| `1`–`6` | Standard CAD views (`Iso`, `Top`, `Front`, `Right`, `Left`, `Back`) |
| `W A S D` + `Q E` | Fly camera (`Shift` to boost speed) |
| `Double-click` (3D) | Set orbit pivot on point under cursor |
| `F2` / `Del` | Rename / Delete selected entity in DB Tree |
| `F11` / `Ctrl+Shift+F` | Toggle Zen Mode (full-screen 3D viewport) |

---

## Building from Source (Windows)

### Prerequisites
- **Node.js 22+**
- **Visual Studio Build Tools 2022 / 2026** (Desktop development with C++ workload)
- **CMake 3.24+** & **Git** (CMake automatically fetches `fast_float`, `laz-perf`, and `Catch2`)

### Commands

```powershell
# 1. Install JavaScript dependencies
npm install

# 2. Build the C++20/SIMD native addon + Electron + React bundles
npm run build

# 3. Launch the app
npm start

# 4. Run automated verification suites
npm run check:rules    # Architecture & security invariants
npm run check:isa      # Verify AVX2 translation units never leak into SSE2 baseline
npm run test:cpp       # 270 Catch2 C++ unit, SIMD parity & parser fuzz tests
npm run test:ts        # 394 Vitest engine, store, security & UI tests
npm run smoke          # Live Electron WebGPU smoke test

# 5. Package Windows NSIS installer & Portable .exe
npm run package:win
npm run smoke:packaged # Verify fuses, zero-CRT DLLs, and 3-backend packaged smoke
```

---

## License

Licensed under the **[MIT License](./LICENSE)**.

Third-party open-source components (`fast_float`, `laz-perf`, `React`, `dockview`, `lucide-react`, `zustand`, `Electron`, and others) are listed in **[THIRD_PARTY_LICENSES.txt](./THIRD_PARTY_LICENSES.txt)**.
