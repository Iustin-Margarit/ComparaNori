<div align="center">

# ComparaNori

**High-performance desktop 3D point cloud & mesh studio**
*Out-of-core billion-point streaming, WebGPU compute rasterization, and a C++20/SIMD native engine.*

<p>
  <a href="https://github.com/Iustin-Margarit/ComparaNori/releases/latest"><img src="https://img.shields.io/github/v/release/Iustin-Margarit/ComparaNori?style=flat-square&logo=github&label=Release&color=f59e0b" alt="Latest Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0ea5e9?style=flat-square&logo=windows" alt="Windows x64" />
</p>

<p>
  <img src="https://img.shields.io/badge/C%2B%2B20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2F%20SSE2-6366f1?style=flat-square" alt="SIMD AVX2 / SSE2" />
  <img src="https://img.shields.io/badge/WebGPU-WebGL%202%20Fallback-005A9C?style=flat-square&logo=webgpu&logoColor=white" alt="WebGPU + WebGL 2" />
  <img src="https://img.shields.io/badge/Electron-45-47848F?style=flat-square&logo=electron&logoColor=white" alt="Electron" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-Strict-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
</p>

<p>
  <a href="https://github.com/Iustin-Margarit/ComparaNori/releases/latest"><strong>Download for Windows</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#features">Features</a>
  &nbsp;&middot;&nbsp;
  <a href="#benchmarks-vs-cloudcompare-2132">Benchmarks</a>
  &nbsp;&middot;&nbsp;
  <a href="#supported-formats--tools">Formats &amp; Tools</a>
  &nbsp;&middot;&nbsp;
  <a href="#building-from-source">Build</a>
</p>

<br />

<img src="docs/screenshots/workspace-dark.png" alt="ComparaNori Dark Workspace — WebGPU HQS + EDL and Interactive Scalar Histogram" width="100%" />

</div>

---

## Features

- **WebGPU Compute Rasterizer + WebGL 2 Fallback** — High-Quality Splatting (HQS), Eye-Dome Lighting (EDL), 0 ms GPU scalar color ramps & range culling, and hybrid PBR/wireframe triangle meshes. Automatically falls back to WebGL 2 on older or integrated GPUs.
- **Out-of-Core Scale (100M–1B+ Points)** — Parallel Morton-code additive octree with memory-mapped `.cnori` streaming and strict RAM/VRAM LRU budgets. Verified up to **1 billion points** on a 4 GB VRAM / 16 GB RAM laptop.
- **Portable C++20 + Runtime-Dispatched SIMD** — Core binary compiles at baseline **x86-64 SSE2** so 10+ year old CPUs never crash (`SIGILL`-tested under Intel SDE), while hot kernels dispatch dynamically to **AVX2 + FMA3** via `CPUID`. Statically linked CRT — zero `VCRUNTIME140.dll` required.
- **Double-Precision Global Shift** — Preserves millimeter precision on large UTM / geospatial coordinates across viewing, picking, alignment, comparison, and export.
- **Full Undo/Redo & Non-Blocking Engine** — Heavy work runs asynchronously in a crash-isolated Electron `utilityProcess` with real progress and cancellation; edits, transforms, filters, visibility, and folder moves are undoable (`Ctrl+Z` / `Ctrl+Y`).
- **Modern CAD Workspace** — CloudCompare-style DB Tree (drag-and-drop folders & reordering, `Shift`-select, `Isolate`, `Ungroup`, auto-grouped multi-scan `.e57`/`.ptx` imports), 9 Dark/Light themes, 9 3D viewport stages, and a built-in **offline searchable User Guide (`F1`)**.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/workspace-light-gis.png" alt="Studio Light Theme — CSF Ground Classification and 2.5D DEM Hillshade" />
      <br />
      <sub><strong>Studio Light Theme</strong> — CSF ground classification &amp; live 2.5D DEM Hillshade</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/user-guide.png" alt="Built-in Offline User Guide" />
      <br />
      <sub><strong>Built-in Offline User Guide (<code>F1</code>)</strong> — Searchable workflows &amp; shortcuts</sub>
    </td>
  </tr>
</table>

---

## Benchmarks vs CloudCompare 2.13.2

Measured on **AMD Ryzen 5 6600H** (6C/12T, AVX2) &middot; **NVIDIA RTX 3050 Laptop** (4 GB VRAM) &middot; **16 GB RAM** on public real-world datasets (CloudCompare 2.13.2 `-SILENT` CLI vs ComparaNori):

| Operation | Dataset | CloudCompare 2.13.2 | ComparaNori | Speedup &amp; Parity |
| :-------- | :------ | ------------------: | ----------: | :------------------- |
| Open LAZ | Autzen (`10.65M` pts) | `4.80 s` | **`0.90 s`** | **5.3&times; faster** &middot; exact point count |
| Open E57 | Station018 (`4.07M` pts) | `1.24 s` | **`0.56 s`** | **2.2&times; faster** &middot; exact point count |
| SOR (`k=6, 1σ`) | Autzen (`10.65M` pts) | `5.70 s` | **`1.27 s`** | **4.5&times; faster** &middot; &plusmn;0.03% match |
| Normals (`r=0.1 m`) | Station018 (`4.07M` pts) | `27.6 s` | **`9.75 s`** | **2.8&times; faster** (incl. MST orient) |
| CSF Ground (`2 m` cloth) | Autzen (`10.65M` pts) | `279–293 s` | **`13.7 s`** | **~20&times; faster** |
| C2C Distance | ICP pair (`199k → 138k`) | `0.85 s` | **`0.44 s`** | **1.9&times; faster** &middot; exact mean &amp; &sigma; |
| Signed C2M | Stanford Bunny (`40k → 69k tris`) | `0.57 s` | **`0.006 s`** | **93&times; faster** &middot; 5-decimal parity |
| M3C2 (`D=0.5, d=0.5`) | ICP pair (`199k → 138k`) | `20.81 s` | **`6.35 s`** | **3.3&times; faster** |
| Rasterize / DEM (`1 m`) | Autzen (`10.65M` pts) | `19.32 s` | **`3.38 s`** | **5.7&times; faster** |
| 2.5D Volume (`1 m`) | Stadium UTM (`694k` pts) | `0.06 s` | **`0.015 s`** | **4&times; faster** &middot; `0.036%` match |

> **Out-of-core scale:** **500M** (default &amp; 2 GB low-RAM budget) and **1B** point clouds navigate at **&le; 14.4 ms P90 (60+ FPS)** under WebGPU HQS + EDL with GPU VRAM under `1.14 GB`. Cold-opening a **100M-point `.cnori`** renders its first interactive frame in **28–47 ms**.

---

## Supported Formats & Tools

| Category | Capabilities |
| :------- | :----------- |
| **Point Clouds** | **LAS / LAZ (1.0–1.4)** (parallel chunk decompression, CRS GeoKeys, returns, GPS time, RGB), **ASTM E57** (multi-scan + poses), **PLY** (binary LE/BE &amp; ASCII), **Leica PTX**, **PCD** (ASCII / binary / LZF), **XYZ / CSV / TXT / PTS**, **`.cnori`** cache |
| **Meshes &amp; GIS** | **OBJ**, **STL** (binary &amp; ASCII), **PLY Mesh**, **glTF 2.0 / GLB**, **OGC GeoTIFF** (Float32 DEM &amp; RGB Hillshade), **DXF**, **ESRI Shapefile** (`.shp`/`.shx`/`.dbf`/`.prj`), **CSV** contours |
| **CAD Tools** | Octree ray picking &amp; 3D annotations, 2-pt distance/slope, 3-pt angle/area, elevation profiles, 3D **Clipping Box** &amp; **Repeat-Slice**, **Scissors (Polygon / Rect / Lasso)** &amp; **3D Brush** segmentation, **3D Transform Gizmo**, 1&times;/2&times;/4&times; PNG capture |
| **Processing** | Random / Spatial / Octree subsampling, **SOR**, **ROR**, **Noise Filter**, Duplicates, **PCA Normals** (+ MST orientation), **17 Geometric Features**, **Connected Components**, **Smooth Region Growing**, **Scalar Histogram + Auto-Otsu**, **SF Calculator**, **Cloud DNA** |
| **Align &amp; Compare** | **1-Click Target-ID Auto-Match**, **Point-Pair Registration** (Horn/Umeyama), **Apply 4&times;4 Transform (`Ctrl+T`)**, **Point-to-Point &amp; Point-to-Plane ICP** (Huber/Tukey), **C2C**, **Signed C2M** (SAH BVH), **M3C2** (`LoD95%` uncertainty &amp; significant change) |
| **Terrain &amp; Mesh** | **CSF Ground Classification**, **2.5D Rasterize / DEM / Hillshade / Contours**, **2.5D Cut/Fill Volume**, **2.5D Delaunay**, **Screened Poisson Reconstruction**, **RANSAC Primitives** (plane, sphere, cylinder, cone, torus), **3D Facets**, **Virtual Broom** |

---

## Download (Windows x64)

Get the latest installers from **[GitHub Releases](https://github.com/Iustin-Margarit/ComparaNori/releases/latest)**:

- **`ComparaNori-0.1.0-setup-x64.exe`** — Standard Windows installer *(recommended — instant startup)*.
- **`ComparaNori-0.1.0-portable-x64.exe`** — Single-file portable executable *(no install required)*.
- **`SHA256SUMS.txt`** — Verify your download in PowerShell:
  ```powershell
  Get-FileHash .\ComparaNori-0.1.0-setup-x64.exe -Algorithm SHA256
  ```

> **Windows SmartScreen Note:** Because this is an independent open-source release without a paid code-signing certificate, Windows SmartScreen may prompt on first run. Verify the SHA-256 hash against `SHA256SUMS.txt`, then click **More info &rarr; Run anyway**.

---

## System Requirements

| | Minimum (Old / Low-Spec PC) | Recommended |
| :- | :-------------------------- | :---------- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **CPU** | Any 64-bit x86-64 CPU with **SSE2** *(verified under Intel SDE Penryn/Nehalem/Sandy Bridge)* | Multi-core x86-64 CPU with **AVX2 + FMA3** |
| **RAM** | 4–8 GB *(out-of-core streaming)* | 16 GB+ |
| **GPU** | Any **WebGL 2** GPU *(automatic fallback)* | **WebGPU** GPU (D3D12 / Vulkan, 4 GB+ VRAM) |
| **Redistributables** | **None** *(statically linked)* | — |

<details>
<summary><strong>Keyboard Shortcuts Cheatsheet</strong></summary>

<br />

| Shortcut | Action |
| :------- | :----- |
| `Ctrl+N` | New empty scene (clear workspace) |
| `Ctrl+O` / `Ctrl+S` | Open file(s) or project / Save or batch-export selection in standard formats |
| `Ctrl+Shift+S` | Save whole workspace as a single `.cnoriproj` project |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+K` | Command Palette (search any tool, operator, or entity) |
| `Ctrl+T` | Apply 4&times;4 Transformation dialog |
| `F1` / `Ctrl+,` | Offline User Guide / Settings |
| `F` / `P` / `H` | Focus camera / Perspective&ndash;Orthographic / Hide&ndash;Show |
| `1`–`6` | Standard CAD views (`Iso`, `Top`, `Front`, `Right`, `Left`, `Back`) |
| `W A S D` + `Q E` | Fly camera (`Shift` to boost speed) |
| `Double-click` (3D) | Set orbit pivot on point under cursor |
| `F2` / `Del` | Rename / Delete selected entity in DB Tree |
| `F11` / `Ctrl+Shift+F` | Toggle Zen Mode |

</details>

---

## Building from Source

**Prerequisites (Windows):** Node.js 22+, Visual Studio Build Tools 2022/2026 (C++ desktop workload), CMake 3.24+, and Git.

```powershell
npm install            # Install JS/TS dependencies
npm run build          # Build C++20/SIMD native addon + Electron + React bundles
npm start              # Launch ComparaNori

# Automated test & verification suites
npm run check:rules    # Architecture & security invariants
npm run check:isa      # Verify AVX2 translation units never leak into SSE2 baseline
npm run test:cpp       # 270 Catch2 C++ unit, SIMD parity & parser fuzz tests
npm run test:ts        # 394 Vitest engine, store, security & UI tests
npm run smoke          # Live Electron WebGPU smoke test

# Build Windows NSIS installer & Portable .exe
npm run package:win
npm run smoke:packaged # Verify Electron fuses, zero-CRT DLLs, and 3-backend smoke
```

---

## License

Licensed under the **[MIT License](./LICENSE)**. Third-party open-source notices are included in **[THIRD_PARTY_LICENSES.txt](./THIRD_PARTY_LICENSES.txt)**.
