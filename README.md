# LiteDive

A 100% local, voice-controlled Android agent tailored for the **Nothing Phone (3a)** (`A059`, 8 GB LPDDR4X / 256 GB UFS 2.2, Qualcomm Snapdragon 7s Gen 3 / `SM7635`, Hexagon v73 NPU). No cloud APIs, no data leaves the device.

> **Source-only repository:** Prebuilt native libraries (`app/src/main/jniLibs/arm64-v8a/*.so`) and `app/libs/sherpa-onnx-2.0.4.aar` are excluded via `.gitignore`. See [Build from Source](#build-from-source) below.

## Target Hardware

Verified on a stock, non-rooted **Nothing Phone (3a)** (`SM7635`, `board=volcano`, Android SDK 37):

- **NPU:** Qualcomm Hexagon Arch **v73** (`HTP0`, `2 threads`, `2 HVX`, `1 HMX`, `2 MB VTCM`, `power mode: burst`)
- **HMX FP16:** **No** (uses integer HMX for `Q4_0` matmul and attention)
- **GPU:** Adreno 810 (stock closed-source Vulkan backend **abandoned** for `Qwen3.5` due to hard crash on token 1 inside `llama_decode`)
- **ABI:** `arm64-v8a` only (`minSdk 31`, `targetSdk 35`, `compileSdk 35`)

## Architecture

```mermaid
flowchart LR
    Mic["Active-Session Mic<br/>(Tap On / Off)"] --> VAD["Silero VAD<br/>(0.64 MB ONNX)"]
    VAD --> STT["Offline sherpa-onnx STT<br/>(Tiny v1 / Base v2 / Whisper / Parakeet)"]
    STT --> Norm["Command Normalization<br/>& Safety Guard"]
    Norm --> Router{"Deterministic<br/>Command Router"}
    Router -->|"Matched action<br/>(open, tap, scroll, swipe, type…)"| A11y["Android Accessibility Service<br/>(zero blind delays)"]
    Router -->|"Needs visual grounding"| VLM["llama.cpp-hex + mtmd<br/>(Sico-GUI 0.8B / 2B Q4_0)"]
    VLM -->|"CPU / NPU / NPU+V (HTP0)"| A11y
```

## Key Features

- **Active-session voice loop:** Stays OFF until tapped; executes commands on pauses and keeps listening until tapped off or you say `"stop litedive"`.
- **Offline STT + Silero VAD:** Switchable `sherpa-onnx` models (`Tiny v1 → Base v2 → Whisper → Parakeet`), 500 ms rolling `FloatRingBuffer` pre-roll for the non-VAD RMS fallback, and direct Silero segment forwarding to avoid double-capture.
- **Deterministic fast path + safety guard:** Handles app launches, taps, scrolls, swipes, back/home, and text entry via the Accessibility UI tree (excluding LiteDive's own `tvLog` TextView so commands never self-tap log lines). Includes phonetic slip normalization (e.g., `"wipe right"` → `"swipe right"`).
- **Hexagon v73 VLM fallback (`NPU+V`):** Runs `Sico-GUI-0.8B` / `Sico-GUI-2B` (`Q4_0`) via `llama.cpp-hex` + `mtmd` across three selectable backends:
  - `CPU` — ViT + LLM on ARM CPU
  - `NPU` (hybrid) — ViT on CPU, LLM on `HTP0`
  - `NPU+V` (full NPU) — ViT + LLM on `HTP0`
- **Prefix cache & on-device `mmproj` quantization:** Reuses system-prompt KV prefix (`~6–9 ms` cache HIT for `129 tok / 21.3 MB`) and includes a native `Q8_0 → Q4_0` `mmproj` converter inside `litedive_vlm.cpp`.
- **Built-in tooling:** Floating status pill overlay, live CPU/RAM/thermal perf monitor with sparkline, `VlmBenchmark` runner (CPU vs NPU vs NPU+V), `NpuProbe` diagnostics, and one-tap log copy button.

## Measured Benchmarks (`SM7635`, Battery Saver OFF)

Prompt: `"What is the cheapest ramen on this menu?"` (Tokyo Ramen menu, prefix cache HIT `129t / 21.3 MB`, `pfx=6–9 ms`):

| Model | Settings | Backend | Load | ViT | LLM Prefill | Decode | Total | Speedup vs CPU | PSS* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sico-GUI-2B (Q4_0) | `mm=Q4_0`, `maxImg=192` | CPU | 2,188 ms | 4,585 ms | 1,656 ms | 2,087 ms (10.5 t/s) | 8,335 ms | 1.00× | 2,825 MB |
| Sico-GUI-2B (Q4_0) | `mm=Q4_0`, `maxImg=192` | NPU (hybrid) | 1,980 ms | 6,018 ms | 1,622 ms | 1,987 ms (10.1 t/s) | 9,633 ms | 0.87× | 873 MB |
| **Sico-GUI-2B (Q4_0)** | `mm=Q4_0`, `maxImg=192` | **NPU+V** | **2,148 ms** | **1,787 ms** | **1,639 ms** | **1,975 ms (10.1 t/s)** | **5,409 ms** | **1.54×** (**2.57× ViT**) | **649 MB** |
| Sico-GUI-2B (Q4_0) | `mm=Q4_0`, `maxImg=256` | NPU+V (run 2) | 2,334 ms | 3,430 ms | 1,975 ms | 1,435 ms (9.7 t/s) | 6,847 ms | 1.51× (2.00× ViT) | 628 MB |
| Sico-GUI-0.8B (Q4_0) | `mm=Q4_0`, `maxImg=192` | CPU | 1,884 ms | 1,494 ms | 1,001 ms | 5,088 ms (18.9 t/s) | 7,590 ms | 1.00× | 1,356 MB |
| Sico-GUI-0.8B (Q4_0) | `mm=Q4_0`, `maxImg=192` | NPU+V | 1,140 ms | **693 ms** | 1,047 ms | 5,199 ms (18.5 t/s) | 6,946 ms | 1.09× (**2.16× ViT**) | 426 MB |

\* *Note: Process PSS for `NPU` and `NPU+V` excludes FastRPC/ION DMA buffers allocated outside the app's mapped address space.*

## In-App Model Downloads

Models download directly on-device via `MainActivity` (no bundling inside the APK):

### VLM Models (`VlmEngine.kt`)

| Spec | Size | Source GGUF | `mmproj` |
|---|---:|---|---|
| `Sico-GUI-0.8B (Q4_0)` | ~601 MB | `bartowski/Sico-GUI-0.8B-GGUF` | `Xylolabs/Sico-GUI-0.8B-GGUF` (`mmproj-Q8_0.gguf`) |
| `Sico-GUI-2B (Q4_0)` | ~1,527 MB | `prithivMLmods/microsoft-Sico-GUI-2B-GGUF` | `Xylolabs/Sico-GUI-2B-GGUF` (`mmproj-Q8_0.gguf`) |
| `Sico-GUI-0.8B (Q4_K_M)` | ~621 MB | `bartowski/Sico-GUI-0.8B-GGUF` | `Xylolabs/Sico-GUI-0.8B-GGUF` (`mmproj-Q8_0.gguf`) |
| `Sico-GUI-2B (Q4_K_M)` | ~1,596 MB | `Xylolabs/Sico-GUI-2B-GGUF` | `Xylolabs/Sico-GUI-2B-GGUF` (`mmproj-Q8_0.gguf`) |

### STT & VAD Models (`VoiceEngine.kt`)

| Spec | Size | Hugging Face / GitHub Repo |
|---|---:|---|
| Moonshine Tiny v1 (int8) | ~124 MB | `csukuangfj/sherpa-onnx-moonshine-tiny-en-int8` |
| Moonshine Base v2 (quant) | ~141 MB | `csukuangfj2/sherpa-onnx-moonshine-base-en-quantized-2026-02-27` |
| Whisper Base.en (int8) | ~161 MB | `csukuangfj/sherpa-onnx-whisper-base.en` |
| Parakeet TDT 0.6B v2 (int8) | ~659 MB | `csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` |
| Silero VAD | ~0.64 MB | `k2-fsa/sherpa-onnx` (`asr-models/silero_vad.onnx`) |

## `llama.cpp-hex` Patches

Built from [`karusrus/llama.cpp`](https://github.com/karusrus/llama.cpp) on branch `hexagon-int-hmx-nofp16` at commit `08c83734f9c5c3b497e98b96f1a380f5a6084468`, with [`patches/llama-cpp-hex.patch`](patches/llama-cpp-hex.patch) (3 files, +55 / -18):

1. `ggml/src/ggml-hexagon/CMakeLists.txt` — Build only the `htp-v73` skeleton target.
2. `ggml/src/ggml-hexagon/htp-repack.h` — Remove `F32`/`BF16` from `htp_is_tiled_weight_type()` (fixes `llama.cpp#31104` for ViT on Hexagon).
3. `src/models/qwen35.cpp` — Support merged `attn_qkv_gate` and `ssm_beta_alpha` projections.

## Build from Source

### Prerequisites

- Android SDK (`compileSdk 35`, `minSdk 31`, `ndkVersion 27.2.12479018`) & OpenJDK 17+ / Gradle 8.5+
- Docker (for cross-compiling Hexagon v73 + ARM64 native libraries with `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`)
- `sherpa-onnx-2.0.4.aar` from `k2-fsa/sherpa-onnx` releases, placed at `app/libs/sherpa-onnx-2.0.4.aar`

### Steps

1. Clone and patch `llama.cpp-hex`:
   ```bash
   git clone -b hexagon-int-hmx-nofp16 https://github.com/karusrus/llama.cpp /home/antigravity/llama.cpp-hex
   git -C /home/antigravity/llama.cpp-hex checkout 08c83734f9c5c3b497e98b96f1a380f5a6084468
   git -C /home/antigravity/llama.cpp-hex apply /path/to/litedive/patches/llama-cpp-hex.patch
   ```
   *(Adjust `LLAMA_HEX_DIR` and `APP_DIR` in `scripts/build_hexagon_jni.sh` if using different paths.)*
2. Build and stage the ARM64 + Hexagon v73 native `.so` libraries:
   ```bash
   ./scripts/build_hexagon_jni.sh
   ```
   This stages `libggml*.so`, `libggml-htp-v73.so`, `libllama.so`, `libmtmd.so`, `liblitedive_vlm.so`, and `libc++_shared.so` into `app/src/main/jniLibs/arm64-v8a/`. `app/build.gradle.kts` enables `useLegacyPackaging = true` (required for FastRPC `ADSP_LIBRARY_PATH`) and `keepDebugSymbols += "**/libggml-htp-v73.so"` (prevents AArch64 `llvm-strip` from corrupting the Hexagon DSP ELF).
3. Run unit tests and build the debug APK:
   ```bash
   ANDROID_HOME=/path/to/android-sdk gradle testDebugUnitTest assembleDebug
   ```
   Output: `app/build/outputs/apk/debug/app-debug.apk`.

## Repository Layout

```text
litedive/
├── build.gradle.kts
├── settings.gradle.kts
├── gradle.properties
├── patches/
│   └── llama-cpp-hex.patch
├── scripts/
│   └── build_hexagon_jni.sh
└── app/
    ├── build.gradle.kts
    ├── proguard-rules.pro
    └── src/
        ├── main/
        │   ├── AndroidManifest.xml
        │   ├── cpp/
        │   │   ├── CMakeLists.jni.txt
        │   │   └── litedive_vlm.cpp
        │   ├── java/com/litedive/agent/
        │   │   ├── MainActivity.kt
        │   │   ├── accessibility/AgentAccessibilityService.kt
        │   │   ├── model/UiNode.kt
        │   │   ├── npu/NpuProbe.kt
        │   │   ├── overlay/{HighlightOverlayView,OverlayService}.kt
        │   │   ├── perf/{PerfMonitor,PerfSparklineView}.kt
        │   │   ├── router/CommandRouter.kt
        │   │   ├── safety/SafetyGuard.kt
        │   │   ├── vlm/{VlmBenchmark,VlmEngine}.kt
        │   │   └── voice/VoiceEngine.kt
        │   └── res/
        └── test/java/com/litedive/agent/
            └── SafetyAndRouterTest.kt
```

## Known Issues & Roadmap

- **Intermittent garbage on `2B NPU+V (mm=Q4_0, maxImg=256)`** (observed in 1 of 2 runs): suspected `LLAMA_FLASH_ATTN_TYPE_AUTO` hitting a `2 MB VTCM` edge case; testing `LLAMA_FLASH_ATTN_TYPE_DISABLED` on ViT is planned.
- **`0.8B` verbose decode bloat:** generates ~96 reasoning tokens (~5 s decode) even on short factual queries.
- **STT latency tuning:** Whisper Base.en uses a fixed 30 s encoder window; evaluate variable-length Moonshine Base v2 with the new `[STT ...ms | ...ms audio]` log timing.
- **GPU (Vulkan) abandoned:** stock Adreno 810 driver crashes on token 1 with `Qwen3.5`; no plans to revisit `GGML_VK_*` workarounds.
- **Future:** small on-device ONNX gate/span router (leveraging `libonnxruntime.so` already inside `sherpa-onnx`).

## License

This project is licensed under the [MIT License](LICENSE).

