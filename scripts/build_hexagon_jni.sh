#!/usr/bin/env bash
set -euo pipefail

IMAGE="ghcr.io/snapdragon-toolchain/arm64-android:v0.8"
LLAMA_HEX_DIR="/home/antigravity/llama.cpp-hex"
APP_DIR="/home/antigravity/litedive/app"
JNI_OUT="${APP_DIR}/src/main/jniLibs/arm64-v8a"
CPP_DIR="${APP_DIR}/src/main/cpp"

mkdir -p "${JNI_OUT}"

echo "[1/3] Building llama.cpp-hex (CPU + Hexagon v73 int-HMX) inside ${IMAGE}..."
docker run --rm --platform linux/amd64 \
  -u "$(id -u):$(id -g)" \
  -v "${LLAMA_HEX_DIR}:/llama-hex" \
  -v "${CPP_DIR}:/litedive-cpp" \
  -v "${JNI_OUT}:/jni-out" \
  "${IMAGE}" bash -euo pipefail -c '
    echo "ANDROID_NDK_ROOT=${ANDROID_NDK_ROOT}"
    echo "HEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT}"
    echo "HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT}"

    cp /llama-hex/docs/backend/snapdragon/CMakeUserPresets.json /llama-hex/CMakeUserPresets.json

    if [ ! -f /llama-hex/build-hex/bin/libmtmd.so ] || [ ! -f /llama-hex/build-hex/ggml/src/ggml-hexagon/libggml-htp-v73.so ]; then
      cmake -S /llama-hex -B /llama-hex/build-hex \
        --preset arm64-android-snapdragon-release \
        -DGGML_OPENCL=OFF \
        -DGGML_HEXAGON=ON \
        -DGGML_BACKEND_DL=OFF \
        -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_BUILD_COMMON=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_MTMD=ON \
        -DLLAMA_CURL=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_LLAMAFILE=OFF \
        -DANDROID_PLATFORM=android-31

      cmake --build /llama-hex/build-hex --target llama mtmd ggml ggml-base ggml-cpu ggml-hexagon htp-v73 -j"$(nproc)"
    else
      echo "Reusing existing built llama.cpp-hex shared libraries."
    fi

    echo "[2/3] Building liblitedive_vlm.so against llama.cpp-hex shared libs..."
    rm -rf /llama-hex/build-jni-src /llama-hex/build-jni
    mkdir -p /llama-hex/build-jni-src
    cp /litedive-cpp/CMakeLists.jni.txt /llama-hex/build-jni-src/CMakeLists.txt
    cp /litedive-cpp/litedive_vlm.cpp /llama-hex/build-jni-src/litedive_vlm.cpp

    cmake -S /llama-hex/build-jni-src -B /llama-hex/build-jni \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_ROOT}/build/cmake/android.toolchain.cmake" \
      -DANDROID_ABI=arm64-v8a \
      -DANDROID_PLATFORM=android-31 \
      -DANDROID_STL=c++_shared \
      -DCMAKE_C_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -O3 -DNDEBUG" \
      -DCMAKE_CXX_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -O3 -DNDEBUG" \
      -DLLAMA_LIB_DIR=/llama-hex/build-hex/bin \
      -DLLAMA_SRC_DIR=/llama-hex

    cmake --build /llama-hex/build-jni -j"$(nproc)"

    echo "[3/3] Staging arm64-v8a native libraries into /jni-out..."
    rm -f /jni-out/*.so
    for f in \
      /llama-hex/build-hex/bin/libggml-base.so \
      /llama-hex/build-hex/bin/libggml-cpu.so \
      /llama-hex/build-hex/bin/libggml-hexagon.so \
      /llama-hex/build-hex/ggml/src/ggml-hexagon/libggml-htp-v73.so \
      /llama-hex/build-hex/bin/libggml.so \
      /llama-hex/build-hex/bin/libllama.so \
      /llama-hex/build-hex/bin/libmtmd.so \
      /llama-hex/build-jni/liblitedive_vlm.so \
      /llama-hex/build-hex/ggml/src/ggml-hexagon/ship/libc++_shared.so; do
      cp -fL "${f}" /jni-out/
    done

    ls -lh /jni-out/
  '

echo "Done! Staged libs in ${JNI_OUT}"
