# photo-tagger with ONNX Runtime. The model isn't in the image (README.md).
FROM docker.io/library/rust:1.100.1-slim-trixie@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS build
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src src
RUN cargo test --quiet --locked && cargo build --quiet --locked --release

FROM docker.io/library/debian:trixie-20261218-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS onnxruntime
ARG TARGETARCH
# Microsoft's own build (MIT).
ADD --checksum=sha256:1254da24fb389cf39dc0ff3451ab48301740ffbfcbaf646849df92f80ee92c57 https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-x64-1.26.0.tgz /amd64.tgz
ADD --checksum=sha256:34ff1c2d0f12e2cf3d33a0c5f82e39792e1d581fbd6968fd7c30d173654be01a https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-aarch64-1.26.0.tgz /arm64.tgz
RUN mkdir /onnxruntime && tar --extract --gzip --strip-components=1 --directory=/onnxruntime --file="/${TARGETARCH}.tgz"

FROM docker.io/library/debian:trixie-20261218-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
COPY --from=onnxruntime /onnxruntime/lib/libonnxruntime.so.1.26.0 /usr/local/lib/libonnxruntime.so.1
COPY --from=onnxruntime /onnxruntime/LICENSE /onnxruntime/ThirdPartyNotices.txt /usr/local/share/doc/onnxruntime/
COPY --from=build /build/target/release/photo-tagger /usr/local/bin/photo-tagger
# The service loads the library from here when it starts.
ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so.1
RUN ["photo-tagger", "--check"]
LABEL org.opencontainers.image.source="https://github.com/logic/photo-tagger" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.description="Tags pictures with RAM++, on the CPU"
USER 65534:65534
EXPOSE 8080/tcp
ENTRYPOINT ["photo-tagger"]
