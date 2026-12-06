# Test sound-core and build sound_core.wasm in one stage.
#   docker build --build-arg VERSION=v0.1.0 -t sound-core .
#   docker create --name sound-core sound-core && docker cp sound-core:/out ./out && docker rm sound-core
# /out holds sound-core.wasm and version.txt.
# Pinned so a new toolchain (new clippy lints) cannot break a tag build; bump deliberately.
FROM rust:1.100

RUN rustup target add wasm32-unknown-unknown && rustup component add rustfmt clippy

ARG VERSION=dev

WORKDIR /sound-core
COPY . .

RUN cargo fmt -- --check
RUN cargo clippy --release --all-targets -- -D warnings
RUN cargo test --release
RUN cargo build --release --target wasm32-unknown-unknown \
	&& mkdir -p /out \
	&& cp target/wasm32-unknown-unknown/release/sound_core.wasm /out/sound-core.wasm \
	&& echo "${VERSION}" > /out/version.txt
