# Build musl static binary
FROM --platform=linux/amd64 rust:1.96-slim AS builder

# Set the working directory
WORKDIR /usr/src/app

# Install musl-tools for static linking
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        musl-tools

# Install the musl target
RUN rustup target add x86_64-unknown-linux-musl

# Copy the Cargo files and source code
COPY Cargo.toml Cargo.lock ./
COPY src ./src
# Copy the geohint rule files
COPY rules ./rules
# Copy the airport/cities files
COPY datasets/*.csv.gz ./datasets/

# Build the release binary for the musl target (requires Haswell/Zen or newer)
RUN RUSTFLAGS="-C target-cpu=x86-64-v3" \
    cargo build --release --target x86_64-unknown-linux-musl

# Final stage: minimal image
FROM scratch AS final

# Set the working directory
WORKDIR /app

# Copy the compiled static binary from the builder stage
COPY --from=builder /usr/src/app/target/x86_64-unknown-linux-musl/release/migreedy .

# Set the entrypoint to run the Rust binary
ENTRYPOINT ["./migreedy"]
