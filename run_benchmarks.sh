# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Build Rust project
echo "Building Rust project..."
cd "$SCRIPT_DIR/rust"
cargo build --release
echo ""

# Run Rust benchmark
echo "Running Rust benchmark..."
./target/release/matrix_benchmark
echo ""

# Run Python benchmark
echo "Running Python benchmark..."
cd "$SCRIPT_DIR/python"
source venv/bin/activate
python matrix_benchmark.py
echo ""