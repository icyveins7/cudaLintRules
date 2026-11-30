cudaStream_t stream() { return 0; }
__global__ void kernel() {}

void run() {
  kernel<<<1, 32, 0, stream()>>>();
}
