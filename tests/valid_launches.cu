__global__ void k() {}
void run(cudaStream_t stream) {
  // k<<<1, 2>>>();
  k<<<dim3(1, 2), dim3(4, 8), 0, stream>>>();
  k<<<1, 2, 0, cudaStreamPerThread>>>();
}
