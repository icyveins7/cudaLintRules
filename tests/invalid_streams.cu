__global__ void k() {}
void run() {
  k<<<1, 2>>>();
  k<<<dim3(1, 2), 2, 0>>>();
  k<<<1, 2, 0, 0>>>();
  k<<<1, 2, 0, (0x0U)>>>();
  k<<<1, 2, 0, nullptr>>>();
  k<<<1, 2, 0, NULL>>>();
  k<<<1, 2, 0, cudaStreamLegacy>>>();
}
