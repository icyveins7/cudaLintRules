void wait_for_device() {
  cudaDeviceSynchronize();
  ::cudaDeviceSynchronize();
  CUDA_CHECK(cudaDeviceSynchronize());
}
