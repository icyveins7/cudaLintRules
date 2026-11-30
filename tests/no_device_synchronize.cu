void wait_for_stream(cudaStream_t stream, cudaEvent_t event) {
  cudaStreamSynchronize(stream);
  cudaEventSynchronize(event);
  // cudaDeviceSynchronize();
  const char *name = "cudaDeviceSynchronize()";
}
