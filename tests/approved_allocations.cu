namespace ns {
template <typename T> struct Buffer {
  void allocate() { cudaMalloc(&ptr, bytes); }
  void allocate2d() { cudaMallocPitch(&ptr, &pitch, width, height); }
  ~Buffer() { cudaFree(ptr); }
  void reset();
  void release();
};

template <typename T> void Buffer<T>::reset() {
  ::cudaMallocAsync(&ptr, bytes, stream);
  cudaFreeAsync(ptr, stream);
}
}

void ns::Buffer<int>::release() {
  cudaMallocArray(&array, &desc, width, height);
  cudaFreeArray(array);
}
