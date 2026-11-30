namespace ns {
struct Other {
  void allocate() { cudaMallocPitch(&ptr, &pitch, width, height); }
  void release() { cudaFree(ptr); }
};

class Buffer {
  friend void outsider() { cudaMalloc(&ptr, bytes); }
};

void helper() { cudaMallocAsync(&ptr, bytes, stream); }
}

namespace other {
class Buffer {
  void release() { cudaFreeArray(array); }
};
}

void raw() {
  ::cudaFreeAsync(ptr, stream);
  cudaMalloc3D(&pitched, extent);
}
