import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# BuildExtension (ninja) honours MAX_JOBS; the image sets MAX_JOBS=4.
CUTLASS = os.environ.get("CUTLASS_PATH", "/opt/cutlass")

setup(
    name="custom_gemm",
    version="0.1",
    packages=["custom_gemm"],
    ext_modules=[
        CUDAExtension(
            name="custom_gemm._C",
            sources=["csrc/binding.cpp", "csrc/gemm_sm120.cu"],
            include_dirs=[f"{CUTLASS}/include", f"{CUTLASS}/tools/util/include"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3", "-std=c++17",
                    "-gencode=arch=compute_120a,code=sm_120a",   # SM120 only
                    "--expt-relaxed-constexpr", "--expt-extended-lambda",
                    "-lineinfo",                                  # source view in ncu
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
