import os
import subprocess
import sys
from pathlib import Path
from setuptools import setup, find_packages, Extension
from setuptools.command.build_ext import build_ext
import shutil


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        if not Path("CMakeLists.txt").exists():
            raise RuntimeError("CMakeLists.txt not found!")

        debug = int(os.environ.get("DEBUG", 0)) if self.debug is None else self.debug
        cfg = "Debug" if debug else "Release"

        SOC_VERSION = os.environ.get("SOC_VERSION", "Ascend910B2")
        ASCEND_CANN_PACKAGE_PATH = os.environ.get(
            "ASCEND_CANN_PACKAGE_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
        )

        cmake_args = [
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DSOC_VERSION={SOC_VERSION}",
            f"-DASCEND_CANN_PACKAGE_PATH={ASCEND_CANN_PACKAGE_PATH}",
        ]

        if not sys.platform.startswith("linux"):
            raise RuntimeError("Only Linux is supported for this package.")

        build_args = ["--config", cfg, "--", "-j4"]

        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        # 配置
        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=build_temp)
        # 构建
        subprocess.check_call(["cmake", "--build", "."] + build_args, cwd=build_temp)

        # 找到生成的 .so 文件，并复制到 setuptools 指定的输出路径
        import glob

        built_so_files = list(build_temp.glob("**/_C.*.so"))
        if not built_so_files:
            raise RuntimeError("Could not find built .so file for _C extension")

        # setuptools 期望的最终路径（例如 build/lib.linux-x86_64-3.10/flash_muon_npu/_C.cpython-...-linux-gnu.so）
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        ext_fullpath.parent.mkdir(parents=True, exist_ok=True)

        # 复制 .so 到 setuptools 管理的位置
        shutil.copy2(built_so_files[0], ext_fullpath)


setup(
    name="flash_muon_npu",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[CMakeExtension("flash_muon_npu._C")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
    python_requires=">=3.10",
    platforms=["linux"],
)
