# Installation

Python ≥ 3.10, a C++17 compiler, CMake ≥ 3.21 and Eigen (`sudo apt install build-essential cmake libeigen3-dev`). Run the commands from the repository root.

```bash
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 cmake ninja
pip install --no-build-isolation -e "./python[viz]"      # viz: the live viewer, optional

python3 -c "import gelifish; print(gelifish.__version__)"      # v1.0.2
```

The core needs numpy, scipy, pyyaml, tqdm (progress bars) and Eigen headers. OpenMP is used if found: the ring's votes,
the voxel memory and the keypoint shapes split over `OMP_NUM_THREADS`, and the results do not
depend on it. The `viz` extra adds pyridescence (it needs a display). `--no-build-isolation` matters: with isolation the build tree records
a throwaway `/tmp/pip-build-env` cmake, and the editable rebuild fails on every later import.
Editing `cpp/` or `python/pybind/` rebuilds on import.

## C++

The core is a header-only C++17 library: every block (preprocess, ground, moving objects, keypoints) and the
`gelifish::Pipeline` that chains them live in `cpp/gelifish/include/gelifish/`. There is nothing to compile for it, and
no Python involved: the Python package and the ROS 2 node are wrappers over the same headers. Use it when you want
GeLiFiSH inside your own C++ code, for example next to an odometry front-end.

It needs [Eigen](https://eigen.tuxfamily.org) ≥ 3.3 (found by CMake, linked for you). OpenMP is used if CMake finds it.
Both come with the target `gelifish::gelifish`, together with the C++17 requirement and `-ffp-contract=off`
(no fused multiply-add, so results match the Python package). You do not set any of them yourself.

There are two ways to get the target.

**Inside your build, as a git submodule** (the simplest, and what you want to track a version):

```bash
git submodule add https://github.com/LTU-RAI/GeLiFiSH.git third_party/GeLiFiSH
```

```cmake
add_subdirectory(third_party/GeLiFiSH/cpp/gelifish)
target_link_libraries(my_target PRIVATE gelifish::gelifish)
```

**Installed on the system, found with `find_package`:**

```bash
cmake -S cpp/gelifish -B build/gelifish
cmake --install build/gelifish --prefix <prefix>        # e.g. /usr/local, or a directory of your own
```

```cmake
find_package(gelifish REQUIRED)                          # with -DCMAKE_PREFIX_PATH=<prefix> if it is not a system path
target_link_libraries(my_target PRIVATE gelifish::gelifish)
```

The install copies the headers and a CMake package; it builds nothing. Then `#include "gelifish/pipeline/pipeline.hpp"` and
see [the C++ example](library.md#c) for the calls. `gelifish::Config{}` holds the defaults of `config/gelifish.yaml`; the
yaml itself is read by the Python package only, so in C++ you set the config struct's fields directly (see
[Configuration](configuration.md)).

## As a submodule of another Python package

The Python package builds its extension from the headers of the same checkout (`python/CMakeLists.txt` adds
`../cpp/gelifish`), so it needs the whole repository, not `python/` alone. If your project vendors GeLiFiSH as a
submodule in `third_party/GeLiFiSH`, install it from there into your environment:

```bash
pip install --no-build-isolation ./third_party/GeLiFiSH/python
```

Install the build requirements first (`scikit-build-core pybind11 cmake ninja`, as above), or drop `--no-build-isolation` and let pip fetch them. To make it a dependency of a
package instead, list it in that package's `pyproject.toml`; this clones the repository and builds from its
`python/` folder, with the build requirements fetched by pip:

```toml
dependencies = ["gelifish @ git+https://github.com/LTU-RAI/GeLiFiSH.git#subdirectory=python"]
```

Only an editable install (`-e`) needs `--no-build-isolation`; a normal install can use pip's isolated build.

## ROS 2

The node is a separate colcon package and does not need the Python package: see [ros/README.md](../ros/README.md).
Build it without the virtual environment active.
