## CPU Benchmarking

To start off, we need to have the directory containing the extracted sub-directory `eucl_dist/` in the search path for modules. Let's say that path is `PATH0`. One way would be to change the current working directory to `PATH0`. Another would be to add `PATH0` into the search path, for which we would make use of [`sys.path`](https://docs.python.org/2/library/sys.html#sys.path), like so -

```python
import sys
sys.path.insert(0, "PATH0")
```

As CPU implementation of the distance finding, we have function `dist` in [`cpu_dist.py`](https://github.com/droyed/eucl_dist/blob/master/eucl_dist/cpu_dist.py).

For benchmarking, we have [`this script`](https://github.com/droyed/eucl_dist/blob/master/benchmarking/cpu_profiling_magic.py). This makes use of [`IPython's magic commands`](http://ipython.readthedocs.io/en/stable/interactive/magics.html), specifically [`%timeit`](http://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-timeit). As such, to run this script, we could copy and paste the contents of the script onto IPython console and this would ouput the speedups figures and also save them as `.npy` files for later study.

Now, the CPU version could be run in `MKL` and `non-MKL` environments. To enable `MKL` enviornment through anaconda, we need to add `anaconda/bin/` into system path `$PATH`. Upon running the profiling codes, we have the option to save the results as `.npy` files. While saving those `.npy` files, it would require user input on whether the setup has `MKL` enabled or not. So, its advisable to detect the same before running the script. Among various methods, one way is to use `.show_config()` method of `NumPy` or `SciPy`. Thus, running `numpy.__config__.show()` or `scipy.__config__.show()` would print a bunch of libraries info. In it, we need to look for `blas_mkl_info`. For example, with `MKL` enabled, at my end I get :

```python
blas_mkl_info:
    libraries = ['mkl_intel_lp64', 'mkl_intel_thread', 'mkl_core', 'iomp5', 'pthread']
    library_dirs = ['/home/[user]/anaconda2/lib']
    define_macros = [('SCIPY_MKL_H', None), ('HAVE_CBLAS', None)]
    include_dirs = ['/home/[user]/anaconda2/include']
```

Without `MKL`, I had :

```python
blas_mkl_info:
  NOT AVAILABLE
```

Thus, we would save the results separately for `MKL` and `non-MKL` environments as separate `.npy` files.

## GPU Benchmarking

For GPU version, we have function`dist` in [`gpu_dist.py`](https://github.com/droyed/eucl_dist/blob/master/eucl_dist/gpu_dist.py). The scipt to profile it could be found [`here`](https://github.com/droyed/eucl_dist/blob/master/benchmarking/gpu_profiling_magic.py). As with CPU version, we would copy and paste the contents from  it onto IPython console and run those. The results would be saved as `.npy` files.

## Combined results

After running scripts for CPU and GPU versions, we would have the speedup figures for all possible configurations. These figures were used and studied in the main article. These could be reproduced by loading `.npy` files saved earlier. The script to do so is available [`here`](https://github.com/droyed/eucl_dist/blob/master/benchmarking/print_speedups.py). Just make sure that the earlier saved `.npy` files are available in the current working directory.