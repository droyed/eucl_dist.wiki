<div id='introduction'/>

## Introduction

Distance computations between two sets of data have [`many forms`](https://en.wikipedia.org/wiki/Distance). Among those, [`euclidean distance`](https://en.wikipedia.org/wiki/Euclidean_distance) is widely used across many domains. Computing it at different computing platforms and levels of computing languages warrants different approaches. At Python level, the most popular one is [`SciPy's cdist`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html#scipy.spatial.distance.cdist). In the recent years, we have seen contributions from [`scikit-learn`](http://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.pairwise_distances.html) to the same cause and those have brought about some speedups over its counterpart in `SciPy`. The motivation with this codebase is to bring in further speedups by using an altogether different approach to distance finding and in the process leverage parallel architectures like GPU. We will also study the best use cases that are suited to each of those implementations.

<div id='prospective_method'/>

## Prospective method

As a note for reference for use throughout this article, we will assume that the columns hold the dimensions. Thus, a dataset holding n-dimensional points would be represented by `n` number of columns, while each row would be one point.

The prospective method which forms the basis of this codebase has been around for sometime. Few external references could be found here - [`1`](https://statinfer.wordpress.com/2011/11/14/efficient-matlab-i-pairwise-distances/), [`2`](http://nonconditional.com/2014/04/on-the-trick-for-computing-the-squared-euclidian-distances-between-two-sets-of-vectors/), [`3`](https://medium.com/dataholiks-distillery/l2-distance-matrix-vectorization-trick-26aa3247ac6c). Few Stack Overflow posts that inspired the contents of this codebase were - [`1`](https://stackoverflow.com/a/23911671), [`2`](https://stackoverflow.com/a/26994722), [`3`](https://stackoverflow.com/a/42994680), [`4`](https://stackoverflow.com/questions/34110493). The codebase presented along with this repository improves upon those existing methods and are summarized at the end - [`Improvements with this repo?`](https://github.com/droyed/eucl_dist/wiki/Main-Article#improvements-with-this-repo).

Let's state the method in mathematical terms. So, we have two arrays `A` and `B` with shapes as - `(M,d)` and `(N,d)`. Thus, we are dealing with `d-dimensional` datasets. To compute the squared euclidean distance for each pair of elements off them - `x` and `y`, we need to find :

```python
(Xik-Yjk)**2 = Xik**2 + Yjk**2 - 2*Xik*Yjk
```

and then sum along `k` to get the distance at coressponding point as `dist(Xi,Yj)`.

Using associativity, it reduces to :

```python
dist(Xi,Yj) = sum_k(Xik**2) + sum_k(Yjk**2) - 2*sum_k(Xik*Yjk)
```

So, the three parts are :

* The first one after sum-reduction would have a size of `(m)`. We need to use this across all columns of output for addition. In NumPy terms, we could extend this to `2D` to spread it across all columns.

* The second one after sum-reduction would have a size of `(n)`. We need to use this across all rows of output, again for addition.

* The last one could be translated to matrix multiplication after transposing `B`:  `-2*matrix_multiplication(A,B.T)`.

Summarizing, the final output for all points would be an addition of those three terms :

```python
dist = sum_rows(A^2), sum_rows(B^2), -2*matrix_multiplication(A, B)  (I)
```

This forms the basis of the proposals that would follow in the quest of finding better solutions.

<div id='cpu_methodology'/>

## Methodology

There are various ways those sum reductions could be implemented with tweaks to fit different software procedures and work well across various hardware architectures including parallel ones.

### I. Accumulation based

Direct translation of (I) to NumPy using its universal functions [`ufuncs`](https://docs.scipy.org/doc/numpy-1.12.0/reference/ufuncs.html) would give us the distances, like so -

```python
dist = (A**2).sum(axis=1)[:,numpy.newaxis] \
     + (B**2).sum(axis=1) \
     - 2*numpy.dot(A,B.T)                                           (II)
```

Those element-wise squared summations could be offloaded to [`numpy.einsum`](https://docs.scipy.org/doc/numpy/reference/generated/numpy.einsum.html) which is very efficient for such cases as it performs two tasks of squaring and then summing along each row in one step. Thus, a better method and one that would be used across both of our CPU and GPU implementations, would be -

```python
dist = numpy.einsum('ij,ij->i',A,A)[:,numpy.newaxis] \
     + numpy.einsum('ij,ij->i',B,B) \
     - 2*numpy.dot(A,B.T)                                          (III)
```

Please note that [`numpy.newaxis`](https://docs.scipy.org/doc/numpy/reference/arrays.indexing.html#numpy.newaxis) is used to extend the arrays to `2D` to leverage [`NumPy broadcasting`](https://docs.scipy.org/doc/numpy/reference/ufuncs.html#broadcasting) by performing those element-wise summations in a vectorized manner.

We could think of the matrix-multiplication as the main task and then we are accumulating into it the sum of squared rows along the rows and columns.

### II. Extended versions based

There's another way to do everything in a matrix multiplication with the idea of performing those row-wise squared summations as sum-reductions of a matrix multiplication itself.  Let's consider `A` and `B` as two arrays of shapes : `(M,3)` and `(N,3)`, i.e. `2D` NumPy arrays representing `M` points and `N` points in a three-dimensional space.  The process would be to create extended array versions of the input arrays, with the idea of performing matrix-multiplication between them leading us directly to the squared distance output.

With `M=3` and `N=2`, `A` and `B`  would represent three and two points respectively in a `3D` space. Those extended arrays could be presented schematically as shown next.

A-extended, `A_ext`:

![Extended A](https://raw.githubusercontent.com/droyed/eucl_dist/master/wiki/img/A_ext.png)

B-extended, `B_ext`:

![Extended B](https://raw.githubusercontent.com/droyed/eucl_dist/master/wiki/img/B_ext.png)

Matrix-multiplication between `X_ext` and `Y_ext` would result in a `(M,N)= (3,2)` shaped array, which is the desired output of squared euclidean distances.

SciPy provides a thin python wrapper to efficiently perform the matrix-multiplication using BLAS routines - `sgemm` and `dgemm` for single and double precision values respectively. This could replace the `numpy.dot` part in `(II)` and `(III)`.

Also, using a single precision `float32` would give greater performance benefits as compared to double precision `float64`, but with lowered precision. So, with type casting to `float32` for inputs that are not already of that precision might yield more performance efficient implementations. For inputs that are already of `float32` datatypes, we should see the best results.

<div id='cpu_implementation'/>

## CPU Implementation

Based on the discussion in the previous section, we have three options as arguments to a prospective implementation to go about finding the euclidean distances. Let's list them for clarity :

- Accumulation based one or extended version, which we are naming as `'accum'` and `'ext'` respectively.

- NumPy's `dot` or SciPy's `sgemm`/`dgemm`. We are calling them as - `'dot'` and `'gemm'` respectively for the function input argument.

- Using `'float32'` for type-casting into `single-precision`/`numpy.float32` datatype or `'auto'` to signal to the code to decide the best possible datatype on it own i.e. automatically. This is the last input argument.

Employing the three options as arguments along with the two input arrays `A` and `B`, gives us the following syntax with its default values, like so :

```python
dist(A,B, matmul="dot", method="ext", precision="auto")
```

**Note for third input argument :** For `int` datatype inputs, we need to convert to `float` datatype. This is because `numpy.dot` is much more faster with `float32` and `float64` datatypes than with `int` datatype for the current NumPy version `(1.12.0)`. Between `float32` and `float64`, the former is better on performance. So, for `int` datatype inputs, we would use `float32` with either of the two input options for the third input argument.

<div id='boost_mkl'/>

### Boost with MKL

The proposed methods are largely based on matrix multiplications and as such any performance boost in those would lead to boost with the proposed implementations. There are various packages - `ATLAS`/ `MKL`/ `OpenBLAS` etc. that support the matrix multiplication operation for NumPy and SciPy. The benchmark results presented earlier were with OpenBLAS. Now, MKL is known to be [`faster than OpenBLAS`](https://software.intel.com/en-us/articles/performance-comparison-of-openblas-and-intel-math-kernel-library-in-r). It would be interesting to see the kind of speedups we might achieve with MKL for our problem.

<div id='cpu_benchmarking'/>

### Benchmarking

#### Benchmarking model

We would use four sets for benchmarking - One with minimal number of dimensions -  `3` and with varying number of rows, preferably a high value. Another with relatively higher number of dimensions - `300`, while having moderate number of data points. The idea is to showcase how various input arguments work, specifically `'ext'` versus `'accum'` for `method` argument to the proposed solution code. For variety, we would use one dataset in middle of those two types of datasets in terms of number of data points and dimensions. The final set would have `2048` columns (dimensions). This set is specifically aimed at testing out `GPU` codes that are implemented to leverage the max. total of `1024` threads available with most GPUs. We will cover the strategies related to GPU implementations a bit later.

For reference the system configuration used for benchmarking results had the specifications as listed below :

	NumPy version         : 1.12.0
	SciPy version         : 0.18.1
	Python version        : 2.7.12 (GCC 5.4.0)
    scikit-learn version  : 0.19.dev0

	Operating System: Ubuntu 16.04
	RAM: 16GB
	CPU Model: Intel(R) Core(TM) i7-6700HQ CPU @ 2.60GHz (# Cores=4, # Threads=8)
	GPU Model : NVIDIA GeForce GTX 960M  (# CUDA Cores=640)


As mentioned earlier, `scikit-learn's` `pairwise_distances` faired better than `SciPy's` `cdist`. So, for our tests we will use `pairwise_distances` to compare against the proposed implementations.

#### Benchmarking results

Running the [`profiling code`](https://github.com/droyed/eucl_dist/blob/master/benchmarking/cpu_profiling_magic.py) on the system with the specifications mentioned earlier, speedups for all configurations and thereafter filtering out configurations for the best speedups for each of the three datatypes - `int(int64)`, `float32` and `float64` are collected and those are shown below :

                        dot                          gemm                       
                        ext          accum            ext          accum        
                       auto float32   auto float32   auto float32   auto float32
    INT 5000  x    3   2.08    2.16   1.22    1.21   2.17    2.19   0.41    0.41
        10000 x    3   2.15    2.13   1.41    1.41   2.16    2.16   0.43    0.42
        5000  x   20   6.26    6.19   3.77    3.78   6.50    6.43   1.22    1.23
        500   x  300   5.63    5.46  22.55   19.27   5.07    5.64   9.37    8.01
        1000  x  300   8.44   10.78  37.33   37.77  17.07   17.96  19.61   19.54
        500   x 2048   6.04    6.00  34.30   27.99   6.45    6.50  14.77   14.99
        800   x 2048   7.98    7.88  52.48   50.96  11.62    9.43  15.49   17.39
    F32 5000  x    3   1.99    1.85   1.16    1.18   2.23    2.26   1.25    1.27
        10000 x    3   2.13    2.11   1.37    1.37   2.07    2.11   1.35    1.36
        5000  x   20   6.35    6.50   3.87    3.82   6.70    6.77   3.92    3.91
        500   x  300   8.40    8.33  28.30   27.75  10.98   11.00  22.71   22.64
        1000  x  300  13.74   12.35  29.53   30.52  13.56   13.39  25.97   33.76
        500   x 2048   8.31    8.22  46.35   45.78  13.34   13.15  28.67   28.61
        800   x 2048  10.10   10.14  63.92   63.16  16.26   15.30  36.32   35.97
    F64 5000  x    3   1.15    2.18   0.66    0.66   1.14    2.19   0.65    0.51
        10000 x    3   1.24    2.43   0.77    0.76   1.26    2.52   0.81    0.64
        5000  x   20   3.47    6.60   2.13    1.99   3.80    6.78   2.11    1.69
        500   x  300   5.45    8.19  17.45   17.51   6.74   10.09  14.01   13.12
        1000  x  300   7.50   12.43  19.77   19.57   8.30   14.29  16.64   16.16
        500   x 2048   5.60    7.50  23.08   31.59   8.56   11.84  18.69   19.12
        800   x 2048   6.19    9.23  34.09   33.88   9.63   13.39  19.60   22.60

Filtering for the configurations that gave us best performance for each dataset, we would have :

                     matmul method precision Speedup
    INT 5000  x    3   gemm    ext   float32   2.194
        10000 x    3   gemm    ext   float32   2.164
        5000  x   20   gemm    ext      auto   6.499
        500   x  300    dot  accum      auto   22.55
        1000  x  300    dot  accum   float32   37.77
        500   x 2048    dot  accum      auto    34.3
        800   x 2048    dot  accum      auto   52.48
    F32 5000  x    3   gemm    ext   float32    2.26
        10000 x    3    dot    ext      auto   2.134
        5000  x   20   gemm    ext   float32   6.769
        500   x  300    dot  accum      auto    28.3
        1000  x  300   gemm  accum   float32   33.76
        500   x 2048    dot  accum      auto   46.35
        800   x 2048    dot  accum      auto   63.92
    F64 5000  x    3   gemm    ext   float32   2.191
        10000 x    3   gemm    ext   float32   2.522
        5000  x   20   gemm    ext   float32   6.775
        500   x  300    dot  accum   float32   17.51
        1000  x  300    dot  accum      auto   19.77
        500   x 2048    dot  accum   float32   31.59
        800   x 2048    dot  accum      auto   34.09


Based on the best speedups results, it seems dataype `float32` represented by the block of `F32` seems to be giving maximum performance across all dataset sizes. This makes sense when correlated to the implementations, as we are using `sgemm/dgemm` and `dot` for the matrix-multiplications. `dot` is considerably faster with `float32` datatypes, whereas `sgemm` is optimized for single precision datatype `float32` and is generally faster than `dgemm` with less precision requirement. Other datatype cases involve type casting and the overhead is pegging back performance for those cases. Thus, unless we need best possible precision with `float64`, we can use `float32` for the best possible performance.

For benchmarking the `MKL` side, we set out to setup a [`MKL based environment supported by Anaconda`](https://docs.continuum.io/mkl-optimizations/). Upon running the same profiling code as used earlier, for some reason we got noticeably higher runtimes for both `SciPy's` `cdist` and `sklearn's` `pairwise_distances` based distance-finding implementations. Also, as promised earlier we would use `sklearn's` `pairwise_distances` as the reference and measure the speedups with the proposed implementations against it. So, for a fair play, we would use `pairwise_distances`'s' timings from the previous setup without MKL and compare against the timings from MKL boosted proposed implementations. With the system configuration available, `MKL` enabled setup allowed us to leverage `4` threads for maximum performance.

The speedups thus obtained with `MKL` enabled setup are listed below :

                        dot                          gemm                       
                        ext          accum            ext          accum        
                       auto float32   auto float32   auto float32   auto float32
    INT 5000  x    3   4.04    4.04   1.81    1.81   4.05    4.06   0.48    0.48
        10000 x    3   3.82    3.83   1.92    1.92   3.84    3.83   0.46    0.46
        5000  x   20  10.73   10.71   5.37    5.36  11.11   11.11   1.43    1.43
        500   x  300  11.48   11.51  42.43   42.55  16.12   16.20  18.06   18.13
        1000  x  300  21.76   21.77  62.96   63.07  26.79   26.81  25.84   25.88
        500   x 2048   7.97    7.92  53.09   53.15  12.08   12.06  28.40   28.44
        800   x 2048   9.40    9.41  65.52   65.54  14.31   14.31  30.61   30.67
    F32 5000  x    3   4.04    4.05   1.78    1.77   4.16    4.07   1.80    1.79
        10000 x    3   3.81    3.81   1.91    1.91   3.82    3.81   1.93    1.93
        5000  x   20  11.50   11.51   5.66    5.67  11.94   11.93   5.63    5.63
        500   x  300  13.75   13.82  52.96   53.12  20.96   21.12  44.92   45.20
        1000  x  300  18.92   18.94  56.64   56.69  23.81   23.85  49.00   49.19
        500   x 2048  11.35   11.36  73.99   74.22  19.39   19.40  40.73   40.87
        800   x 2048  12.43    9.26  53.59   85.89  23.12   23.09  52.79   52.84
    F64 5000  x    3   2.02    3.98   0.90    0.90   2.03    3.99   0.91    0.71
        10000 x    3   2.24    4.46   1.12    1.12   2.25    4.47   1.13    0.79
        5000  x   20   6.08   11.85   3.01    3.01   6.24   12.30   3.00    2.34
        500   x  300   6.94   12.94  26.08   26.14   9.07   18.83  21.90   23.93
        1000  x  300   9.81   17.70  26.82   26.87  11.87   22.01  23.87   27.53
        500   x 2048   6.33   10.54  43.12   43.15  11.39   15.16  24.53   30.67
        800   x 2048   6.84   11.58  43.21   43.22  11.82   17.11  20.92   26.92

With the best configurations, the speedups are -

                     matmul method precision  Speedup
    INT 5000  x    3   gemm  accum   float32     4.06
        10000 x    3   gemm  accum      auto     3.84
        5000  x   20   gemm  accum   float32    11.11
        500   x  300    dot    ext   float32    42.55
        1000  x  300    dot    ext   float32    63.07
        500   x 2048    dot    ext   float32    53.15
        800   x 2048    dot    ext   float32    65.54
    F32 5000  x    3   gemm  accum      auto     4.16
        10000 x    3   gemm  accum      auto     3.82
        5000  x   20   gemm  accum      auto    11.94
        500   x  300    dot    ext   float32    53.12
        1000  x  300    dot    ext   float32    56.69
        500   x 2048    dot    ext   float32    74.22
        800   x 2048    dot    ext   float32    85.89
    F64 5000  x    3   gemm  accum   float32     3.99
        10000 x    3   gemm  accum   float32     4.47
        5000  x   20   gemm  accum   float32    12.30
        500   x  300    dot    ext   float32    26.14
        1000  x  300   gemm    ext   float32    27.53
        500   x 2048    dot    ext   float32    43.15
        800   x 2048    dot    ext   float32    43.22

Thus, the average boost with MKL over the non-MKL version (that used OpenBLAS) appears to be around `1.6x`. This is consistent across both OpenBLAS instances as used by NumPy's `dot` and SciPy's `sgemm/dgemm`.

Few conclusions could be drawn from the results. Foremost, `float32` seems to be best datatype. Thus, moving the focus on that specific datatype `F32` from the results table, we see that for cases with smaller number of cols `3`, we are getting a speedup of around `4`. As we increase the number of cols, the speedups make correlated increase in performance and at `2048` cols, we have `85x+` speedup and is expected to increase further with more dimensions(cols).

Now, different configurations seem to be producing the best speedups for each of those input shapes. Let's discuss them so that we could choose the best configuration for a given input in the next section.

<div id='chose_right_args'/>

### Choosing right inputs

There are three optional arguments that decide how the inputs are processed and thus affect the performance to compute the euclidean distances.

The first argument can be `'gemm'` or `'dot'`. `gemm` is basically `sgemm` and `dgemm` for `float32` and `float64` datatype inputs respectively. These are thin wrappers that call BLAS codes. `dot` represents using NumPy's matrix multiplication `numpy.dot`. Given the underlying matrix-multiplication package for use with NumPy and SciPy, it seems we need to choose this argument in conjunction with the last argument.

The second argument affects the performance in a big way depending the shape of inputs. It accepts two inputs : `'ext'` and `'accum'`. The former creates extended versions of the input arrays, while the latter does accumulation for row-wise squared summations. For details, please refer to the start of this article. For inputs with relatively higher number of dimensions, the number of sum-reductions per output element for the `'ext'` case is relatively smaller than for `'accum'` case. This explains the better performance with `'accum'` for such inputs. This is the key to choosing the second argument.

The last argument decides the precision for the output. This can be `'auto'` or `'float32'`. `'auto'` maintains the datatype for output same as the input for `float` datatype ones, while it uses `float32` datatype output for `int` datatype inputs. Using `'float32'` as the input that forces the output datatype to `float32` could bring about a significant speedup for `int` and `float64` datatype inputs. BLAS based matrix-multiplications are optimized for `float32` and `float64` data. `SciPy`'s `cdist` and `Scikit-learn`'s `pairwise_distances` outputs `float64` output irrespective of the input datatype, even for computing squared euclidean distances. For `int` datatype, we don't really need that much of precision. So, we could improve performance over `SciPy` and `scikit-learn` ones by using `float32` based matrix multiplication if lowered precision isn't an issue for `float64` datatype inputs.

<div id='gpu_implementation'/>

## GPU implementation

GPUs are best leveraged when we deal with compute heavy parallellizable problems. For the proposed methods, sum-reductions and sum-accumulations form the bulk of compute. Since, each of the output element could be computed independent of others, it's parallelizable as well. The only bottleneck could be cases where the data transfers between CPU host and GPU device could dominate.


In terms of software support, we would use [`skcuda`](http://scikit-cuda.readthedocs.io/) module that provides us thin wrappers for accomplishing few tasks that are relevant here. First off, it has methods to transfer data back and forth between CPU host and GPU device. The data class is called GPUArray and its directly borrowed from [`PyCUDA`](https://documen.tician.de/pycuda/array.html#the-gpuarray-array-class), which `skcuda` uses the under the hood anyway. Now, `skcuda` also has support for CUBLAS to perform matrix multiplications along with accumulations, namely - [`skcuda.linalg.dot`](http://scikit-cuda.readthedocs.io/en/latest/generated/skcuda.linalg.dot.html) and [`skcuda.linalg.add_dot`](http://scikit-cuda.readthedocs.io/en/latest/generated/skcuda.linalg.add_dot.html) respectively. This is a perfect setup for us, as we would need those to perform the matrix-multiplications and accumulations. For the maximum possible control and hence performance, we could write CUDA kernels and compile those with [`PyCUDA`](http://mathema.tician.de/software/pycuda) for running inside Python environment. Having a common data array class between these two platforms means a seamless data exchange and also allows us to create implementations with varying degrees of control over GPU resources and ease of use.

<div id='gpu_methodology'/>

### Various methods

 Making use of the available GPU tools, we could have broadly speaking three methods and for reference we would refer to the two input arrays as `a` and `b` :

**Method #1:** Transfer `a` and `b` to GPU. Perform matrix multiplication on GPU. Get results back to CPU. Accumulate squared sum of rows of the input into it. Note that, we would need a scaling of `2` for either `a` or `b` before the matrix multiplication.

**Method #2:** Second method basically gets the squared sum of rows of the inputs on GPU, let's call it `c_gpu`. Then, we transfer `a` and `b` onto GPU, perform matrix multiplication there and finally adds in `c_gpu`. The result if needed could be transferred back to CPU. Now, based on how we accomplish the first part of getting squared sum of rows, we would have few sub-methods, namely three -

- **2.A** Compute squared sum of rows of the inputs and then perform broadcasted  element-wise summations, all on CPU. Then, transfer this array to GPU. This is the needed `c_gpu`.

- **2.B** Compute squared sum of rows of the inputs, giving us two `1D` arrays. Transfer these as two arrays onto GPU. Create a `zeros` array directly on GPU and in two steps add in the two summed arrays in a broadcasted manner.  Again, the services of `skcuda` could be availed here, specifically : [`skcuda.misc.add.add_matvec`](http://scikit-cuda.readthedocs.io/en/latest/generated/skcuda.misc.add_matvec.html). Thus, we would populate the element-wise summation of squared sum of rows on GPU as `c_gpu`.

- **2.C** Same as previous one (2.B), but instead of using `skcuda's` help, we would roll out our own CUDA kernel, with the idea of having more control, specifically making use of threads and blocks and in the process attaining best possible performance for such a methodology.

**Method #3:** In this method, we would make most possible use of custom CUDA kernel implementations. Some CUDA jargon is used to explain few things here. We would perform both squared summations of rows of the inputs and then compute their element-wise summations on GPU with two separate CUDA kernels. This is expected to be the best of the lot. To compute squared summations of rows, we will use divide and conquer strategy to compute the summations on the very efficient shared memory of GPU and thus reduce the problem to `O(log N)`. The best test case for this would be an input with `2048` columns. We could load and sum two blocks of `1024` elements from the global memory and load into shared memory. This would make use of the maximum number of threads - `1024` available to us and thus perform these summations and loading in a vectorized manner. The later stages of sum reductions would compute those in shared memory, which along with the reduced `O(log N)` complexity means a very efficient GPU implementation.

Thus, considering each of the three sub-methods from the second one as separate implementations, in total we would end up with five GPU solutions.

The implementation as source codes could be found [`here`](https://github.com/droyed/eucl_dist/blob/master/eucl_dist/gpu_dist.py).

<div id='intricacies'/>

### Intricacies

There are various criteria and intricacies involved with the implementations of the GPU methodologies discussed earlier.

**I. GPU resources**
This section involves few of the intricacies of CUDA environment, so some knowledge on it would help in understanding the details shared here. The grid size for the CUDA kernel invocations is set at `10`. This is used in conjunction with the `1024` threads for the block size. We are leveraging shared memory for the computations of squared summation of rows. We are loading data from global memory onto shared memory with a grid of `10` blocks, each with `1024` threads in one go. Now, shared memory is fast, but limited and its capacity varies across GPU hardware generations and models. `1024` is a standard number for block size in most cases and is preferred to make maximum use of threads. So, the only variable that we need to play around would be the grid size. For our case, with the given GPU model : `GTX 960M`'s shared memory specifications, `10` worked as the grid size. To tweak the grid size, we need to edit [`gpu_supp.py`](https://github.com/droyed/eucl_dist/blob/master/eucl_dist/gpu_supp.py).

**II. Precision**
GPUs' single precision is many folds better than the double precision and as such if lowered precision when dealing with double precision input data is permitted, GPUs can bring about noticeable performance benefits. It's easier to work with the assumption of single precision, as we can allocate maximum resources to the implementations. So, to simplify things, we are type casting the inputs to `float32` precision as pre-processing.

**III. Output datatype: Keeping output data on GPU**
There are a total of five GPU solutions to solve our case. Among those, except the first one, rest get the final output on the GPU. There are benefits to keeping the output data on GPU and not immediately bring it back to the CPU host. The sole intention here is to minimize the data transfer cost. Thus, in a bigger picture case if we need to perform any reduction operation, we might want to perform that operation too on GPU and then bring back the smaller output to CPU for a lower cost. Given that we have `5` GPU implementations with four of them generating the output on GPU, we could put an option for those `4` implementations whether the user wants to have the output data on GPU or not. Thus, we would have a total of `9` input configurations to choose from to get euclidean distances.

Summarizing, the syntax would be :

```python
dist(a, b, optimize_level=0, output="cpu")
```

Briefly listing the operations involved with various modes for the first argument :

	optimize_level = 0: 
        Transfer input arrays to GPU.
        Perform matrix-multiplication of them on GPU.
        Transfer them back to CPU.
        Into it, add in squared summation of rows from the two
        input arrays in two separate steps allowing for broadcasting.

	optimize_level = 1:
        Perform squared summation of rows on CPU.
        Do their element-wise addition on CPU to obtain a 2D array.
        Transfer it to GPU.
        Add into it matrix multiplication of inputs arrays.
    
	optimize_level = 2:
        Perform squared summation of rows on CPU.
        Transfer these to GPU.
        Do their element-wise addition on GPU using skcuda module.
        Add it to the matrix multiplication of input arrays obtained on
        GPU using CUBLAS again supported by skcuda module.
                        
	optimize_level = 3:
        Perform squared summation of rows on CPU.
        Transfer them to GPU.
        Do their element-wise addition on GPU using custom CUDA kernel.
        Add it to the matrix multiplication of input arrays obtained on
        GPU using CUBLAS supported by skcuda module.

	optimize_level = 4:
        Transfer input arrays to GPU.
        Perform squared summation of their rows on GPU using custom CUDA kernel.
        Add it to the matrix multiplication of input arrays obtained on
        GPU using CUBLAS supported by skcuda module.

The second argument basically decides whether to keep the final data on GPU or bring it back to CPU, applicable for `optimize_level = 1,2,3,4`. Thus, `output = "cpu"` and `output="gpu"` are the two options for it. For `optimize_level = 0`, we don't have the option of `output = "gpu"`, given the way the corresponding method is implemented.

<div id='gpu_benchmarking'/>

### Benchmarking

#### Benchmarking model

As with the CPU benchmarking done earlier, we would use the same sets of inputs. Also, as mentioned earlier, we had the last set with `2048` columns. This set was specifically designed to test out the CUDA kernel based GPU implementations that were leveraging `1024` threads for sum reductions. We expect the maximum performance on that set. Also, as mentioned earlier, since we are type-casting inputs to single precision for all of the GPU implementations, we would restrict our benchmarking to `float32` datatype only. The system configuration stays the same.

#### Benchmarking results

Running the [`profiling code`](https://github.com/droyed/eucl_dist/blob/master/benchmarking/gpu_profiling_magic.py), speedups for all `9` configurations and thereafter the best configurations are tabulated as shown below :

	Speedups :
                  cpu:0  cpu:1  cpu:2  cpu:3  cpu:4  gpu:1  gpu:2  gpu:3  gpu:4
    5000  x    3    1.4    1.1    1.1    2.4    2.3    1.9    2.0   11.9    9.5
    10000 x    3    1.6    1.3    1.2    2.4    2.4    2.5    1.9   13.3   11.6
    5000  x   20    4.3    3.6    3.8    7.5    6.9    5.8    6.2   35.2   25.5
    500   x  300   29.2   27.3   22.1   26.0   21.4   33.8   25.6   31.2   24.7
    1000  x  300   45.3   45.6   42.9   57.6   47.2   61.2   54.1   83.2   61.5
    500   x 2048   75.3   82.8   76.1   81.3   83.3   89.8   83.5   89.0   89.4
    800   x 2048  106.7  116.2  111.6  122.4  122.9  125.0  121.5  131.3  132.9

	Best speedups :
                    CPU            GPU        
                 Config Speedup Config Speedup
    5000  x    3  cpu:3     2.4  gpu:3    11.9
    10000 x    3  cpu:3     2.4  gpu:3    13.3
    5000  x   20  cpu:3     7.5  gpu:3    35.2
    500   x  300  cpu:0    29.2  gpu:1    33.8
    1000  x  300  cpu:3    57.6  gpu:3    83.2
    500   x 2048  cpu:4    83.3  gpu:1    89.8
    800   x 2048  cpu:4   122.9  gpu:4   132.9


**Note :** It must be noted that the headers `cpu` and `gpu` refer to state that the final output resides in CPU and GPU respectively and are not to be confused by their implementations. All of these implementations leverage GPU in varying proportions as decided by the `optimize_level` and is denoted as the numeral next to strings `cpu` or `gpu` for each header.

Few observations could be drawn from the results :

I. For inputs with relatively lesser columns - `3` and `20`, assigning output datatype of `gpu` brings about quite noticeable speedups. This makes sense because the transfer overhead of bringing the huge data back would be costly. For large columns cases, the performance gap lessens quite significantly. The factor at play here is the ratio of sum-reductions per output element.

II. Moving the focus to `'gpu'` cases for less columns case, we see that using `optimize_level` of `3` or `4` are the best case scenarios. With large columns, the performance numbers are comparable to each other.


<div id='combined_best_configs'/>

## Combined best configurations

Combining all of the speedup results that we got from various CPU and GPU implementations, we could tabulate the configurations that gave us the best performance for each dataset size. The idea is to have a quick lookup table that would facilitate the selection of configurations, given the conditions that are listed below :

- Dataset size
- Hardware capability to choose between CPU and GPU
- For GPU capable setups, considering the problem requirements whether we need to solve bigger picture scenarios that could allow us to keep the distances on GPU, to leverage GPU for further computations. As seen earlier, keeping the output on GPU has huge speedup benefits over an otherwise case.

The best configurations and their corresponding speedup numbers are listed below with single-precision datatype inputs :

<div id='Combined best configurations:table'/>

                  noMKL                             MKL                             CPU            GPU        
                 matmul method precision Speedup matmul method precision Speedup Config Speedup Config Speedup
    5000  x    3   gemm    ext   float32     2.3   gemm    ext      auto     4.2  cpu:3     2.4  gpu:3    11.9
    10000 x    3    dot    ext      auto     2.1   gemm    ext      auto     3.8  cpu:3     2.4  gpu:3    13.3
    5000  x   20   gemm    ext   float32     6.8   gemm    ext      auto    11.9  cpu:3     7.5  gpu:3    35.2
    500   x  300    dot  accum      auto    28.3    dot  accum   float32    53.1  cpu:0    29.2  gpu:1    33.8
    1000  x  300   gemm  accum   float32    33.8    dot  accum   float32    56.7  cpu:3    57.6  gpu:3    83.2
    500   x 2048    dot  accum      auto    46.4    dot  accum   float32    74.2  cpu:4    83.3  gpu:1    89.8
    800   x 2048    dot  accum      auto    63.9    dot  accum   float32    85.9  cpu:4   122.9  gpu:4   132.9


<div id='conclusion'/>

## Conclusion

Looking at the speedups across various CPU and GPU implementations, we see that the speedups in general, scale linearly against the number of dimensions (columns). That sets up the initial motivation into why someone would want to look into such matrix multiplication based methods for computing euclidean distances. For cases with relatively lesser number of columns, to squeeze out the best possible performance, closer look into the various CPU and GPU configurations would be needed. A bigger picture would let us optimize further, as shown with GPU configurations. For cases involving relatively higher number of columns, given the noticeably high speedups, there's a stong argument in favour of leveraging these implementations.

<div id='improvements'/>

## Improvements with this repo?

Let's summarize what's new with this codebase that are bringing out noticeable improvements over the existing methods :

- Extended versions based approach : Uses better memory layout to create those extended arrays as we are using the contiguous memory locations for both accessing and assigning.

- Accumulation based approach : Leverages more efficient `numpy.einsum` from NumPy module that does squaring and sum-reduction in one call. This has been explored in [this Stack overflow post](https://stackoverflow.com/a/42994680). We are further improving on it by by storing the matrix-multiplication result and subsequently adding into it squared row-wise summations of input arrays along the rows and columns in two subsequent steps.

- GPU implementation : Presents GPU solutions to compute the distances by accumulation method. This includes low-level CUDA kernels for more control and explicit use of shared memory, together with `skcuda's` highly functional API calls to leverage GPU device for ease of use. The major tool for pushing the performance figures has been the use of CUBLAS for efficiently performing those matrix-multiplications on GPU.

<div id='future_work'/>

## Future work

We see quite a lot of potential on improvement with GPU implementations with concepts like asynchronous data transfers, kernel invocations, use of streams, etc. `skcuda` module also has functions to leverage batched CUBLAS calls and multi-GPU setups. So, those could be quickly deployed and tested. When working with large datasets, we can certainly improve on throughput by dividing the input data into smaller ones. This would be specially true for GPU implementations, as some of those use shared memory, which is limited per GPU. On the CPU side, again with multi-core strategies, there are lots of possibilities of further performance boost.


## Feedback/Contributing

Feedback of any sorts on improving this article are most welcome. Send a pull request for the same.

