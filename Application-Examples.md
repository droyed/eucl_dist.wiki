We will go through few cases involving different problem cases and discuss about the best configurations. We will run the examples on an IPython console.

### Example #1

We will start off with a common use case where we have two groups of points in a 3D space and we would like to find pairwise distances between them.

Let's setup inputs -

```python
In [2]: import numpy as np
   ...: a = np.random.rand(10000,3)
   ...: b = np.random.rand(10000,3)
```

Now, let's use our trusty `Scipy's` `cdist` and time it with the reliable timing profiler  `%timeit` -

```python
In [103]: from scipy.spatial.distance import cdist

In [104]: %timeit cdist(a, b, 'sqeuclidean')
1 loop, best of 3: 288 ms per loop
```

Let's use `sklearn's` `pairwise_distances` to achieve the same -

```python
In [105]: from sklearn.metrics.pairwise import pairwise_distances

In [106]: %timeit pairwise_distances(a,b, 'sqeuclidean')
1 loop, best of 3: 282 ms per loop
```

So, some marginal improvement there over the `Scipy` version.

Now, let's use the proposed method with default argument values -

```python
In [111]: from eucl_dist.cpu_dist import dist

In [112]: %timeit dist(a, b)
1 loop, best of 3: 233 ms per loop
```

Already some improvement! Referring to the [Combined best configurations table](https://github.com/droyed/eucl_dist/wiki/Main-Article#combined-best-configurations) and emloying the best configuration -

```python
In [114]: %timeit dist(a, b, matmul='gemm', method='ext', precision='float32')
10 loops, best of 3: 131 ms per loop
```

Not bad! `2x+` speedup over `pairwise_distances`!

With `MKL` enabled, going by the general speedups that we have seen with `MKL`, the speedup here should be **`3x+`**.

But, hold on. It's time to bring out the GPU into these hunger games -

```python
In [115]: from eucl_dist.gpu_dist import dist as gdist

In [116]: %timeit gdist(a, b)
10 loops, best of 3: 171 ms per loop
```

This is better than `pairwise_distances`, but slower than the proposed CPU version. Can we improve? Let's give it few more options. Again, referring to the [Combined best configurations table](https://github.com/droyed/eucl_dist/wiki/Main-Article#combined-best-configurations), we see that `optimize_level=3` would work the best for such an input -

```python
In [117]: %timeit gdist(a, b, optimize_level=3)
10 loops, best of 3: 111 ms per loop
```

Got it **`2.5x+`**!

Can we get more? We can, but there's a catch, well not exactly a catch, but more of a special bigger picture scenario if available. To explain it, let's say that the bigger picture consists of finding the minimum distances for each point in the first input against all its pair-wise distances in the second array.

With `sklearn`, we would have -

```python
In [120]: %timeit pairwise_distances(a,b, 'sqeuclidean').min(axis=1)
1 loop, best of 3: 353 ms per loop
```

So, the trick here with the GPU version is to keep the output distances in GPU, perform the `min` reduction on the GPU itself and then bring back the reduced output to the host CPU at a much lower cost owing to the lesser transfer cost and also, leverage the efficient reduction operation on GPU. So, first off we get those euclidean distances on GPU -

```python
In [121]: %timeit gdist(a, b, optimize_level=3, output='gpu')
10 loops, best of 3: 21.5 ms per loop
```

This is crazy enough speedup, if you compare against `353 ms` for `sklearn's` `pairwise_distances`. Now, `min` reduce using ` skcuda` and get back the output on host CPU -

```python
In [122]: import skcuda.misc as misc

In [124]: %timeit misc.min(gdist(a, b, optimize_level=3, output='gpu'), axis=1).get()
10 loops, best of 3: 27.6 ms per loop
```

Compare this against `353` from `sklearn` version to accomplish the same, showing **`12.5x+`** speedup!!

### Example #2

The second kind of problems would involve studying elements of two datasets that represent features. Thus, each column of the datasets would be one feature. In most cases of problems of that kind, we would have large number of features. Let's take a case with `2048` columns, which could be a case with inputs represnting `2048` features, or points in a `2048-dimensional` space, etc. -

```python
In [78]: a = np.random.rand(800,2048)
    ...: b = np.random.rand(800,2048)      
```

With `Scipy` and `sklearn` -

```python
In [79]: %timeit cdist(a, b, 'sqeuclidean')
1 loop, best of 3: 850 ms per loop

In [85]: %timeit pairwise_distances(a,b, 'sqeuclidean')
1 loop, best of 3: 850 ms per loop
```

With the best configurations from the proposed methods -

```python
In [86]: %timeit dist(a, b, matmul='dot', method='accum', precision='float32')
10 loops, best of 3: 23.5 ms per loop

In [87]: %timeit gdist(a, b, optimize_level=3)
100 loops, best of 3: 9.73 ms per loop
```

Speedups of **`36x+`** and **`87x+`** with CPU and GPU versions of the proposed method respectively over `pairwise_distances`! Just proving again that cases like these are the ones that we must keep in mind to best leverage GPU.

### Example #3

Finally, we would consider the best case scenario for the proposed implementations - Input of dtype `float32` and of sizes `800 x 2048` each -

```python
In [238]: a = np.random.rand(800,2048).astype(np.float32)
     ...: b = np.random.rand(800,2048).astype(np.float32)
     ...:

In [239]: from scipy.spatial.distance import cdist

In [240]: from sklearn.metrics.pairwise import pairwise_distances

In [241]: %timeit cdist(a, b, 'sqeuclidean')
1 loop, best of 3: 924 ms per loop

In [242]: %timeit pairwise_distances(a,b, 'sqeuclidean')
1 loop, best of 3: 922 ms per loop
```

So, those were the speedups with our trusted packages. Let's see how the proposed codes perform using the best configurations listed in the earlier section -

```python
In [244]: from eucl_dist.cpu_dist import dist

In [247]: from eucl_dist.gpu_dist import dist as gdist

In [253]: %timeit dist(a, b, matmul='dot', method='accum', precision='auto')
100 loops, best of 3: 14.3 ms per loop

In [255]: %timeit gdist(a, b, optimize_level=4)
100 loops, best of 3: 7.2 ms per loop
```

Speedup of **`64x+`** and **`128x+`** with the CPU and GPU based implementations respectively! This is in accordance with the speedups reported for those configurations.