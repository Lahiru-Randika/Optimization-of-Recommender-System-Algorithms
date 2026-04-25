# Optimized Movie Recommender System

Optimized C implementation of a collaborative filtering movie recommender system with benchmark results showing improved recommendation time.

## Project Context

This repository contains my optimized implementation and benchmark code for **Assignment 2 - Recommender System Algorithms and Computational Optimizations** in the Scientific Computing module.

The assignment was based on the preliminary recommender system available in the original GitHub repository:

https://github.com/shubham-bhatnagar/Movie-Recommendation-System

The original project implements a movie recommendation system in C using collaborative filtering. My work focused on analyzing the original implementation, identifying computational bottlenecks, and reducing the average time required to generate recommendations.

## Files in This Repository

This repository contains only the files needed to show my benchmark and optimized implementation.

| File | Description |
|---|---|
| `baseline_benchmark.c` | Benchmarkable baseline version derived from the original GitHub code. It removes interactive menu/output overhead and measures recommendation computation time. |
| `optimized_recommender.c` | Optimized recommender implementation. It reduces recommendation time using precomputation and more efficient similarity calculation. |
| `README.md` | Project explanation and run instructions. |
| `210527J_Assignment2_Optimization_Challenge...` | Final assignment report/document containing analysis, profiling, optimization strategy, and results. |

## Required Dataset

The dataset is **not included** in this repository. To run the programs, download or copy the `Dataset` folder from the original GitHub repository:

https://github.com/shubham-bhatnagar/Movie-Recommendation-System

After downloading, place the `Dataset` folder in the same directory as the C files.

The final folder structure should look like this:

```text
Optimized-Movie-Recommender-System/
│
├── baseline_benchmark.c
├── optimized_recommender.c
├── README.md
├── 210527J_Assignment2_Optimization_Challenge...
│
└── Dataset/
    ├── ratings_learn.csv
    ├── movies.csv
    ├── movies_genres.csv
    └── other dataset files if available
```

The two important files required for benchmarking are mainly:

```text
Dataset/ratings_learn.csv
Dataset/movies.csv
Dataset/movies_genres.csv
```

## Tools and Environment

The code was tested using:

| Item | Details |
|---|---|
| Operating System | Windows |
| Terminal | PowerShell |
| Compiler | GCC through MSYS2 / MinGW |
| Language | C |
| Build flags | `-O2 -std=c11` |
| Tested users | 10 |
| Recommendations | Top 10 |

## How to Compile and Run

Open PowerShell in the repository folder.

### 1. Compile the baseline benchmark

```powershell
gcc -O2 -std=c11 baseline_benchmark.c -lm -o baseline_benchmark.exe
```

### 2. Run the baseline benchmark

```powershell
.\baseline_benchmark.exe ".\Dataset" 10 10
```

Arguments:

```text
.\baseline_benchmark.exe <dataset_folder> <number_of_users_to_test> <top_k>
```

Example:

```powershell
.\baseline_benchmark.exe ".\Dataset" 10 10
```

### 3. Compile the optimized recommender

```powershell
gcc -O2 -std=c11 optimized_recommender.c -lm -o optimized_recommender.exe
```

### 4. Run the optimized recommender

```powershell
.\optimized_recommender.exe ".\Dataset" 10 10
```

Arguments:

```text
.\optimized_recommender.exe <dataset_folder> <number_of_users_to_test> <top_k>
```

Example:

```powershell
.\optimized_recommender.exe ".\Dataset" 10 10
```

## Baseline Benchmark Result

The clean baseline benchmark was executed using:

```powershell
.\baseline_benchmark.exe ".\Dataset" 10 10
```

Result:

| Measurement | Value |
|---|---:|
| Tested users | 10 |
| Successful recommendations | 10 |
| Average recommendation time | 0.078345 s |
| Minimum recommendation time | 0.069221 s |
| Maximum recommendation time | 0.083436 s |

Stage breakdown:

| Stage | Average time per recommendation |
|---|---:|
| Find users | 0.005811 s |
| Load matrices | 0.035602 s |
| Normalize | 0.016680 s |
| Similarity | 0.015584 s |
| K-means | 0.000263 s |
| Predict + sort | 0.000157 s |

The main bottleneck was repeated matrix loading and normalization.

## Optimized Result

The optimized implementation was executed using:

```powershell
.\optimized_recommender.exe ".\Dataset" 10 10
```

Result:

| Measurement | Value |
|---|---:|
| Users | 548 |
| Movies | 9125 |
| Tested users | 10 |
| Successful recommendations | 10 |
| One-time load/precompute time | 0.088074 s |
| Average recommendation time | 0.001137 s |
| Minimum recommendation time | 0.000530 s |
| Maximum recommendation time | 0.003897 s |

## Performance Improvement

| Program | Average time | Minimum time | Maximum time |
|---|---:|---:|---:|
| Original interactive `recommender.c` | 0.414700 s | 0.351000 s | 0.541000 s |
| `baseline_benchmark.c` | 0.078345 s | 0.069221 s | 0.083436 s |
| `optimized_recommender.c` | 0.001137 s | 0.000530 s | 0.003897 s |

The main comparison is between the clean baseline benchmark and the optimized implementation.

```text
Speedup = 0.078345 / 0.001137
        ≈ 68.91x
```

```text
Percentage reduction = ((0.078345 - 0.001137) / 0.078345) × 100
                     ≈ 98.55%
```

## Optimization Strategies Used

The optimized implementation improves the original recommender system using the following strategies:

1. **Load data once**  
   The dataset is loaded one time at program startup instead of being reloaded for every recommendation.

2. **Precompute reusable values**  
   User means, normalized ratings, vector norms, and rated movie lists are computed once and reused.

3. **Sparse similarity computation**  
   Similarity is computed only over movies rated by the target user instead of scanning all movies.

4. **Reduce repeated memory allocation**  
   Temporary allocations inside repeated loops are reduced.

5. **Top-k recommendation maintenance**  
   Only the best top-10 recommendations are maintained instead of sorting all candidate movies.

6. **Safe k-means centroid selection**  
   The k-means initialization was bounded to avoid long or infinite loops when similarity values repeat.

## Sample Optimized Output

For user 1, the optimized implementation produced recommendations such as:

```text
1. Star Wars: Episode V - The Empire Strikes Back (1980)
2. Star Trek IV: The Voyage Home (1986)
3. Men in Black (a.k.a. MIB) (1997)
4. Moonstruck (1987)
5. Independence Day (a.k.a. ID4) (1996)
```

## Notes

- This repository does not include the original full GitHub project.
- The dataset should be copied from the original repository before running.
- The baseline benchmark is not the original interactive program. It is a clean timing version derived from the original logic so that computation time can be compared fairly.
- The optimized implementation preserves the main collaborative filtering idea while reducing repeated work.

## Author

**Lahiru Randika**  
Registration Number: **210527J**
