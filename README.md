# Optimized Movie Recommender System

Optimized C implementation of a collaborative filtering movie recommender system with benchmark results showing improved recommendation time.

## Project Overview

This project is based on the original C recommender system from:

https://github.com/shubham-bhatnagar/Movie-Recommendation-System

The objective of this work is to analyze the original recommender system, identify computational bottlenecks, and optimize the average time required to generate movie recommendations.

The recommender system uses collaborative filtering. It compares the rating vector of a target user with other users, finds similar users, and recommends movies based on the ratings of those similar users.

## Assignment Context

This repository was prepared for **Scientific Computing - Assignment 2: Recommender System Algorithms and Computational Optimizations**.

The assignment required:

- Executing the original recommender system
- Measuring recommendation time
- Profiling the implementation
- Identifying bottlenecks
- Optimizing the recommendation process
- Reporting the execution environment, profiling method, bottlenecks, optimization strategies, and time measurements

## Files Included

| File / Folder | Description |
|---|---|
| `Dataset/` | Dataset files used by the recommender system |
| `baseline_benchmark.c` | Clean benchmark version of the original algorithm |
| `optimized_recommender.c` | Optimized recommender implementation |
| `Makefile` | Build commands for compiling the programs |
| `Scientific_Computing_Recommender_Report.md` | Report content in Markdown format |
| `README.md` | Project explanation and run instructions |

## Dataset Files Required

The `Dataset` folder should contain the following files:

```text
ratings_learn.csv
movies.csv
movies_genres.csv
```

## Build Instructions

### Compile the baseline benchmark

```bash
gcc -O2 -std=c11 baseline_benchmark.c -lm -o baseline_benchmark.exe
```

### Compile the optimized recommender

```bash
gcc -O2 -std=c11 optimized_recommender.c -lm -o optimized_recommender.exe
```

## Run Instructions

### Run baseline benchmark

```bash
./baseline_benchmark.exe "./Dataset" 10 10
```

### Run optimized recommender

```bash
./optimized_recommender.exe "./Dataset" 10 10
```

The arguments are:

```text
<dataset_path> <number_of_users_to_test> <top_k_recommendations>
```

Example:

```bash
./optimized_recommender.exe "./Dataset" 10 10
```

This tests the first 10 users and generates top-10 recommendations.

## Optimization Summary

The original implementation repeatedly performed several expensive operations for every recommendation request. The optimized version reduces this repeated work.

Main optimizations:

1. Load the dataset once instead of loading files repeatedly.
2. Precompute user average ratings.
3. Precompute normalized rating vectors.
4. Precompute user vector norms.
5. Store the list of movies rated by each user.
6. Compute similarity only over movies rated by the target user.
7. Avoid repeated temporary memory allocation.
8. Maintain only the top-k recommendations instead of sorting all candidate movies.
9. Use safer k-means centroid initialization to avoid long or infinite loops.

## Timing Results

### Original interactive GitHub program

The original interactive program was executed 10 times manually using the same input sequence.

| Measurement | Time |
|---|---:|
| Average time | 0.414700 s |
| Minimum time | 0.351000 s |
| Maximum time | 0.541000 s |

This time includes menu handling, console output, user input flow, and recommendation computation.

### Clean baseline benchmark

| Measurement | Time |
|---|---:|
| Average recommendation time | 0.078345 s |
| Minimum recommendation time | 0.069221 s |
| Maximum recommendation time | 0.083436 s |

### Optimized recommender

| Measurement | Time |
|---|---:|
| One-time load/precompute time | 0.088074 s |
| Average recommendation time | 0.001137 s |
| Minimum recommendation time | 0.000530 s |
| Maximum recommendation time | 0.003897 s |

## Performance Improvement

The main comparison is between the clean baseline benchmark and the optimized implementation.

```text
Speedup = 0.078345 / 0.001137 ≈ 68.91x
```

```text
Time reduction ≈ 98.55%
```

Therefore, the optimized implementation reduces the average recommendation time from **0.078345 s** to **0.001137 s**, giving an approximate **68.91x speedup**.

## Sample Optimized Output

For user 1, the optimized recommender produced top movie recommendations such as:

- Star Wars: Episode V - The Empire Strikes Back (1980)
- Star Trek IV: The Voyage Home (1986)
- Men in Black (a.k.a. MIB) (1997)
- Moonstruck (1987)
- Independence Day (a.k.a. ID4) (1996)

## Notes

- The original interactive program was used to understand and verify the GitHub code behavior.
- `baseline_benchmark.c` was used for fair timing because it removes interactive input and output overhead.
- `optimized_recommender.c` preserves the main collaborative filtering idea while improving computational efficiency.
- The optimized version still uses dense matrices, so further improvements could use sparse matrix storage, approximate nearest-neighbour search, caching, parallelization, or matrix factorization.

## Author

Lahiru Randika  
Registration Number: 210527J
