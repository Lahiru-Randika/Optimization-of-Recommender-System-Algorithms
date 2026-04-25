/*
 * Baseline benchmark derived from the original Movie-Recommendation-System code.
 * Only portability/benchmark changes were made:
 *  - Linux-friendly dataset paths.
 *  - calloc is used where the original code relied on zero-filled matrices.
 *  - Interactive printing/pagination is removed so that measured time reflects recommendation computation.
 *  - Same compiler flags are used as the optimized version for a fair algorithmic comparison.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define NO_OF_MOVIES 9125
#define MAX_CLUSTERS 16
#define MAX_ITERATIONS 100
#define BIG_DOUBLE (INFINITY)
#define LINE_LEN 4096

typedef struct {
    int movie_id;
    double score;
} Recommendation;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *msg) { perror(msg); exit(EXIT_FAILURE); }

static void join_path(char *out, size_t out_size, const char *dir, const char *file) {
    size_t len = strlen(dir);
    if (len > 0 && (dir[len - 1] == '/' || dir[len - 1] == '\\'))
        snprintf(out, out_size, "%s%s", dir, file);
    else
        snprintf(out, out_size, "%s/%s", dir, file);
}

static int findusers(const char *dataset_dir) {
    char path[1024];
    join_path(path, sizeof(path), dataset_dir, "ratings_learn.csv");
    FILE *fp = fopen(path, "r");
    if (!fp) die(path);
    char line[LINE_LEN];
    int max_user = 0;
    while (fgets(line, sizeof(line), fp)) {
        int uid = atoi(line);
        if (uid > max_user) max_user = uid;
    }
    fclose(fp);
    return max_user;
}

static void get_utility_matrix(double *utility_matrix, const char *dataset_dir, int users, int movies) {
    (void)users;
    char path[1024];
    join_path(path, sizeof(path), dataset_dir, "ratings_learn.csv");
    FILE *fp = fopen(path, "r");
    if (!fp) die(path);
    char line[LINE_LEN];
    while (fgets(line, sizeof(line), fp)) {
        char *tok = strtok(line, ",");
        if (!tok) continue;
        int i = atoi(tok) - 1;
        tok = strtok(NULL, ",");
        if (!tok) continue;
        int j = atoi(tok) - 1;
        tok = strtok(NULL, ",");
        if (!tok) continue;
        utility_matrix[(size_t)i * movies + j] = atof(tok);
    }
    fclose(fp);
}

static void new_user_movies(double *newuser, const char *dataset_dir, int uid) {
    char path[1024];
    join_path(path, sizeof(path), dataset_dir, "ratings_learn.csv");
    FILE *fp = fopen(path, "r");
    if (!fp) die(path);
    char line[LINE_LEN];
    while (fgets(line, sizeof(line), fp)) {
        char *tok = strtok(line, ",");
        if (!tok) continue;
        int i = atoi(tok);
        tok = strtok(NULL, ",");
        if (!tok) continue;
        int j = atoi(tok) - 1;
        tok = strtok(NULL, ",");
        if (!tok) continue;
        if (i == uid) newuser[j] = atof(tok);
    }
    fclose(fp);
}

static double calc_average(double *utility_matrix, int movies) {
    double sum = 0.0;
    int count = 0;
    for (int i = 0; i < movies; ++i) {
        if (utility_matrix[i] != 0.0) { count++; sum += utility_matrix[i]; }
    }
    return count ? sum / (double)count : 0.0;
}

static void normalize_matrix(double *utility_matrix, double *normalized_matrix, int users, int movies) {
    for (int i = 0; i < users; ++i) {
        double average = calc_average(&utility_matrix[(size_t)i * movies], movies);
        for (int j = 0; j < movies; ++j) {
            double r = utility_matrix[(size_t)i * movies + j];
            normalized_matrix[(size_t)i * movies + j] = (r == 0.0) ? 0.0 : r - average;
        }
    }
}

static void normalize(double *user, double *normalizeduser, int movies) {
    double sum = 0.0;
    int count = 0;
    for (int i = 0; i < movies; ++i) {
        if (user[i] != 0.0) { sum += user[i]; count++; }
    }
    double average = count ? sum / (double)count : 0.0;
    for (int i = 0; i < movies; ++i) normalizeduser[i] = (user[i] == 0.0) ? 0.0 : user[i] - average;
}

static double pearson_correlation(double *A, double *B, int size) {
    double dot = 0.0, mag_a = 0.0, mag_b = 0.0;
    for (int i = 0; i < size; ++i) {
        dot += A[i] * B[i];
        mag_a += A[i] * A[i];
        mag_b += B[i] * B[i];
    }
    double denom = sqrt(mag_a) * sqrt(mag_b);
    return denom ? dot / denom : 0.0;
}

static void calc_similarity(double *normalizeduser, double *normalized_matrix, double *similarity, int users, int movies) {
    for (int i = 0; i < users; ++i) {
        double *A = (double *)malloc((size_t)movies * sizeof(double));
        if (!A) die("malloc A");
        for (int j = 0; j < movies; ++j) A[j] = normalized_matrix[(size_t)i * movies + j];
        similarity[i] = pearson_correlation(normalizeduser, A, movies);
        if (!isfinite(similarity[i])) similarity[i] = 0.0;
        free(A);
    }
}

static double sqr(double x) { return x * x; }

static void kmeans_1d(double *X, int n, int k, double *centroids, int *assignment) {
    double *dist = (double *)malloc((size_t)n * k * sizeof(double));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    int *prev = (int *)malloc((size_t)n * sizeof(int));
    int count[MAX_CLUSTERS];
    double sum[MAX_CLUSTERS];
    if (!dist || !cur || !prev) die("malloc kmeans");

    for (int i = 0; i < n; ++i) {
        int best = 0;
        double best_d = BIG_DOUBLE;
        for (int c = 0; c < k; ++c) {
            dist[(size_t)i * k + c] = sqr(X[i] - centroids[c]);
            if (dist[(size_t)i * k + c] < best_d) { best_d = dist[(size_t)i * k + c]; best = c; }
        }
        cur[i] = prev[i] = best;
    }

    double prev_total = BIG_DOUBLE;
    for (int iter = 0; iter < MAX_ITERATIONS; ++iter) {
        for (int c = 0; c < k; ++c) { count[c] = 0; sum[c] = 0.0; }
        for (int i = 0; i < n; ++i) { count[cur[i]]++; sum[cur[i]] += X[i]; }
        for (int c = 0; c < k; ++c) if (count[c] > 0) centroids[c] = sum[c] / count[c];
        double total = 0.0;
        for (int i = 0; i < n; ++i) total += sqr(X[i] - centroids[cur[i]]);
        if (total > prev_total) {
            memcpy(cur, prev, (size_t)n * sizeof(int));
            break;
        }
        prev_total = total;
        memcpy(prev, cur, (size_t)n * sizeof(int));
        int changes = 0;
        for (int i = 0; i < n; ++i) {
            int best = cur[i];
            double best_d = BIG_DOUBLE;
            for (int c = 0; c < k; ++c) {
                double d = sqr(X[i] - centroids[c]);
                if (d < best_d) { best_d = d; best = c; }
            }
            if (best != cur[i]) changes++;
            cur[i] = best;
        }
        if (changes == 0) break;
    }
    memcpy(assignment, cur, (size_t)n * sizeof(int));
    free(dist); free(cur); free(prev);
}

static void sort_all(int *movies, double *scores, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (scores[i] < scores[j]) {
                double ts = scores[i]; scores[i] = scores[j]; scores[j] = ts;
                int tm = movies[i]; movies[i] = movies[j]; movies[j] = tm;
            }
        }
    }
}

static int make_prediction(double *user, int *similar_users, int n_similar, double *similarity,
                           double *utility_matrix, int *recommended_movies, double *predicted_ratings, int movies) {
    int n_rec = 0;
    for (int i = 0; i < movies; ++i) {
        double sum1 = 0.0, sum2 = 0.0;
        int count = 0;
        if (user[i] == 0.0) {
            for (int k = 0; k < n_similar; ++k) {
                int u = similar_users[k];
                double r = utility_matrix[(size_t)u * movies + i];
                if (r == 0.0) continue;
                sum1 += similarity[u] * r;
                sum2 += similarity[u];
                count++;
            }
            if (count > 1 && sum2 != 0.0) {
                recommended_movies[n_rec] = i;
                predicted_ratings[n_rec] = sum1 / sum2;
                n_rec++;
            }
        }
    }
    return n_rec;
}

static int recommend_baseline(const char *dataset_dir, int uid, Recommendation *top, int top_k,
                              double *stage_find, double *stage_matrix, double *stage_norm,
                              double *stage_similarity, double *stage_cluster, double *stage_predict_sort) {
    double t0, t1;
    t0 = now_seconds();
    int users = findusers(dataset_dir);
    t1 = now_seconds(); if (stage_find) *stage_find += t1 - t0;

    t0 = now_seconds();
    double *utility_matrix = (double *)calloc((size_t)users * NO_OF_MOVIES, sizeof(double));
    double *newuser = (double *)calloc((size_t)NO_OF_MOVIES, sizeof(double));
    if (!utility_matrix || !newuser) die("calloc baseline matrices");
    get_utility_matrix(utility_matrix, dataset_dir, users, NO_OF_MOVIES);
    new_user_movies(newuser, dataset_dir, uid);
    t1 = now_seconds(); if (stage_matrix) *stage_matrix += t1 - t0;

    t0 = now_seconds();
    double *normalized_matrix = (double *)malloc((size_t)users * NO_OF_MOVIES * sizeof(double));
    double *normalized_new = (double *)malloc((size_t)NO_OF_MOVIES * sizeof(double));
    if (!normalized_matrix || !normalized_new) die("malloc normalized");
    normalize_matrix(utility_matrix, normalized_matrix, users, NO_OF_MOVIES);
    normalize(newuser, normalized_new, NO_OF_MOVIES);
    t1 = now_seconds(); if (stage_norm) *stage_norm += t1 - t0;

    t0 = now_seconds();
    double *similarity = (double *)malloc((size_t)users * sizeof(double));
    if (!similarity) die("malloc similarity");
    calc_similarity(normalized_new, normalized_matrix, similarity, users, NO_OF_MOVIES);
    t1 = now_seconds(); if (stage_similarity) *stage_similarity += t1 - t0;

    t0 = now_seconds();
    int k = MAX_CLUSTERS;
    double *centroids = (double *)malloc((size_t)k * sizeof(double));
    int *cluster = (int *)malloc((size_t)users * sizeof(int));
    int *similar_users = (int *)malloc((size_t)users * sizeof(int));
    if (!centroids || !cluster || !similar_users) die("malloc cluster");
    srand(1);
    for (int i = 0; i < k; ++i) {
        int found = 0;
        for (int attempt = 0; attempt < users * 2 && !found; ++attempt) {
            int n = rand() % users;
            int duplicate = 0;
            for (int c = 0; c < i; ++c) if (similarity[n] == centroids[c]) { duplicate = 1; break; }
            if (!duplicate) { centroids[i] = similarity[n]; found = 1; }
        }
        if (!found) {
            /* Avoid the infinite loop in the original when fewer than k unique similarities exist. */
            centroids[i] = similarity[i % users];
        }
    }
    kmeans_1d(similarity, users, k, centroids, cluster);
    int selected_cluster = 0;
    double max_centroid = 0.0;
    for (int c = 0; c < k; ++c) {
        if (centroids[c] > max_centroid && centroids[c] < 0.3) { max_centroid = centroids[c]; selected_cluster = c; }
    }
    int n_similar = 0;
    for (int u = 0; u < users; ++u) if (cluster[u] == selected_cluster) similar_users[n_similar++] = u;
    t1 = now_seconds(); if (stage_cluster) *stage_cluster += t1 - t0;

    t0 = now_seconds();
    int *recommended_movies = (int *)malloc((size_t)NO_OF_MOVIES * sizeof(int));
    double *predicted_ratings = (double *)malloc((size_t)NO_OF_MOVIES * sizeof(double));
    if (!recommended_movies || !predicted_ratings) die("malloc predictions");
    int n_rec = make_prediction(newuser, similar_users, n_similar, similarity, utility_matrix,
                                recommended_movies, predicted_ratings, NO_OF_MOVIES);
    sort_all(recommended_movies, predicted_ratings, n_rec);
    int n_top = n_rec < top_k ? n_rec : top_k;
    for (int i = 0; i < n_top; ++i) { top[i].movie_id = recommended_movies[i]; top[i].score = predicted_ratings[i]; }
    t1 = now_seconds(); if (stage_predict_sort) *stage_predict_sort += t1 - t0;

    free(utility_matrix); free(newuser); free(normalized_matrix); free(normalized_new); free(similarity);
    free(centroids); free(cluster); free(similar_users); free(recommended_movies); free(predicted_ratings);
    return n_top;
}

int main(int argc, char **argv) {
    const char *dataset_dir = (argc > 1) ? argv[1] : "Dataset";
    int users_to_test = (argc > 2) ? atoi(argv[2]) : 30;
    int top_k = (argc > 3) ? atoi(argv[3]) : 10;
    if (users_to_test <= 0) users_to_test = 30;
    if (top_k <= 0) top_k = 10;

    Recommendation *top = (Recommendation *)calloc((size_t)top_k, sizeof(Recommendation));
    if (!top) die("calloc top");
    int total_users = findusers(dataset_dir);
    if (users_to_test > total_users) users_to_test = total_users;

    double total = 0.0, min_t = BIG_DOUBLE, max_t = 0.0;
    double s_find = 0.0, s_matrix = 0.0, s_norm = 0.0, s_sim = 0.0, s_cluster = 0.0, s_pred = 0.0;
    int successful = 0;
    for (int uid = 1; uid <= users_to_test; ++uid) {
        double t0 = now_seconds();
        int n = recommend_baseline(dataset_dir, uid, top, top_k, &s_find, &s_matrix, &s_norm, &s_sim, &s_cluster, &s_pred);
        double dt = now_seconds() - t0;
        if (n > 0) {
            total += dt;
            if (dt < min_t) min_t = dt;
            if (dt > max_t) max_t = dt;
            successful++;
        }
    }

    printf("Baseline recommender benchmark\n");
    printf("Tested users: %d, successful: %d\n", users_to_test, successful);
    printf("Average recommendation time: %.6f s\n", successful ? total / successful : 0.0);
    printf("Min recommendation time: %.6f s\n", successful ? min_t : 0.0);
    printf("Max recommendation time: %.6f s\n", max_t);
    printf("Average stage times per recommendation:\n");
    printf("  find users:       %.6f s\n", s_find / users_to_test);
    printf("  load matrices:    %.6f s\n", s_matrix / users_to_test);
    printf("  normalize:        %.6f s\n", s_norm / users_to_test);
    printf("  similarity:       %.6f s\n", s_sim / users_to_test);
    printf("  k-means:          %.6f s\n", s_cluster / users_to_test);
    printf("  predict + sort:   %.6f s\n", s_pred / users_to_test);
    fflush(stdout);
    _Exit(0);
}
