/*
 * Optimized movie recommender benchmark for the Scientific Computing challenge.
 *
 * Optimizations compared with the original GitHub implementation:
 *  - Dataset is loaded once instead of being rebuilt for every recommendation.
 *  - User means, normalized ratings, and vector norms are precomputed once.
 *  - Pearson/dense-cosine similarity uses only movies rated by the target user.
 *  - No per-user malloc/copy inside the similarity loop.
 *  - Top-10 recommendations are maintained directly instead of sorting all candidates.
 *  - Non-interactive benchmark using clock_gettime(CLOCK_MONOTONIC).
 *
 * Build:
 *   gcc -O2 -std=c11 optimized_recommender.c -lm -o optimized_recommender
 *
 * Run:
 *   ./optimized_recommender Dataset 30 10
 *   args: <dataset_dir> <number_of_users_to_test> <top_k>
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef MAX_CLUSTERS
#define MAX_CLUSTERS 16
#endif
#define MAX_ITERATIONS 100
#define BIG_DOUBLE (INFINITY)
#define LINE_LEN 4096

typedef struct {
    int movie_id;
    double score;
} Recommendation;

typedef struct {
    int num_users;
    int num_movies;
    double *rating;       /* dense utility matrix: users x movies */
    double *norm_rating;  /* centered rating matrix */
    double *user_mean;
    double *user_norm_sq;
    int *rated_count;
    int **rated_movies;   /* per-user list of rated movie indices */
    int *rated_len;
    char **movie_names;
    char **movie_genres;
} Model;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *msg) {
    perror(msg);
    exit(EXIT_FAILURE);
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (!p) die("malloc");
    memcpy(p, s, n);
    return p;
}

static void join_path(char *out, size_t out_size, const char *dir, const char *file) {
    size_t len = strlen(dir);
    if (len > 0 && (dir[len - 1] == '/' || dir[len - 1] == '\\'))
        snprintf(out, out_size, "%s%s", dir, file);
    else
        snprintf(out, out_size, "%s/%s", dir, file);
}

static int count_lines(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) die(path);
    char line[LINE_LEN];
    int count = 0;
    while (fgets(line, sizeof(line), fp)) count++;
    fclose(fp);
    return count;
}

static int find_max_user(const char *ratings_path) {
    FILE *fp = fopen(ratings_path, "r");
    if (!fp) die(ratings_path);
    char line[LINE_LEN];
    int max_user = 0;
    while (fgets(line, sizeof(line), fp)) {
        int uid = atoi(line);
        if (uid > max_user) max_user = uid;
    }
    fclose(fp);
    return max_user;
}

static void strip_newline(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) {
        s[n - 1] = '\0';
        n--;
    }
}

static char *csv_second_field_simple(char *line) {
    char *first = strchr(line, ',');
    if (!first) return xstrdup("");
    char *second = first + 1;
    char *end = strchr(second, ',');
    if (end) *end = '\0';
    strip_newline(second);
    return xstrdup(second);
}

static void load_movie_text(Model *m, const char *dataset_dir) {
    char path[1024];
    char line[LINE_LEN];

    m->movie_names = (char **)calloc((size_t)m->num_movies, sizeof(char *));
    m->movie_genres = (char **)calloc((size_t)m->num_movies, sizeof(char *));
    if (!m->movie_names || !m->movie_genres) die("calloc movie text");

    join_path(path, sizeof(path), dataset_dir, "movies.csv");
    FILE *fp = fopen(path, "r");
    if (!fp) die(path);
    int idx = 0;
    while (idx < m->num_movies && fgets(line, sizeof(line), fp)) {
        m->movie_names[idx++] = csv_second_field_simple(line);
    }
    fclose(fp);

    join_path(path, sizeof(path), dataset_dir, "movies_genres.csv");
    fp = fopen(path, "r");
    if (!fp) die(path);
    idx = 0;
    while (idx < m->num_movies && fgets(line, sizeof(line), fp)) {
        m->movie_genres[idx++] = csv_second_field_simple(line);
    }
    fclose(fp);

    for (int i = 0; i < m->num_movies; ++i) {
        if (!m->movie_names[i]) m->movie_names[i] = xstrdup("");
        if (!m->movie_genres[i]) m->movie_genres[i] = xstrdup("");
    }
}

static Model *model_load(const char *dataset_dir, double *load_seconds) {
    double t0 = now_seconds();
    char ratings_path[1024], movies_path[1024];
    join_path(ratings_path, sizeof(ratings_path), dataset_dir, "ratings_learn.csv");
    join_path(movies_path, sizeof(movies_path), dataset_dir, "movies.csv");

    Model *m = (Model *)calloc(1, sizeof(Model));
    if (!m) die("calloc model");
    m->num_users = find_max_user(ratings_path);
    m->num_movies = count_lines(movies_path);

    size_t cells = (size_t)m->num_users * (size_t)m->num_movies;
    m->rating = (double *)calloc(cells, sizeof(double));
    m->norm_rating = (double *)calloc(cells, sizeof(double));
    m->user_mean = (double *)calloc((size_t)m->num_users, sizeof(double));
    m->user_norm_sq = (double *)calloc((size_t)m->num_users, sizeof(double));
    m->rated_count = (int *)calloc((size_t)m->num_users, sizeof(int));
    m->rated_len = (int *)calloc((size_t)m->num_users, sizeof(int));
    if (!m->rating || !m->norm_rating || !m->user_mean || !m->user_norm_sq || !m->rated_count || !m->rated_len)
        die("calloc matrices");

    FILE *fp = fopen(ratings_path, "r");
    if (!fp) die(ratings_path);
    char line[LINE_LEN];
    while (fgets(line, sizeof(line), fp)) {
        char *tok = strtok(line, ",");
        if (!tok) continue;
        int uid = atoi(tok) - 1;
        tok = strtok(NULL, ",");
        if (!tok) continue;
        int mid = atoi(tok) - 1;
        tok = strtok(NULL, ",");
        if (!tok) continue;
        double r = atof(tok);
        if (uid >= 0 && uid < m->num_users && mid >= 0 && mid < m->num_movies) {
            size_t pos = (size_t)uid * (size_t)m->num_movies + (size_t)mid;
            if (m->rating[pos] == 0.0) m->rated_count[uid]++;
            m->rating[pos] = r;
        }
    }
    fclose(fp);

    m->rated_movies = (int **)calloc((size_t)m->num_users, sizeof(int *));
    if (!m->rated_movies) die("calloc rated_movies");
    for (int u = 0; u < m->num_users; ++u) {
        if (m->rated_count[u] > 0) {
            m->rated_movies[u] = (int *)malloc((size_t)m->rated_count[u] * sizeof(int));
            if (!m->rated_movies[u]) die("malloc rated list");
        }
    }

    for (int u = 0; u < m->num_users; ++u) {
        double sum = 0.0;
        for (int j = 0; j < m->num_movies; ++j) {
            double r = m->rating[(size_t)u * m->num_movies + j];
            if (r != 0.0) sum += r;
        }
        m->user_mean[u] = (m->rated_count[u] > 0) ? sum / (double)m->rated_count[u] : 0.0;
    }

    for (int u = 0; u < m->num_users; ++u) {
        for (int j = 0; j < m->num_movies; ++j) {
            size_t pos = (size_t)u * m->num_movies + j;
            double r = m->rating[pos];
            if (r != 0.0) {
                double nr = r - m->user_mean[u];
                m->norm_rating[pos] = nr;
                m->user_norm_sq[u] += nr * nr;
                m->rated_movies[u][m->rated_len[u]++] = j;
            }
        }
    }

    load_movie_text(m, dataset_dir);
    if (load_seconds) *load_seconds = now_seconds() - t0;
    return m;
}

static void model_free(Model *m) {
    if (!m) return;
    for (int u = 0; u < m->num_users; ++u) free(m->rated_movies[u]);
    for (int j = 0; j < m->num_movies; ++j) {
        free(m->movie_names[j]);
        free(m->movie_genres[j]);
    }
    free(m->rated_movies);
    free(m->movie_names);
    free(m->movie_genres);
    free(m->rating);
    free(m->norm_rating);
    free(m->user_mean);
    free(m->user_norm_sq);
    free(m->rated_count);
    free(m->rated_len);
    free(m);
}

static double sqr(double x) { return x * x; }

static double calc_distance_1d(double a, double b) { return sqr(a - b); }

static void kmeans_1d(const double *x, int n, int k, double *centroids, int *assignment) {
    double *dist = (double *)malloc((size_t)n * (size_t)k * sizeof(double));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    int *prev = (int *)malloc((size_t)n * sizeof(int));
    int count[MAX_CLUSTERS];
    double sum[MAX_CLUSTERS];
    if (!dist || !cur || !prev) die("malloc kmeans");

    for (int i = 0; i < n; ++i) {
        int best = 0;
        double best_d = BIG_DOUBLE;
        for (int c = 0; c < k; ++c) {
            dist[(size_t)i * k + c] = calc_distance_1d(x[i], centroids[c]);
            if (dist[(size_t)i * k + c] < best_d) {
                best_d = dist[(size_t)i * k + c];
                best = c;
            }
        }
        cur[i] = prev[i] = best;
    }

    double prev_total = BIG_DOUBLE;
    for (int iter = 0; iter < MAX_ITERATIONS; ++iter) {
        for (int c = 0; c < k; ++c) { count[c] = 0; sum[c] = 0.0; }
        for (int i = 0; i < n; ++i) {
            int c = cur[i];
            count[c]++;
            sum[c] += x[i];
        }
        for (int c = 0; c < k; ++c) {
            if (count[c] > 0) centroids[c] = sum[c] / (double)count[c];
        }

        double total = 0.0;
        for (int i = 0; i < n; ++i) total += calc_distance_1d(x[i], centroids[cur[i]]);
        if (total > prev_total) {
            memcpy(cur, prev, (size_t)n * sizeof(int));
            for (int c = 0; c < k; ++c) { count[c] = 0; sum[c] = 0.0; }
            for (int i = 0; i < n; ++i) { count[cur[i]]++; sum[cur[i]] += x[i]; }
            for (int c = 0; c < k; ++c) if (count[c] > 0) centroids[c] = sum[c] / (double)count[c];
            break;
        }
        prev_total = total;
        memcpy(prev, cur, (size_t)n * sizeof(int));

        int changes = 0;
        for (int i = 0; i < n; ++i) {
            int best = cur[i];
            double best_d = BIG_DOUBLE;
            for (int c = 0; c < k; ++c) {
                double d = calc_distance_1d(x[i], centroids[c]);
                if (d < best_d) { best_d = d; best = c; }
            }
            if (best != cur[i]) changes++;
            cur[i] = best;
        }
        if (changes == 0) break;
    }
    memcpy(assignment, cur, (size_t)n * sizeof(int));
    free(dist);
    free(cur);
    free(prev);
}

static void select_initial_centroids(const double *similarity, int n, int k, double *centroids) {
    for (int i = 0; i < k; ++i) {
        int found = 0;
        for (int attempt = 0; attempt < n * 2 && !found; ++attempt) {
            int idx = rand() % n;
            int duplicate = 0;
            for (int c = 0; c < i; ++c) {
                if (similarity[idx] == centroids[c]) { duplicate = 1; break; }
            }
            if (!duplicate) { centroids[i] = similarity[idx]; found = 1; }
        }
        if (!found) {
            /* Avoid the infinite loop in the original when fewer than k unique similarities exist. */
            centroids[i] = similarity[i % n];
        }
    }
}

static void insert_topk(Recommendation *top, int *top_count, int top_k, int movie_id, double score) {
    if (top_k <= 0) return;
    int n = *top_count;
    if (n < top_k) {
        int pos = n;
        while (pos > 0 && top[pos - 1].score < score) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos].movie_id = movie_id;
        top[pos].score = score;
        *top_count = n + 1;
    } else if (score > top[n - 1].score) {
        int pos = n - 1;
        while (pos > 0 && top[pos - 1].score < score) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos].movie_id = movie_id;
        top[pos].score = score;
    }
}

static int recommend_optimized(const Model *m, int uid_1based, int top_k, Recommendation *top) {
    int uid = uid_1based - 1;
    if (uid < 0 || uid >= m->num_users || m->rated_len[uid] == 0 || m->user_norm_sq[uid] == 0.0) return 0;

    int n_users = m->num_users;
    int n_movies = m->num_movies;
    const double target_norm = sqrt(m->user_norm_sq[uid]);
    double *similarity = (double *)calloc((size_t)n_users, sizeof(double));
    double *centroids = (double *)malloc(MAX_CLUSTERS * sizeof(double));
    int *cluster = (int *)malloc((size_t)n_users * sizeof(int));
    int *similar_users = (int *)malloc((size_t)n_users * sizeof(int));
    if (!similarity || !centroids || !cluster || !similar_users) die("malloc recommendation");

    /* Optimized similarity: target vector is non-zero only at its rated movies. */
    for (int u = 0; u < n_users; ++u) {
        double denom = target_norm * sqrt(m->user_norm_sq[u]);
        if (denom == 0.0) { similarity[u] = 0.0; continue; }
        double dot = 0.0;
        for (int r = 0; r < m->rated_len[uid]; ++r) {
            int movie = m->rated_movies[uid][r];
            size_t pos_target = (size_t)uid * n_movies + movie;
            size_t pos_u = (size_t)u * n_movies + movie;
            dot += m->norm_rating[pos_target] * m->norm_rating[pos_u];
        }
        similarity[u] = dot / denom;
        if (!isfinite(similarity[u])) similarity[u] = 0.0;
    }

    srand(1);
    const int k = MAX_CLUSTERS;
    select_initial_centroids(similarity, n_users, k, centroids);
    kmeans_1d(similarity, n_users, k, centroids, cluster);

    double max_centroid = -BIG_DOUBLE;
    int selected_cluster = 0;
    for (int c = 0; c < k; ++c) {
        if (centroids[c] > max_centroid && centroids[c] < 0.3) {
            max_centroid = centroids[c];
            selected_cluster = c;
        }
    }

    int n_similar = 0;
    for (int u = 0; u < n_users; ++u) {
        if (cluster[u] == selected_cluster) similar_users[n_similar++] = u;
    }

    int top_count = 0;
    for (int movie = 0; movie < n_movies; ++movie) {
        if (m->rating[(size_t)uid * n_movies + movie] != 0.0) continue;
        double sum1 = 0.0, sum2 = 0.0;
        int count = 0;
        for (int s = 0; s < n_similar; ++s) {
            int u = similar_users[s];
            double r = m->rating[(size_t)u * n_movies + movie];
            if (r == 0.0) continue;
            sum1 += similarity[u] * r;
            sum2 += similarity[u];
            count++;
        }
        if (count > 1 && sum2 != 0.0) {
            double pred = sum1 / sum2;
            insert_topk(top, &top_count, top_k, movie, pred);
        }
    }

    free(similarity);
    free(centroids);
    free(cluster);
    free(similar_users);
    return top_count;
}

static void print_recommendations(const Model *m, const Recommendation *top, int n) {
    for (int i = 0; i < n; ++i) {
        int movie = top[i].movie_id;
        printf("%2d. movie_id=%d  predicted=%.3f  %s  %s\n",
               i + 1, movie + 1, top[i].score, m->movie_names[movie], m->movie_genres[movie]);
    }
}

int main(int argc, char **argv) {
    const char *dataset_dir = (argc > 1) ? argv[1] : "Dataset";
    int users_to_test = (argc > 2) ? atoi(argv[2]) : 30;
    int top_k = (argc > 3) ? atoi(argv[3]) : 10;
    if (users_to_test <= 0) users_to_test = 30;
    if (top_k <= 0) top_k = 10;

    double load_time = 0.0;
    Model *m = model_load(dataset_dir, &load_time);
    if (users_to_test > m->num_users) users_to_test = m->num_users;

    Recommendation *top = (Recommendation *)calloc((size_t)top_k, sizeof(Recommendation));
    if (!top) die("calloc top");

    double total = 0.0, min_t = BIG_DOUBLE, max_t = 0.0;
    int successful = 0;
    for (int uid = 1; uid <= users_to_test; ++uid) {
        double t0 = now_seconds();
        int n = recommend_optimized(m, uid, top_k, top);
        double dt = now_seconds() - t0;
        if (n > 0) {
            total += dt;
            if (dt < min_t) min_t = dt;
            if (dt > max_t) max_t = dt;
            successful++;
        }
    }

    printf("Optimized recommender benchmark\n");
    printf("Users: %d, movies: %d, tested users: %d, successful: %d\n",
           m->num_users, m->num_movies, users_to_test, successful);
    printf("One-time load/precompute time: %.6f s\n", load_time);
    printf("Average recommendation time: %.6f s\n", successful ? total / successful : 0.0);
    printf("Min recommendation time: %.6f s\n", successful ? min_t : 0.0);
    printf("Max recommendation time: %.6f s\n", max_t);

    printf("\nSample top-%d recommendation for user 1:\n", top_k);
    int n = recommend_optimized(m, 1, top_k, top);
    print_recommendations(m, top, n);

    free(top);
    model_free(m);
    return 0;
}
