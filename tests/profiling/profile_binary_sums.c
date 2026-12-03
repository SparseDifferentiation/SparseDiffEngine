#include "Timer.h"
#include "issue47_models.h"
#include <math.h>
#include <stdio.h>

static int compare_samples(const void *a, const void *b)
{
    double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

int main(void)
{
    const char *names[] = {
        "square",     "residual",     "logistic",        "abs",
        "smooth",     "residual_abs", "residual_smooth", "intercept",
        "two_blocks", "logit",        "sparse"};
    enum
    {
        WARMUP = 5,
        SAMPLES = 21
    };
    puts("model,m,d,K,init_ms,j_kind,j_nnz,h_kind,gradient_ms,g_min_ms,g_max_ms,"
         "hessian_ms,h_min_ms,h_max_ms,value,gradient_sum,hessian_sum,"
         "gradient_norm2,hessian_norm2,focus_h_kind,h_nnz");
    for (int model = SUM47_SQUARE; model <= SUM47_SPARSE; model++)
    {
        int m = model == SUM47_LOGIT ? 1000 : 2000;
        int d = model == SUM47_LOGIT ? 20 : 400;
        int k = model == SUM47_LOGIT ? 20 : 1;
        double *u;
        expr *focus;
        expr *root = sum47_model(model, m, d, k, &focus, &u);
        Timer timer;
        clock_gettime(CLOCK_MONOTONIC, &timer.start);
        jacobian_init(root);
        wsum_hess_init(root);
        clock_gettime(CLOCK_MONOTONIC, &timer.end);
        double init_ms = GET_ELAPSED_SECONDS(timer) * 1000.0;
        double g[SAMPLES], h[SAMPLES], w = 1.0;
        for (int sample = -WARMUP; sample < SAMPLES; sample++)
        {
            clock_gettime(CLOCK_MONOTONIC, &timer.start);
            root->forward(root, u);
            eval_jacobian(root);
            clock_gettime(CLOCK_MONOTONIC, &timer.end);
            if (sample >= 0) g[sample] = GET_ELAPSED_SECONDS(timer) * 1000.0;

            clock_gettime(CLOCK_MONOTONIC, &timer.start);
            root->forward(root, u);
            eval_jacobian(root);
            eval_wsum_hess(root, &w);
            clock_gettime(CLOCK_MONOTONIC, &timer.end);
            if (sample >= 0) h[sample] = GET_ELAPSED_SECONDS(timer) * 1000.0;
        }
        double gs = 0.0, hs = 0.0, gn = 0.0, hn = 0.0;
        for (int i = 0; i < root->jacobian->nnz; i++)
        {
            double v = root->jacobian->x[i];
            gs += v;
            gn += v * v;
        }
        for (int i = 0; i < root->wsum_hess->nnz; i++)
        {
            double v = root->wsum_hess->x[i];
            hs += v;
            hn += v * v;
        }
        if (!isfinite(root->value[0]) || !isfinite(gs) || !isfinite(hs) ||
            !isfinite(gn) || !isfinite(hn))
        {
            fprintf(stderr, "Nonfinite benchmark result: %s\n", names[model]);
            return 1;
        }
        qsort(g, SAMPLES, sizeof(double), compare_samples);
        qsort(h, SAMPLES, sizeof(double), compare_samples);
        printf("%s,%d,%d,%d,%.6f,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
               "%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d\n",
               names[model], m, d, k, init_ms, focus->jacobian->kind,
               focus->jacobian->nnz, root->wsum_hess->kind, g[SAMPLES / 2], g[0],
               g[SAMPLES - 1], h[SAMPLES / 2], h[0], h[SAMPLES - 1], root->value[0],
               gs, hs, sqrt(gn), sqrt(hn),
               focus->wsum_hess ? (int) focus->wsum_hess->kind : -1,
               root->wsum_hess->nnz);
        fflush(stdout);
        free_expr(root);
        free(u);
    }
    return 0;
}
