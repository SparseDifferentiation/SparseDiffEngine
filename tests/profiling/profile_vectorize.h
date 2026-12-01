#ifndef PROFILE_VECTORIZE_H
#define PROFILE_VECTORIZE_H

#include "Timer.h"
#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "problem.h"
#include "sparsediff_linalg/CSR_matrix.h"
#include "subexpr.h"
#include "vectorize.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Benchmarks of the re-vectorization pass (vectorize.h).
 *
 * Every case is built three ways: "unrolled", as the Python frontend emits a
 * user loop (scalar index nodes, (1,1) constants, left-deep chains of binary
 * adds); "rewritten", the unrolled tree after vectorize_expr; and "hand", the
 * vectorized expression the user should have written. For each variant we time
 * the sparsity-pattern creation (jacobian_init + wsum_hess_init) and one
 * evaluation (forward + eval_jacobian + eval_wsum_hess), and report the nnz of
 * the Jacobian and Hessian. "pass" is the time of vectorize_expr itself. The
 * unrolled variant is only evaluated up to PV_MAX_UNROLLED_N (its init is
 * quadratic in n); "ok" says whether the variant's value, Jacobian and Hessian
 * agree with the unrolled tree when that was evaluated, else with "hand". */

#define PV_MAX_UNROLLED_N 10000
#define PV_EVAL_ITERS 3

typedef expr *(*pv_builder)(int n, const double *data);

typedef struct
{
    const char *name;
    pv_builder unrolled;
    pv_builder hand;
    int max_n; /* skip sizes above this (unrolled node count explodes) */
} Pv_case;

/* ------------------------------------------------------------------------
   building blocks mirroring the Python frontend
   ------------------------------------------------------------------------ */
static expr *pv_idx(expr *x, int i)
{
    return new_index(x, 1, 1, &i, 1);
}

static expr *pv_cst(double v, int n_vars)
{
    return new_parameter(1, 1, PARAM_FIXED, n_vars, &v);
}

static expr *pv_chain(expr **terms, int n)
{
    expr *acc = terms[0];
    for (int i = 1; i < n; i++) acc = new_add(acc, terms[i]);
    return acc;
}

static expr *pv_range(expr *x, int lo, int hi)
{
    int n = hi - lo;
    int *idx = (int *) malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = lo + i;
    expr *r = new_index(x, n, 1, idx, n);
    free(idx);
    return r;
}

static int pv_isqrt(int n)
{
    int m = (int) sqrt((double) n);
    while (m * m > n) m--;
    return m;
}

/* ------------------------------------------------------------------------
   cases: unrolled | hand
   ------------------------------------------------------------------------ */

/* 1. sum_i cos(x_i) */
static expr *u_sum_cos(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++) t[i] = new_cos(pv_idx(x, i));
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_sum_cos(int n, const double *data)
{
    (void) data;
    return new_sum(new_cos(new_variable(n, 1, 0, n)), -1);
}

/* 2. sum_i a_i exp(x_i) */
static expr *u_weighted_exp(int n, const double *data)
{
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        t[i] = new_scalar_mult(pv_cst(data[i], n), new_exp(pv_idx(x, i)));
    }
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_weighted_exp(int n, const double *data)
{
    expr *x = new_variable(n, 1, 0, n);
    expr *a = new_parameter(n, 1, PARAM_FIXED, n, data);
    return new_sum(new_vector_mult(a, new_exp(x)), -1);
}

/* 3. sum_i (x_i - b_i)^2 */
static expr *u_least_squares(int n, const double *data)
{
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        t[i] = new_power(new_add(pv_idx(x, i), new_neg(pv_cst(data[i], n))), 2.0);
    }
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_least_squares(int n, const double *data)
{
    expr *x = new_variable(n, 1, 0, n);
    expr *b = new_parameter(n, 1, PARAM_FIXED, n, data);
    return new_sum(new_power(new_add(x, new_neg(b)), 2.0), -1);
}

/* 4. sum_i x_i y_i */
static expr *u_dot(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, 2 * n);
    expr *y = new_variable(n, 1, n, 2 * n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
        t[i] = new_elementwise_mult(pv_idx(x, i), pv_idx(y, i));
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_dot(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, 2 * n);
    expr *y = new_variable(n, 1, n, 2 * n);
    return new_sum(new_elementwise_mult(x, y), -1);
}

/* 5. chained Rosenbrock sum_i 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2 */
static expr *u_rosenbrock(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc((n - 1) * sizeof(expr *));
    for (int i = 0; i < n - 1; i++)
    {
        expr *inner =
            new_add(pv_idx(x, i + 1), new_neg(new_power(pv_idx(x, i), 2.0)));
        expr *a = new_scalar_mult(pv_cst(100.0, n), new_power(inner, 2.0));
        expr *b = new_power(new_add(pv_cst(1.0, n), new_neg(pv_idx(x, i))), 2.0);
        t[i] = new_add(a, b);
    }
    expr *r = pv_chain(t, n - 1);
    free(t);
    return r;
}
static expr *h_rosenbrock(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr *x0 = pv_range(x, 0, n - 1), *x1 = pv_range(x, 1, n);
    expr *inner = new_add(x1, new_neg(new_power(x0, 2.0)));
    expr *a = new_sum(new_scalar_mult(pv_cst(100.0, n), new_power(inner, 2.0)), -1);
    double *ones = (double *) malloc((n - 1) * sizeof(double));
    for (int i = 0; i < n - 1; i++) ones[i] = 1.0;
    expr *one = new_parameter(n - 1, 1, PARAM_FIXED, n, ones);
    free(ones);
    expr *b = new_sum(new_power(new_add(one, new_neg(x0)), 2.0), -1);
    return new_add(a, b);
}

/* 6. variance sum_i (x_i - s)^2 with the shared scalar s = sum_i x_i */
static expr *u_variance(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++) t[i] = pv_idx(x, i);
    expr *s = pv_chain(t, n);
    for (int i = 0; i < n; i++)
    {
        t[i] = new_power(new_add(pv_idx(x, i), new_neg(s)), 2.0);
    }
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_variance(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr *s = new_broadcast(new_sum(x, -1), n, 1);
    return new_sum(new_power(new_add(x, new_neg(s)), 2.0), -1);
}

/* 7. exp(sum_i exp(x_i)): a chain under a unary op */
static expr *u_exp_sum_exp(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++) t[i] = new_exp(pv_idx(x, i));
    expr *r = new_exp(pv_chain(t, n));
    free(t);
    return r;
}
static expr *h_exp_sum_exp(int n, const double *data)
{
    (void) data;
    return new_exp(new_sum(new_exp(new_variable(n, 1, 0, n)), -1));
}

/* 8. banded least squares sum_i (sum_{j in band_i} A_ij x_j - b_i)^2: inner-product
   loops over the PV_BAND nonzeros of each of the m = n/PV_STRIDE rows of a banded A
   (row i covers columns i*PV_STRIDE .. +PV_BAND-1). The pass turns the inner chains
   into one vector mult over a gather plus column sums of an (PV_BAND, m) block;
   the hand version uses a sparse left_matmul. */
#define PV_BAND 50
#define PV_STRIDE 25
static int pv_rows(int n)
{
    return (n - PV_BAND) / PV_STRIDE + 1;
}
static expr *u_normal_eq(int n, const double *data)
{
    int m = pv_rows(n);
    expr *x = new_variable(n, 1, 0, n);
    expr **outer = (expr **) malloc(m * sizeof(expr *));
    expr **inner = (expr **) malloc(PV_BAND * sizeof(expr *));
    for (int i = 0; i < m; i++)
    {
        for (int jj = 0; jj < PV_BAND; jj++)
        {
            double a = data[i * PV_BAND + jj];
            inner[jj] = new_scalar_mult(pv_cst(a, n), pv_idx(x, i * PV_STRIDE + jj));
        }
        expr *dot = new_add(pv_chain(inner, PV_BAND),
                            new_neg(pv_cst(data[m * PV_BAND + i], n)));
        outer[i] = new_power(dot, 2.0);
    }
    expr *r = pv_chain(outer, m);
    free(inner);
    free(outer);
    return r;
}
static expr *h_normal_eq(int n, const double *data)
{
    int m = pv_rows(n);
    expr *x = new_variable(n, 1, 0, n);
    CSR_matrix *A = new_CSR_matrix(m, n, m * PV_BAND);
    for (int i = 0; i < m; i++)
    {
        A->p[i] = i * PV_BAND;
        for (int jj = 0; jj < PV_BAND; jj++)
        {
            A->i[i * PV_BAND + jj] = i * PV_STRIDE + jj;
            A->x[i * PV_BAND + jj] = data[i * PV_BAND + jj];
        }
    }
    A->p[m] = m * PV_BAND;
    expr *Ax = new_left_matmul(NULL, x, A); /* clones A */
    free_CSR_matrix(A);
    expr *b = new_parameter(m, 1, PARAM_FIXED, n, data + m * PV_BAND);
    return new_sum(new_power(new_add(Ax, new_neg(b)), 2.0), -1);
}

/* 9. nested loops sum_i sum_j exp(x_i + y_j), x and y of length sqrt(n) */
static expr *u_double_exp(int n, const double *data)
{
    (void) data;
    int m = pv_isqrt(n);
    expr *x = new_variable(m, 1, 0, 2 * m);
    expr *y = new_variable(m, 1, m, 2 * m);
    expr **outer = (expr **) malloc(m * sizeof(expr *));
    expr **inner = (expr **) malloc(m * sizeof(expr *));
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < m; j++)
        {
            inner[j] = new_exp(new_add(pv_idx(x, i), pv_idx(y, j)));
        }
        outer[i] = pv_chain(inner, m);
    }
    expr *r = pv_chain(outer, m);
    free(inner);
    free(outer);
    return r;
}
static expr *h_double_exp(int n, const double *data)
{
    (void) data;
    int m = pv_isqrt(n);
    expr *x = new_variable(m, 1, 0, 2 * m);
    expr *y = new_variable(m, 1, m, 2 * m);
    expr *X = new_broadcast(x, m, m);                /* X[i,j] = x_i */
    expr *Y = new_broadcast(new_transpose(y), m, m); /* Y[i,j] = y_j */
    return new_sum(new_exp(new_add(X, Y)), -1);
}

/* 10. sum_i x_i logistic(x_i), two index nodes per term */
static expr *u_x_logistic(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        t[i] = new_elementwise_mult(pv_idx(x, i), new_logistic(pv_idx(x, i)));
    }
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_x_logistic(int n, const double *data)
{
    (void) data;
    expr *x = new_variable(n, 1, 0, n);
    return new_sum(new_elementwise_mult(x, new_logistic(x)), -1);
}

/* 11. sum_i cos(v_i) over n separate scalar variables (CVXPY style) */
static expr *u_scalar_vars(int n, const double *data)
{
    (void) data;
    expr **t = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++) t[i] = new_cos(new_variable(1, 1, i, n));
    expr *r = pv_chain(t, n);
    free(t);
    return r;
}
static expr *h_scalar_vars(int n, const double *data)
{
    (void) data;
    expr **vars = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++) vars[i] = new_variable(1, 1, i, n);
    expr *r = new_sum(new_cos(new_hstack(vars, n, n)), -1);
    free(vars);
    return r;
}

static const Pv_case pv_cases[] = {
    {"sum_cos", u_sum_cos, h_sum_cos, 100000},
    {"weighted_exp", u_weighted_exp, h_weighted_exp, 100000},
    {"least_squares", u_least_squares, h_least_squares, 100000},
    {"dot", u_dot, h_dot, 100000},
    {"rosenbrock", u_rosenbrock, h_rosenbrock, 100000},
    {"variance", u_variance, h_variance, 1000},          /* dense n x n Hessian */
    {"exp_sum_exp", u_exp_sum_exp, h_exp_sum_exp, 1000}, /* dense n x n Hessian */
    {"normal_eq", u_normal_eq, h_normal_eq, 100000},
    {"double_exp", u_double_exp, h_double_exp, 100000},
    {"x_logistic", u_x_logistic, h_x_logistic, 100000},
    {"scalar_vars", u_scalar_vars, h_scalar_vars, 100000},
};

/* ------------------------------------------------------------------------
   harness
   ------------------------------------------------------------------------ */
#define PV_TIC(t) clock_gettime(CLOCK_MONOTONIC, &(t).start)
#define PV_TOC(t) (clock_gettime(CLOCK_MONOTONIC, &(t).end), GET_ELAPSED_SECONDS(t))

typedef struct
{
    double t_init, t_eval;
    int nnz_j, nnz_h;
} Pv_result;

static Pv_result pv_measure(expr *r, const double *u)
{
    Pv_result res;
    Timer t;
    PV_TIC(t);
    jacobian_init(r);
    wsum_hess_init(r);
    res.t_init = PV_TOC(t);

    double *w = (double *) malloc(r->size * sizeof(double));
    for (int i = 0; i < r->size; i++) w[i] = 1.0;
    PV_TIC(t);
    for (int it = 0; it < PV_EVAL_ITERS; it++)
    {
        r->forward(r, u);
        eval_jacobian(r);
        eval_wsum_hess(r, w);
    }
    res.t_eval = PV_TOC(t) / PV_EVAL_ITERS;
    free(w);
    res.nnz_j = r->jacobian->nnz;
    res.nnz_h = r->wsum_hess->nnz;
    return res;
}

/* |A - B|_max <= tol, structure-agnostic (row scatter into a dense work row) */
static int pv_csr_allclose(CSR_matrix *A, CSR_matrix *B, double tol)
{
    if (A->m != B->m || A->n != B->n) return 0;
    double *row = (double *) calloc(A->n, sizeof(double));
    int ok = 1;
    for (int i = 0; i < A->m && ok; i++)
    {
        for (int kk = A->p[i]; kk < A->p[i + 1]; kk++) row[A->i[kk]] += A->x[kk];
        for (int kk = B->p[i]; kk < B->p[i + 1]; kk++) row[B->i[kk]] -= B->x[kk];
        for (int kk = A->p[i]; kk < A->p[i + 1]; kk++)
        {
            if (fabs(row[A->i[kk]]) > tol) ok = 0;
            row[A->i[kk]] = 0.0;
        }
        for (int kk = B->p[i]; kk < B->p[i + 1]; kk++)
        {
            if (fabs(row[B->i[kk]]) > tol) ok = 0;
            row[B->i[kk]] = 0.0;
        }
    }
    free(row);
    return ok;
}

/* value, Jacobian and Hessian of a and b agree (both evaluated at the same u) */
static int pv_agree(expr *a, expr *b)
{
    if (a->size != b->size) return 0;
    double scale = 1.0;
    for (int i = 0; i < a->size; i++) scale = fmax(scale, fabs(a->value[i]));
    for (int i = 0; i < a->size; i++)
    {
        if (fabs(a->value[i] - b->value[i]) > 1e-9 * scale) return 0;
    }
    return pv_csr_allclose(a->jacobian->to_csr(a->jacobian),
                           b->jacobian->to_csr(b->jacobian), 1e-7) &&
           pv_csr_allclose(a->wsum_hess->to_csr(a->wsum_hess),
                           b->wsum_hess->to_csr(b->wsum_hess), 1e-7);
}

static void pv_row(const char *name, int n, const char *variant, double t_pass,
                   const Pv_result *r, const char *ok)
{
    char pass[16] = "-";
    if (t_pass >= 0.0) snprintf(pass, sizeof(pass), "%9.4f", t_pass);
    if (r == NULL)
    {
        printf("%-14s %7d %-10s %9s %9s %9s %9s %9s %s\n", name, n, variant, pass,
               "-", "-", "-", "-", ok);
        fflush(stdout);
        return;
    }
    printf("%-14s %7d %-10s %9s %9.4f %9.4f %9d %9d %s\n", name, n, variant, pass,
           r->t_init, r->t_eval, r->nnz_j, r->nnz_h, ok);
    fflush(stdout);
}

static const char *pv_run_case(const Pv_case *c, int n, const double *data,
                               const double *u)
{
    bool eval_unrolled = n <= PV_MAX_UNROLLED_N;
    Timer t;

    /* the pass rewires shared nodes inside the tree it is given, so the
       unrolled baseline is a separate, pristine copy */
    expr *U0 = eval_unrolled ? c->unrolled(n, data) : NULL;
    expr *U = c->unrolled(n, data);
    PV_TIC(t);
    expr *V = vectorize_expr(U);
    double t_pass = PV_TOC(t);
    expr *H = c->hand(n, data);

    Pv_result ru, rv, rh;
    if (U0 != NULL)
    {
        ru = pv_measure(U0, u);
        pv_row(c->name, n, "unrolled", -1.0, &ru, "-");
    }
    else
    {
        pv_row(c->name, n, "unrolled", -1.0, NULL, "-");
    }
    rv = pv_measure(V, u);
    rh = pv_measure(H, u);
    int ok_v = U0 != NULL ? pv_agree(V, U0) : pv_agree(V, H);
    int ok_h = U0 != NULL ? pv_agree(H, U0) : 1;
    pv_row(c->name, n, "rewritten", t_pass, &rv, ok_v ? "yes" : "NO");
    pv_row(c->name, n, "hand", -1.0, &rh, U0 != NULL ? (ok_h ? "yes" : "NO") : "-");

    if (U0 != NULL) free_expr(U0);
    if (V != U) free_expr(U);
    free_expr(V);
    free_expr(H);
    mu_assert("rewritten tree disagrees", ok_v);
    mu_assert("hand tree disagrees", ok_h);
    return 0;
}

/* 11. constraints written as a loop: cos(x_i) - x_{i+1} == 0 for n-1 rows, through
   new_problem (which merges them) vs. the hand-written vector constraint. The
   unrolled baseline is not evaluated: new_problem always runs the pass. */
static const char *pv_run_constraints(int n, const double *u)
{
    Timer t;
    expr *x = new_variable(n, 1, 0, n);
    expr *obj = new_sum(new_exp(x), -1);
    expr_retain(obj);
    expr **cons = (expr **) malloc((n - 1) * sizeof(expr *));
    for (int i = 0; i < n - 1; i++)
    {
        cons[i] = new_add(new_cos(pv_idx(x, i)), new_neg(pv_idx(x, i + 1)));
    }
    PV_TIC(t);
    problem *prob = new_problem(obj, cons, n - 1, false);
    double t_pass = PV_TOC(t);
    free(cons);
    mu_assert("constraints merged", prob->n_constraints == 1);

    expr *hand = new_add(new_cos(pv_range(x, 0, n - 1)), new_neg(pv_range(x, 1, n)));
    expr *hand_cons[1] = {hand};
    problem *ref = new_problem(obj, hand_cons, 1, false);

    problem *probs[2] = {prob, ref};
    const char *names[2] = {"rewritten", "hand"};
    double *w = (double *) malloc((n - 1) * sizeof(double));
    for (int i = 0; i < n - 1; i++) w[i] = 1.0;
    Pv_result res[2];
    for (int k = 0; k < 2; k++)
    {
        PV_TIC(t);
        problem_init_derivatives(probs[k]);
        res[k].t_init = PV_TOC(t);
        PV_TIC(t);
        for (int it = 0; it < PV_EVAL_ITERS; it++)
        {
            problem_constraint_forward(probs[k], u);
            problem_jacobian(probs[k]);
            problem_hessian(probs[k], 1.0, w);
        }
        res[k].t_eval = PV_TOC(t) / PV_EVAL_ITERS;
        res[k].nnz_j = probs[k]->jacobian->nnz;
        res[k].nnz_h = probs[k]->lagrange_hessian->nnz;
    }
    int ok = pv_csr_allclose(prob->jacobian, ref->jacobian, 1e-7) &&
             pv_csr_allclose(prob->lagrange_hessian, ref->lagrange_hessian, 1e-7);
    for (int i = 0; i < n - 1 && ok; i++)
    {
        ok = fabs(prob->constraint_values[i] - ref->constraint_values[i]) < 1e-9;
    }
    pv_row("constraints", n, names[0], t_pass, &res[0], ok ? "yes" : "NO");
    pv_row("constraints", n, names[1], -1.0, &res[1], "-");
    free(w);
    free_problem(prob);
    free_problem(ref);
    free_expr(obj);
    mu_assert("merged constraints disagree with hand", ok);
    return 0;
}

const char *profile_vectorize(void)
{
    /* sizes: SP_PROFILE_N="1000,10000" overrides the default list */
    int sizes[8] = {1000, 10000, 100000};
    int n_sizes = 3;
    const char *env = getenv("SP_PROFILE_N");
    if (env != NULL)
    {
        n_sizes = 0;
        for (const char *p = env; *p && n_sizes < 8; p++)
        {
            if (p == env || p[-1] == ',') sizes[n_sizes++] = atoi(p);
        }
    }
    int n_cases = (int) (sizeof(pv_cases) / sizeof(pv_cases[0]));

    printf("\nvectorize: pass = vectorize_expr time, init = jacobian_init + "
           "wsum_hess_init,\n           eval = forward + eval_jacobian + "
           "eval_wsum_hess (avg of %d); times in seconds\n\n",
           PV_EVAL_ITERS);
    printf("%-14s %7s %-10s %9s %9s %9s %9s %9s %s\n", "case", "n", "variant",
           "pass", "init", "eval", "nnz(J)", "nnz(H)", "ok");

    for (int s = 0; s < n_sizes; s++)
    {
        int n = sizes[s];
        /* deterministic data: 32n values in [-0.5, 0.5], and a point u in
           [0.1, 0.9] (every atom used is defined there) */
        srand(42);
        size_t n_data = 32 * (size_t) n;
        double *data = (double *) malloc(n_data * sizeof(double));
        for (size_t i = 0; i < n_data; i++)
            data[i] = rand() / (double) RAND_MAX - 0.5;
        double *u = (double *) malloc(2 * (size_t) n * sizeof(double));
        for (int i = 0; i < 2 * n; i++) u[i] = 0.1 + 0.8 * fmod(0.618034 * i, 1.0);

        for (int c = 0; c < n_cases; c++)
        {
            if (n > pv_cases[c].max_n) continue;
            const char *err = pv_run_case(&pv_cases[c], n, data, u);
            if (err)
            {
                free(data);
                free(u);
                return err;
            }
        }
        const char *err = pv_run_constraints(n, u);
        free(data);
        free(u);
        if (err) return err;
        printf("\n");
    }
    return 0;
}

#endif /* PROFILE_VECTORIZE_H */
