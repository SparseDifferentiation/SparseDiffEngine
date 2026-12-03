#ifndef ISSUE47_MODELS_H
#define ISSUE47_MODELS_H

#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include <stdlib.h>

enum
{
    SUM47_SQUARE,
    SUM47_RESIDUAL,
    SUM47_LOGISTIC,
    SUM47_ABS,
    SUM47_SMOOTH,
    SUM47_RESIDUAL_ABS,
    SUM47_RESIDUAL_SMOOTH,
    SUM47_INTERCEPT,
    SUM47_TWO_BLOCKS,
    SUM47_LOGIT,
    SUM47_SPARSE
};

static expr *sum47_model(int model, int m, int d, int classes, expr **focus,
                         double **inputs)
{
    int nv = model == SUM47_LOGIT        ? d * classes
             : model == SUM47_INTERCEPT  ? d + 1
             : model == SUM47_TWO_BLOCKS ? 2 * d
                                         : d;
    double *a = (double *) malloc((size_t) m * d * sizeof(double));
    *inputs = (double *) malloc((size_t) nv * sizeof(double));
    for (int j = 0; j < nv; j++) (*inputs)[j] = 0.1 + (j % 7) * 0.01;
    for (int j = 0; j < m * d; j++) a[j] = 0.02 + (j % 17) * 0.002;
    expr *x = new_variable(d, model == SUM47_LOGIT ? classes : 1, 0, nv);
    expr *z;
    if (model == SUM47_SPARSE)
    {
        CSR_matrix *s = new_CSR_matrix(m, d, m);
        for (int i = 0; i < m; i++)
        {
            s->p[i] = i;
            s->i[i] = i % d;
            s->x[i] = 0.5;
        }
        s->p[m] = m;
        z = new_left_matmul(NULL, x, s);
        free_CSR_matrix(s);
    }
    else
    {
        z = new_left_matmul_dense(NULL, x, m, d, a);
    }
    if (model == SUM47_LOGIT)
    {
        expr *e = new_exp(z);
        expr *inv = new_power(new_reshape(new_sum(e, 1), m, 1), -1.0);
        z = new_elementwise_mult(e, new_broadcast(inv, m, classes));
        *focus = z;
        double *y = (double *) calloc((size_t) m * classes, sizeof(double));
        for (int i = 0; i < m; i++) y[(i % classes) * m + i] = 1.0;
        z = new_add(z, new_neg(new_parameter(m, classes, -1, nv, y)));
        free(y);
    }
    else
    {
        if (model == SUM47_INTERCEPT)
            z = new_add(z, new_promote(new_variable(1, 1, d, nv), m, 1));
        else if (model == SUM47_TWO_BLOCKS)
            z = new_add(
                z, new_left_matmul_dense(NULL, new_variable(d, 1, d, nv), m, d, a));
        else if (model == SUM47_RESIDUAL || model == SUM47_LOGISTIC ||
                 model == SUM47_RESIDUAL_ABS || model == SUM47_RESIDUAL_SMOOTH ||
                 model == SUM47_SPARSE)
        {
            double b = -0.01;
            z = new_add(z, new_promote(new_parameter(1, 1, -1, nv, &b), m, 1));
        }
        *focus = z;
    }
    free(a);
    if (model == SUM47_LOGISTIC)
        z = new_logistic(z);
    else
    {
        z = new_power(z, 2.0);
        if (model == SUM47_SMOOTH || model == SUM47_RESIDUAL_SMOOTH)
        {
            double one = 1.0;
            z = new_add(z, new_promote(new_parameter(1, 1, -1, nv, &one), m, 1));
        }
        if (model == SUM47_ABS || model == SUM47_SMOOTH ||
            model == SUM47_RESIDUAL_ABS || model == SUM47_RESIDUAL_SMOOTH)
            z = new_power(z, 0.5);
    }
    return new_sum(z, -1);
}

#endif
