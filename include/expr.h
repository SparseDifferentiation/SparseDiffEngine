/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef EXPR_H
#define EXPR_H

#include "sparsediff_linalg/CSC_matrix.h"
#include "sparsediff_linalg/CSR_matrix.h"
#include "sparsediff_linalg/matrix.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define JAC_IDXS_NOT_SET -1
#define NOT_A_VARIABLE -1

struct expr;
typedef void (*forward_fn)(struct expr *node, const double *u);
typedef void (*jacobian_init_fn)(struct expr *node);
typedef void (*wsum_hess_init_fn)(struct expr *node);
typedef void (*eval_jacobian_fn)(struct expr *node);
typedef void (*wsum_hess_fn)(struct expr *node, const double *w);
typedef void (*local_jacobian_fn)(struct expr *node, double *out);
typedef void (*local_wsum_hess_fn)(struct expr *node, double *out, const double *w);
typedef bool (*is_affine_fn)(const struct expr *node);
typedef void (*free_type_data_fn)(struct expr *node);
typedef bool (*set_needs_refresh_children_fn)(struct expr *node);

/* AFFINITY_UNKNOWN must be 0 (the workspace is calloc'ed) */
typedef enum
{
    AFFINITY_UNKNOWN = 0,
    AFFINE,
    NON_AFFINE
} affinity;

/* Which atom a node is. Set by the atom's constructor; ATOM_UNKNOWN must be 0
   (nodes are calloc'ed). Constructors that differ only in an attribute share
   a kind (e.g. new_sum for every axis). */
typedef enum
{
    ATOM_UNKNOWN = 0,
    /* affine */
    ATOM_ADD,
    ATOM_BROADCAST,
    ATOM_CONVOLVE,
    ATOM_DIAG_VEC,
    ATOM_HSTACK,
    ATOM_INDEX,
    ATOM_KRON,
    ATOM_LEFT_MATMUL,
    ATOM_NEG,
    ATOM_PARAMETER,
    ATOM_PROMOTE,
    ATOM_RESHAPE,
    ATOM_SCALAR_MULT,
    ATOM_SUM,
    ATOM_TRACE,
    ATOM_TRANSPOSE,
    ATOM_VARIABLE,
    ATOM_VECTOR_MULT,
    /* elementwise */
    ATOM_ASINH,
    ATOM_ATAN,
    ATOM_ATANH,
    ATOM_COS,
    ATOM_ENTR,
    ATOM_EXP,
    ATOM_LOG,
    ATOM_LOGISTIC,
    ATOM_NORMAL_CDF,
    ATOM_POWER,
    ATOM_SIN,
    ATOM_SINH,
    ATOM_TAN,
    ATOM_TANH,
    ATOM_XEXP,
    /* bivariate */
    ATOM_ATAN2,
    ATOM_MATMUL,
    ATOM_MULTIPLY,
    ATOM_QUAD_OVER_LIN,
    ATOM_REL_ENTR,
    /* other */
    ATOM_PROD,
    ATOM_PROD_AXIS_ONE,
    ATOM_PROD_AXIS_ZERO,
    ATOM_QUAD_FORM
} atom_kind;

/* derivative workspace */
typedef struct
{
    double *dwork;
    int *iwork;

    affinity affine_state; /* memoized node->is_affine(node) */

    /* The Jacobian values are valid. Cleared by expr_set_needs_refresh and,
       for a non-affine node, by a new forward pass. */
    bool jacobian_evaluated;

    /* forward pass that last evaluated this node (see expr_forward) */
    uint64_t fwd_epoch;

    int hess_n_in;          /* number of wsum_hess_init calls (in-edges) */
    int hess_visits;        /* eval_wsum_hess calls so far in this pass */
    double *hess_w;         /* weights summed over them (iff hess_n_in > 1) */
    double *local_jac_diag; /* cached f'(g(x)) diagonal */
    matrix *hess_term1;     /* Jg^T D Jg workspace */
    matrix *hess_term2;     /* child wsum_hess workspace */
} Expr_Work;

typedef struct expr
{
    // ------------------------------------------------------------------------
    //                         general quantities
    // ------------------------------------------------------------------------
    int d1, d2, size, n_vars, refcount, var_id;
    atom_kind kind;
    struct expr *left;
    struct expr *right;

    // ------------------------------------------------------------------------
    //                     oracle related quantities
    // ------------------------------------------------------------------------
    double *value;
    matrix *jacobian;
    matrix *wsum_hess;
    forward_fn forward;      /* starts a forward pass */
    forward_fn forward_impl; /* the atom's rule; recurses with expr_forward */
    jacobian_init_fn jacobian_init_impl;
    wsum_hess_init_fn wsum_hess_init_impl;
    eval_jacobian_fn eval_jacobian_impl;
    wsum_hess_fn eval_wsum_hess_impl;

    // ------------------------------------------------------------------------
    //                      other things
    // ------------------------------------------------------------------------
    is_affine_fn is_affine;             /* memoizing wrapper */
    is_affine_fn is_affine_impl;        /* the atom's (recursive) rule */
    local_jacobian_fn local_jacobian;   /* elementwise univariate atoms */
    local_wsum_hess_fn local_wsum_hess; /* elementwise univariate atoms */
    free_type_data_fn free_type_data;   /* frees type-specific fields */

    /* For nodes with children outside left/right (see expr_set_needs_refresh).
       Must return whether those children contain an updatable parameter. */
    set_needs_refresh_children_fn set_needs_refresh_children;
    Expr_Work *work;
    bool has_params;              /* subtree has an updatable parameter */
    bool needs_parameter_refresh; /* cached parameter data is stale */

} expr;

void init_expr(expr *node, int d1, int d2, int n_vars, forward_fn forward,
               jacobian_init_fn jacobian_init, eval_jacobian_fn eval_jacobian,
               is_affine_fn is_affine, wsum_hess_init_fn wsum_hess_init,
               wsum_hess_fn eval_wsum_hess, free_type_data_fn free_type_data);

void free_expr(expr *node);

/* Forward pass on a DAG. node->forward(node, u) starts a pass and evaluates
 * the node. Atoms recurse into their children with expr_forward, which
 * evaluates a node at most once per pass. A new value invalidates a non-affine
 * node's Jacobian. */
void expr_forward(expr *node, const double *u);

/* Guarded init: the impl runs once per node, however many parents it has.
 *
 * Every wsum_hess_init(node) call counts as one in-edge of the node and must
 * be matched by exactly one eval_wsum_hess(node, w) call per Hessian pass
 * (an atom does this for each child; problem does it for its roots). */
void jacobian_init(expr *node);
void wsum_hess_init(expr *node);

/* Eval wrappers: run the atom's eval_*_impl and bump the output matrix's
 * values_version so version-guarded caches (CSC mirrors, spd CSR views)
 * refresh. Always call these instead of the impl slots.
 *
 * eval_jacobian skips a node whose Jacobian is still valid.
 *
 * eval_wsum_hess evaluates a node with several in-edges once per pass, at the
 * sum of their weights. An atom must therefore only add a child's Hessian to
 * its own, never rescale it (a scaling goes into the child's weights). */
void eval_jacobian(expr *node);
void eval_wsum_hess(expr *node, const double *w);

/* Mark the subtree dirty (needs_parameter_refresh) and report whether it
 * contains an updatable parameter. The walk descends left/right and calls the
 * set_needs_refresh_children hook for children held elsewhere. The answer is
 * memoized in has_params, which starts true; a subtree known to be
 * parameter-free is skipped from then on, so a hook that wrongly returns false
 * gets its subtree pruned from later updates. */
bool expr_set_needs_refresh(expr *node);

void expr_retain(expr *node);

#endif /* EXPR_H */
