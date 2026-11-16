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

/* Function pointer types */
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
/* Vectorizer hook (see vectorize.h): given k op-identical nodes of equal shape,
   return a node whose flat column-major value is the concatenation of the k
   values, or NULL if the nodes' attributes disagree (the caller then falls back
   to an hstack). A NULL slot means the atom cannot be stacked. */
typedef struct expr *(*stack_fn)(struct expr **nodes, int k);

/* Workspace for derivative computation */
typedef struct
{
    double *dwork;
    int *iwork;

    /* node->is_affine(node), computed once by jacobian_init (affinity is
       structural, and the recursive is_affine is too costly per eval). */
    bool is_affine_cached;

    /* True once eval_jacobian has run this parameter epoch; cleared by
       expr_set_needs_refresh. Only consulted for affine nodes, where it
       lets the eval_jacobian wrapper skip the values_version bump (same
       role the old jacobian_csc_filled latch played). */
    bool jacobian_evaluated;
    double *local_jac_diag; /* cached f'(g(x)) diagonal */
    matrix *hess_term1;     /* Jg^T D Jg workspace */
    matrix *hess_term2;     /* child wsum_hess workspace */
} Expr_Work;

/* Base expression node structure */
typedef struct expr
{
    // ------------------------------------------------------------------------
    //                         general quantities
    // ------------------------------------------------------------------------
    int d1, d2, size, n_vars, refcount, var_id;
    struct expr *left;
    struct expr *right;

    // ------------------------------------------------------------------------
    //                     oracle related quantities
    // ------------------------------------------------------------------------
    double *value;
    matrix *jacobian;
    matrix *wsum_hess;
    forward_fn forward;
    jacobian_init_fn jacobian_init_impl;
    wsum_hess_init_fn wsum_hess_init_impl;
    eval_jacobian_fn eval_jacobian_impl;
    wsum_hess_fn eval_wsum_hess_impl;

    // ------------------------------------------------------------------------
    //                      other things
    // ------------------------------------------------------------------------
    is_affine_fn is_affine;
    local_jacobian_fn local_jacobian;   /* used by elementwise univariate atoms*/
    local_wsum_hess_fn local_wsum_hess; /* used by elementwise univariate atoms*/
    free_type_data_fn free_type_data;   /* Cleanup for type-specific fields */
    /* Recursion hook for expr_set_needs_refresh, which on its own only
       descends left/right. Nodes that hold parameter-bearing subtrees
       elsewhere install this so the walk reaches them: the parameter leaf
       (reports itself), hstack (args[]) and the coefficient atoms
       scalar_mult, vector_mult, kron, convolve, left_matmul and quad_form
       (param_source). NULL everywhere else.

       Contract: the hook MUST return whether the nodes it reaches contain
       an updatable parameter (param_id >= 0). The walk ORs the result into
       has_params; a hook that returns false lets the subtree be memoized
       parameter-free and pruned from the second update on. */
    set_needs_refresh_children_fn set_needs_refresh_children;
    stack_fn stack; /* vectorizer hook; NULL for non-stackable atoms */
    /* Vectorizer per-node state (vectorize.c), valid only while vt_epoch equals
       the running pass's epoch; stale otherwise (fresh nodes have epoch 0). */
    struct expr *vt_repl; /* replacement of this node, NULL until rewritten */
    uint64_t vt_hash;     /* skeleton hash, 0 until computed */
    int vt_parents;       /* references from left/right/args of visited nodes */
    uint32_t vt_epoch;
    Expr_Work *work; /* derivative workspace */
    /* Does this subtree contain an updatable parameter? Starts true so
       nothing is pruned before the first walk; expr_set_needs_refresh
       refines and memoizes it from the left/right walk and the
       set_needs_refresh_children hook. */
    bool has_params;
    /* Set to true by problem_update_params() via expr_set_needs_refresh()
       on every node whose subtree contains an updatable parameter;
       parameter-free subtrees are skipped. Atoms that cache parameter data
       (e.g. left_matmul_dense) check this flag before their forward
       pass: if true, they refresh their cached matrices from
       param_source->value and clear the flag to false. */
    bool needs_parameter_refresh;

    // name of node just for debugging - should be removed later
    char name[32];

} expr;

void init_expr(expr *node, int d1, int d2, int n_vars, forward_fn forward,
               jacobian_init_fn jacobian_init, eval_jacobian_fn eval_jacobian,
               is_affine_fn is_affine, wsum_hess_init_fn wsum_hess_init,
               wsum_hess_fn eval_wsum_hess, free_type_data_fn free_type_data);

void free_expr(expr *node);

/* Guarded init: skips if already initialized (safe for DAGs
 * where a node may be visited through multiple parents). */
void jacobian_init(expr *node);
void wsum_hess_init(expr *node);

/* Eval wrappers: run the atom's eval_*_impl and bump the output matrix's
 * values_version so version-guarded caches (CSC mirrors, spd CSR views)
 * refresh. Always call these instead of the impl slots. */
void eval_jacobian(expr *node);
void eval_wsum_hess(expr *node, const double *w);

/* Mark the subtree dirty and report whether it contains an updatable
 * parameter. A subtree known to be parameter-free is skipped entirely: its
 * values and derivatives cannot have changed, so re-arming it would only
 * force a recompute of a result we already hold. */
bool expr_set_needs_refresh(expr *node);

/* Reference counting helpers */
void expr_retain(expr *node);

#endif /* EXPR_H */
