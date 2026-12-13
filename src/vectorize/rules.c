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
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include "vectorize.h"
#include "vectorize_internal.h"
#include <stdlib.h>
#include <string.h>

/* vec_apply_rule selects a rule for building one vector expression from a
   group of nodes. Add rules for new atom types here. */

static bool same_atom_and_shape(const expr *a, const expr *b)
{
    if (a->type != b->type || a->d1 != b->d1 || a->d2 != b->d2)
    {
        return false;
    }
    /* two powers are the same atom only with the same exponent */
    return a->type != ATOM_POWER ||
           ((const power_expr *) a)->p == ((const power_expr *) b)->p;
}

static bool same_shape(const expr *a, const expr *b)
{
    return a->d1 == b->d1 && a->d2 == b->d2;
}
/* Is z, a concatenation whose first node is c, the same scalar k times? An atom over
   such operands is computed once and repeated (loop invariants). */
static bool is_repeated_scalar(const expr *z, const expr *c)
{
    if (c->size != 1) return false;
    if (z->type == ATOM_BROADCAST)
    {
        return z->left == c;
    }
    if (!is_constant(z) || !is_constant(c))
    {
        return false;
    }
    for (int i = 0; i < z->size; i++)
    {
        if (z->value[i] != c->value[0])
        {
            return false;
        }
    }
    return true;
}

/* concatenation of the nodes' left children, or of their right children */
static expr *concat_children(Pass *p, expr **nodes, int k, bool right)
{
    expr **children = (expr **) sp_malloc(k * sizeof(expr *));
    for (int j = 0; j < k; j++)
    {
        children[j] = right ? nodes[j]->right : nodes[j]->left;
    }
    expr *z = vectorize_group(p, children, k);
    sp_free(children);
    return z;
}

/* A new node of f's atom, with f's attributes, over other children; right is
   NULL for a unary atom. vec_apply_rule selects the supported types. */
static expr *rebuild(const expr *f, expr *left, expr *right)
{
    switch (f->type)
    {
        case ATOM_ADD:
            return new_add(left, right);
        case ATOM_MULTIPLY:
            return new_elementwise_mult(left, right);
        case ATOM_NEG:
            return new_neg(left);
        case ATOM_POWER:
            return new_power(left, ((const power_expr *) f)->p);
        default:
            break;
    }
    /* a univariate atom without attributes is its type and its three
       functions */
    expr *copy = new_elementwise(left);
    copy->type = f->type;
    copy->forward_impl = f->forward_impl;
    copy->local_jacobian = f->local_jacobian;
    copy->local_wsum_hess = f->local_wsum_hess;
    return copy;
}

/* The generic rule: concat_j f(l_j, r_j) = f(concat_j l_j, concat_j r_j) */
static expr *concat_elementwise(Pass *p, expr **nodes, int k)
{
    expr *first = nodes[0];
    bool binary = first->right != NULL;
    for (int j = 0; j < k; j++)
    {
        /* the children must have the node's shape (no broadcasting) */
        if (!same_shape(nodes[j]->left, first) ||
            (binary && !same_shape(nodes[j]->right, first)))
        {
            return NULL;
        }
    }
    expr *l = concat_children(p, nodes, k, false);
    if (l == NULL) return NULL;
    expr *r = NULL;
    if (binary)
    {
        r = concat_children(p, nodes, k, true);
        if (r == NULL) return NULL;
    }
    if (is_repeated_scalar(l, first->left) &&
        (!binary || is_repeated_scalar(r, first->right)) &&
        (l->type == ATOM_BROADCAST || (binary && r->type == ATOM_BROADCAST)))
    {
        return new_broadcast(first, 1, k); /* constants alone stay one constant */
    }
    if (binary && (l->var_id == NOT_A_VARIABLE || r->var_id != NOT_A_VARIABLE))
    {
        l = as_shape(l, r->d1, r->d2); /* a bare variable keeps its shape */
    }
    else if (binary)
    {
        r = as_shape(r, l->d1, l->d2);
    }
    return rebuild(first, l, r);
}

/* Entries of one node: a single gather, or the node itself */
static expr *gather(expr **nodes, int k)
{
    if (k == 1)
    {
        return nodes[0];
    }
    expr *src = nodes[0]->left;
    int n = nodes[0]->size, total = k * n;
    int *idx = (int *) sp_malloc(total * sizeof(int));
    bool identity = total == src->size;
    for (int j = 0; j < k; j++)
    {
        memcpy(idx + j * n, ((index_expr *) nodes[j])->indices, n * sizeof(int));
    }
    for (int i = 0; i < total && identity; i++)
    {
        identity = idx[i] == i;
    }
    expr *z = src;
    if (!identity)
    {
        z = new_index(src, nodes[0]->d1, k * nodes[0]->d2, idx, total);
    }
    sp_free(idx);
    return z;
}

/* Entries of several nodes: one gather for each run of entries of one node.
   A gather costs time in the size of the node it reads, so a partial run must
   cover an eighth of that node. */
static expr *concat_index(expr **nodes, int k)
{
    expr **pieces = (expr **) sp_malloc(k * sizeof(expr *));
    int n_pieces = 0;
    for (int i = 0, j; i < k; i = j)
    {
        /* [i, j): the run of nodes that read the same node as nodes[i] */
        j = i + 1;
        while (j < k && nodes[j]->left == nodes[i]->left)
        {
            j++;
        }
        int run = j - i;
        bool covers_enough = 8 * run * nodes[i]->size >= nodes[i]->left->size;
        if (run == k || covers_enough)
        {
            pieces[n_pieces++] = gather(nodes + i, run);
        }
        else
        {
            for (int t = i; t < j; t++)
            {
                pieces[n_pieces++] = nodes[t];
            }
        }
    }
    expr *z = NULL;
    if (n_pieces == 1)
    {
        z = pieces[0];
    }
    else if (n_pieces < k)
    {
        for (int i = 0; i < n_pieces; i++)
        {
            pieces[i] =
                as_shape(pieces[i], nodes[0]->d1, pieces[i]->size / nodes[0]->d1);
        }
        z = new_hstack(pieces, n_pieces, nodes[0]->n_vars);
    }
    sp_free(pieces);
    return z;
}

/* Constants: one constant. Updatable parameters are not merged. */
static expr *concat_constants(expr **nodes, int k)
{
    int n = nodes[0]->size;
    for (int j = 0; j < k; j++)
    {
        if (!is_constant(nodes[j]))
        {
            return NULL;
        }
    }
    double *values = (double *) sp_malloc(k * n * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        memcpy(values + j * n, nodes[j]->value, n * sizeof(double));
    }
    expr *z = new_parameter(nodes[0]->d1, k * nodes[0]->d2, PARAM_FIXED,
                            nodes[0]->n_vars, values);
    sp_free(values);
    return z;
}

/* Full sums: the column sums of the children laid out as (child size, k) */
static expr *concat_sums(Pass *p, expr **nodes, int k)
{
    expr *first_child = nodes[0]->left;
    for (int j = 0; j < k; j++)
    {
        if (((sum_expr *) nodes[j])->axis != -1 ||
            !same_shape(nodes[j]->left, first_child))
        {
            return NULL;
        }
    }
    expr *z = concat_children(p, nodes, k, false);
    return z == NULL ? NULL : new_sum(as_shape(z, first_child->size, k), 0);
}

/* Multiplications by constants: one, by the vector of the coefficients */
static expr *concat_const_mults(Pass *p, expr **nodes, int k)
{
    bool scalar = nodes[0]->type == ATOM_SCALAR_MULT;
    int n = nodes[0]->size;
    int param_size = n;
    if (scalar)
    {
        param_size = 1;
    }
    double *values = (double *) sp_malloc(k * n * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        /* scalar_mult and vector_mult have the same layout */
        expr *param = ((scalar_mult_expr *) nodes[j])->param_source;
        if (!is_constant(param) || param->size != param_size)
        {
            sp_free(values);
            return NULL;
        }
        if (scalar)
        {
            for (int i = 0; i < n; i++)
            {
                values[j * n + i] = param->value[0];
            }
        }
        else
        {
            memcpy(values + j * n, param->value, n * sizeof(double));
        }
    }
    expr *z = concat_children(p, nodes, k, false);
    if (z == NULL)
    {
        sp_free(values);
        return NULL;
    }
    expr *coef = new_parameter(z->d1, z->d2, PARAM_FIXED, z->n_vars, values);
    sp_free(values);
    if (z->type == ATOM_BROADCAST && is_repeated_scalar(z, nodes[0]->left) &&
        is_repeated_scalar(coef, ((scalar_mult_expr *) nodes[0])->param_source))
    {
        free_expr(coef);
        return new_broadcast(nodes[0], 1, k);
    }
    return new_vector_mult(coef, z);
}

expr *vec_apply_rule(Pass *p, expr **nodes, int k)
{
    expr *first = nodes[0];
    bool all_one_node = true, all_same_atom = true;
    for (int j = 1; j < k; j++)
    {
        all_one_node = all_one_node && nodes[j] == first;
        all_same_atom = all_same_atom && same_atom_and_shape(nodes[j], first);
    }
    if (all_one_node)
    {
        /* Repeat the same flat block as k columns (also covers scalars). */
        return new_broadcast(as_shape(first, first->size, 1), first->size, k);
    }
    if (!all_same_atom)
    {
        return NULL;
    }
    switch (first->type)
    {
        case ATOM_ADD:
        case ATOM_MULTIPLY:
        case ATOM_NEG:
        case ATOM_ASINH:
        case ATOM_ATAN:
        case ATOM_ATANH:
        case ATOM_COS:
        case ATOM_ENTR:
        case ATOM_EXP:
        case ATOM_LOG:
        case ATOM_LOGISTIC:
        case ATOM_NORMAL_CDF:
        case ATOM_POWER:
        case ATOM_SIN:
        case ATOM_SINH:
        case ATOM_TAN:
        case ATOM_TANH:
        case ATOM_XEXP:
            return concat_elementwise(p, nodes, k);
        case ATOM_INDEX:
            return concat_index(nodes, k);
        case ATOM_PARAMETER:
            return concat_constants(nodes, k);
        case ATOM_SUM:
            return concat_sums(p, nodes, k);
        case ATOM_SCALAR_MULT:
        case ATOM_VECTOR_MULT:
            return concat_const_mults(p, nodes, k);
        default:
            return NULL;
    }
}
