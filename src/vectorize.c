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
#include "vectorize.h"
#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/elementwise_restricted_dom.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* One record per input expression, indexed by node->pass_id, children first.
   The pass retains these nodes and their replacements. */
typedef struct
{
    expr *node;
    expr *replacement;    /* the node's replacement (itself until it is rewritten) */
    uint64_t sig;         /* structure of the subtree: equal for isomorphic nodes */
    uint64_t sources;     /* the nodes that the subtree's index nodes read from */
    int n_parents;        /* references from other nodes' children, and from roots */
    bool in_parent_chain; /* an add that is part of its only parent's chain */
} Node_info;

/* [nodes[0], ..., nodes[k-1]] -> the expression built for that ordered group. */
typedef struct
{
    expr **nodes; /* copy of the pointers, not the expressions */
    int k;
    expr *concat; /* retained until the pass ends */
} Concat_memo;

typedef struct
{
    Node_info *info; /* input nodes, indexed by pass_id (1-based) */
    int n_info;
    size_t cap_info;
    Concat_memo *memo;
    int n_memo;
    size_t cap_memo;
    int depth;
} Pass;

/* room for element n of the array v */
static inline void *grow(void *v, size_t n, size_t *cap, size_t size)
{
    if (n < *cap)
    {
        return v;
    }
    *cap = 2 * n + 64;
    return sp_realloc(v, *cap * size);
}
#define PUSH(v, n, cap, x) ((v) = grow(v, n, &(cap), sizeof *(v)), (v)[(n)++] = (x))

/* Return the vector expression when a rule matches, or NULL to leave the group
   unmerged. The pass owns the result; its flat column-major entries are the
   concatenation of the inputs in order. */
static expr *vectorize_group(Pass *p, expr **nodes, int k);

static bool same_shape(const expr *a, const expr *b)
{
    return a->d1 == b->d1 && a->d2 == b->d2;
}

/* z, as a node of shape (d1, d2) */
static inline expr *as_shape(expr *z, int d1, int d2)
{
    return z->d1 == d1 && z->d2 == d2 ? z : new_reshape(z, d1, d2);
}

/* Batch one operand, provided all its blocks have the expected shape. */
static expr *batch_children(Pass *p, expr **nodes, int k, bool right,
                            const expr *shape)
{
    expr **children = (expr **) sp_malloc(k * sizeof(expr *));
    for (int j = 0; j < k; j++)
    {
        children[j] = right ? nodes[j]->right : nodes[j]->left;
        if (!same_shape(children[j], shape))
        {
            sp_free(children);
            return NULL;
        }
    }
    expr *z = vectorize_group(p, children, k);
    sp_free(children);
    return z;
}

/* A constant leaf: a parameter that is not updatable. */
static inline bool is_constant(const expr *node)
{
    return node->type == ATOM_PARAMETER &&
           ((const parameter_expr *) node)->param_id == PARAM_FIXED;
}

/* Broadcasting one constant must preserve every lane, including the sign of zero. */
static bool repeats_value(const double *values, int n, const double *value)
{
    for (int i = 0; i < n; i++)
    {
        if (memcmp(&values[i], value, sizeof(double)) != 0) return false;
    }
    return true;
}

static bool broadcasts_scalar(const expr *z, const expr *c)
{
    return z->type == ATOM_BROADCAST && c->size == 1 && z->left == c;
}

/* An atom over identical scalar operands can be computed once and repeated. */
static bool is_repeated_scalar(const expr *z, const expr *c)
{
    return broadcasts_scalar(z, c) ||
           (c->size == 1 && is_constant(z) && is_constant(c) &&
            repeats_value(z->value, z->size, c->value));
}

typedef expr *(*unary_constructor)(expr *child);
typedef expr *(*binary_constructor)(expr *left, expr *right);

static expr *batch_unary(Pass *p, expr **nodes, int k, unary_constructor build)
{
    expr *first = nodes[0];
    expr *child = batch_children(p, nodes, k, false, first);
    if (child == NULL) return NULL;
    if (broadcasts_scalar(child, first->left)) return new_broadcast(first, 1, k);
    return build(child);
}

static expr *batch_power(Pass *p, expr **nodes, int k)
{
    expr *first = nodes[0];
    double exponent = ((const power_expr *) first)->p;
    for (int j = 1; j < k; j++)
    {
        if (((const power_expr *) nodes[j])->p != exponent) return NULL;
    }
    expr *child = batch_children(p, nodes, k, false, first);
    if (child == NULL) return NULL;
    if (broadcasts_scalar(child, first->left)) return new_broadcast(first, 1, k);
    return new_power(child, exponent);
}

static expr *batch_binary(Pass *p, expr **nodes, int k, binary_constructor build)
{
    expr *first = nodes[0];
    expr *l = batch_children(p, nodes, k, false, first);
    if (l == NULL) return NULL;
    expr *r = batch_children(p, nodes, k, true, first);
    if (r == NULL) return NULL;
    if ((l->type == ATOM_BROADCAST || r->type == ATOM_BROADCAST) &&
        is_repeated_scalar(l, first->left) && is_repeated_scalar(r, first->right))
    {
        return new_broadcast(first, 1, k); /* constants alone stay one constant */
    }
    if (l->var_id == NOT_A_VARIABLE || r->var_id != NOT_A_VARIABLE)
    {
        l = as_shape(l, r->d1, r->d2); /* a bare variable keeps its shape */
    }
    else
    {
        r = as_shape(r, l->d1, l->d2);
    }
    return build(l, r);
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
    const int coverage_denominator = 8;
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
        int64_t entries = (int64_t) run * nodes[i]->size;
        bool covers_enough = entries * coverage_denominator >= nodes[i]->left->size;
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
        if (((sum_expr *) nodes[j])->axis != -1)
        {
            return NULL;
        }
    }
    expr *z = batch_children(p, nodes, k, false, first_child);
    return z == NULL ? NULL : new_sum(as_shape(z, first_child->size, k), 0);
}

/* Multiplications by constants: one, by the vector of the coefficients */
static expr *concat_const_mults(Pass *p, expr **nodes, int k)
{
    bool scalar = nodes[0]->type == ATOM_SCALAR_MULT;
    int n = nodes[0]->size;
    int param_size = scalar ? 1 : n;
    double *values = (double *) sp_malloc(k * n * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        const expr *param =
            scalar ? ((const scalar_mult_expr *) nodes[j])->param_source
                   : ((const vector_mult_expr *) nodes[j])->param_source;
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
    expr *z = batch_children(p, nodes, k, false, nodes[0]);
    if (z == NULL)
    {
        sp_free(values);
        return NULL;
    }
    if (broadcasts_scalar(z, nodes[0]->left) &&
        repeats_value(values, z->size, values))
    {
        sp_free(values);
        return new_broadcast(nodes[0], 1, k);
    }
    expr *coef = new_parameter(z->d1, z->d2, PARAM_FIXED, z->n_vars, values);
    sp_free(values);
    return new_vector_mult(coef, z);
}

static expr *vec_apply_rule(Pass *p, expr **nodes, int k)
{
    expr *first = nodes[0];
    /* Each matching input contributes one whole block to an int-sized result. */
    if (first->size == 0 || (int64_t) k * first->size > INT_MAX) return NULL;
    bool all_one_node = true;
    for (int j = 1; j < k; j++)
    {
        if (nodes[j]->type != first->type || !same_shape(nodes[j], first))
            return NULL;
        all_one_node = all_one_node && nodes[j] == first;
    }
    if (all_one_node)
    {
        /* Repeat the same flat block as k columns (also covers scalars). */
        return new_broadcast(as_shape(first, first->size, 1), first->size, k);
    }
    switch (first->type)
    {
        case ATOM_ADD:
            return batch_binary(p, nodes, k, new_add);
        case ATOM_MULTIPLY:
            return batch_binary(p, nodes, k, new_elementwise_mult);
        case ATOM_NEG:
            return batch_unary(p, nodes, k, new_neg);
        case ATOM_ASINH:
            return batch_unary(p, nodes, k, new_asinh);
        case ATOM_ATAN:
            return batch_unary(p, nodes, k, new_atan);
        case ATOM_ATANH:
            return batch_unary(p, nodes, k, new_atanh);
        case ATOM_COS:
            return batch_unary(p, nodes, k, new_cos);
        case ATOM_ENTR:
            return batch_unary(p, nodes, k, new_entr);
        case ATOM_EXP:
            return batch_unary(p, nodes, k, new_exp);
        case ATOM_LOG:
            return batch_unary(p, nodes, k, new_log);
        case ATOM_LOGISTIC:
            return batch_unary(p, nodes, k, new_logistic);
        case ATOM_NORMAL_CDF:
            return batch_unary(p, nodes, k, new_normal_cdf);
        case ATOM_POWER:
            return batch_power(p, nodes, k);
        case ATOM_SIN:
            return batch_unary(p, nodes, k, new_sin);
        case ATOM_SINH:
            return batch_unary(p, nodes, k, new_sinh);
        case ATOM_TAN:
            return batch_unary(p, nodes, k, new_tan);
        case ATOM_TANH:
            return batch_unary(p, nodes, k, new_tanh);
        case ATOM_XEXP:
            return batch_unary(p, nodes, k, new_xexp);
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

#define MAX_CONCAT_DEPTH 1000

/* Reuse successful rewrites so a shared input group stays shared in the result. */
static expr *vectorize_group(Pass *p, expr **nodes, int k)
{
    for (int i = p->n_memo - 1; i >= 0; i--)
    {
        const Concat_memo *memo = &p->memo[i];
        if (memo->k == k && memo->nodes[0] == nodes[0] &&
            memcmp(memo->nodes, nodes, k * sizeof(expr *)) == 0)
        {
            return memo->concat;
        }
    }
    if (p->depth >= MAX_CONCAT_DEPTH)
    {
        return NULL;
    }
    p->depth++;
    expr *z = vec_apply_rule(p, nodes, k);
    p->depth--;
    if (z != NULL)
    {
        Concat_memo memo = {(expr **) sp_malloc(k * sizeof(expr *)), k, z};
        memcpy(memo.nodes, nodes, k * sizeof(expr *));
        expr_retain(z);
        PUSH(p->memo, p->n_memo, p->cap_memo, memo);
    }
    return z;
}

/* ------------------------------------------------------------------------
   The pass
   ------------------------------------------------------------------------ */

/* The children the pass walks: an hstack's args, else left and right */
static int n_child_slots(const expr *node)
{
    return node->type == ATOM_HSTACK ? ((const hstack_expr *) node)->n_args : 2;
}

static expr **child_slot(expr *node, int i)
{
    if (node->type == ATOM_HSTACK)
    {
        return &((hstack_expr *) node)->args[i];
    }
    return i == 0 ? &node->left : &node->right;
}

static uint64_t hash_combine(uint64_t h, uint64_t x)
{
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    h ^= x;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

/* Give node (whose children are numbered) its number and its Node_info:

   sig        hash of the atom type, shape, power exponent (for ATOM_POWER)
              and children's signatures. Indices and constant values are omitted:
                  cos(x[3]), cos(x[7]), cos(y[2])    all equal
                  cos(x[3]), exp(x[3])               differ
                  x[3]^2, x[3]^3                     differ
              The signature only proposes a group; the rule checks the actual
              nodes before merging them.

   sources    hash of the arrays that the subtree's index nodes read from. It
              separates cos(x[i]) from cos(y[i]), which have the same sig, so
              that each loop becomes a group of its own.

   n_parents  how many children slots point at the node (counted here, on
              the children). An add with one parent is part of that parent's
              chain. */
static void record_node(Pass *p, expr *node)
{
    uint64_t sig = hash_combine(0x243F6A8885A308D3ull, (uint64_t) node->type);
    sig = hash_combine(hash_combine(sig, (uint64_t) node->d1), (uint64_t) node->d2);
    if (node->type == ATOM_POWER)
    {
        double exponent = ((const power_expr *) node)->p;
        uint64_t bits = 0;
        /* The rule compares exponents with ==, so +0.0 and -0.0 hash alike. */
        if (exponent != 0.0) memcpy(&bits, &exponent, sizeof(bits));
        sig = hash_combine(sig, bits);
    }
    uint64_t sources = 0;
    for (int i = 0, n_children = n_child_slots(node); i < n_children; i++)
    {
        expr *child = *child_slot(node, i);
        if (child == NULL)
        {
            continue;
        }
        Node_info *child_info = &p->info[child->pass_id];
        sig = hash_combine(sig, child_info->sig);
        sources = hash_combine(sources, child_info->sources);
        child_info->n_parents++;
    }
    if (node->type == ATOM_INDEX)
    {
        sources = (uint64_t) node->left->pass_id; /* the array it reads from */
    }
    Node_info info = {
        .node = node, .replacement = node, .sig = sig, .sources = sources};
    node->pass_id = ++p->n_info;
    p->info = (Node_info *) grow(p->info, node->pass_id, &p->cap_info, sizeof(info));
    p->info[node->pass_id] = info;
    expr_retain(node); /* the pass's reference, dropped when it ends */
}

/* Record the nodes under root that are not recorded yet, children first. This
   is a depth-first walk with its own stack in place of recursion, because a
   chain of adds can be 1e5 deep. node->pass_id says how far a node is:
       0    not seen
      -1    on the stack, waiting for its children
      > 0   recorded (its number) */
static void number_nodes(Pass *p, expr *root)
{
    expr **stack = NULL;
    int n = 0;
    size_t cap = 0;
    PUSH(stack, n, cap, root);
    while (n > 0)
    {
        expr *node = stack[n - 1];
        if (node->pass_id == 0)
        {
            /* first visit: leave it on the stack and put its children above */
            node->pass_id = -1;
            for (int i = 0, n_children = n_child_slots(node); i < n_children; i++)
            {
                expr *child = *child_slot(node, i);
                if (child != NULL && child->pass_id == 0)
                {
                    PUSH(stack, n, cap, child);
                }
            }
            continue;
        }
        /* second visit: everything above it is done, so its children are */
        n--;
        if (node->pass_id == -1)
        {
            record_node(p, node);
        }
        /* else it was pushed by two parents and recorded at the first pop */
    }
    sp_free(stack);
}

/* Merge large enough runs when a rule applies; keep the other nodes as given. */
static int vectorize_runs(Pass *p, expr **nodes, const uint64_t *group, int n)
{
    int n_out = 0;
    for (int start = 0, end; start < n; start = end)
    {
        /* [start, end): the run of nodes in the group of nodes[start] */
        end = start + 1;
        while (end < n && group[end] == group[start])
        {
            end++;
        }
        int k = end - start;
        expr *z = NULL;
        if (k >= VECTORIZE_MIN_GROUP)
        {
            z = vectorize_group(p, nodes + start, k);
        }
        if (z != NULL)
        {
            nodes[n_out++] = z;
            continue;
        }
        for (int i = start; i < end; i++)
        {
            nodes[n_out++] = nodes[i];
        }
    }
    return n_out;
}

typedef struct
{
    uint64_t key; /* structural signature until group_terms assigns a group ID */
    uint64_t sources;
    int pos;
    expr *node;
} Chain_term;

static int by_key_sources_pos(const void *pa, const void *pb)
{
    const Chain_term *a = (const Chain_term *) pa, *b = (const Chain_term *) pb;
    if (a->key != b->key)
    {
        return a->key < b->key ? -1 : 1;
    }
    if (a->sources != b->sources)
    {
        return a->sources < b->sources ? -1 : 1;
    }
    return a->pos - b->pos;
}

static bool is_zero_constant(const expr *node)
{
    if (!is_constant(node))
    {
        return false;
    }
    for (int i = 0; i < node->size; i++)
    {
        if (node->value[i] != 0.0)
        {
            return false;
        }
    }
    return true;
}

/* Transfer this parent edge's reference; the pass still holds the old node. */
static void redirect_to_replacement(const Pass *p, expr **slot)
{
    expr *old = *slot;
    if (old == NULL) return;
    expr *replacement = p->info[old->pass_id].replacement;
    if (replacement == old) return;
    expr_retain(replacement);
    *slot = replacement;
    free_expr(old);
}

/* The terms of the chain under head (its children that are not inner adds),
   in source order, each redirected to its replacement. Constant zeros are left
   out: they only matter if the chain is rewritten, and then they add nothing. */
static Chain_term *collect_chain_terms(Pass *p, expr *head, int *n_terms)
{
    expr ***stack = NULL;
    Chain_term *terms = NULL;
    int n_stack = 0, n = 0;
    size_t cap_stack = 0, cap = 0;
    PUSH(stack, n_stack, cap_stack, &head->right);
    PUSH(stack, n_stack, cap_stack, &head->left);
    while (n_stack > 0)
    {
        expr **slot = stack[--n_stack];
        Node_info info = p->info[(*slot)->pass_id];
        if (info.in_parent_chain)
        {
            PUSH(stack, n_stack, cap_stack, &(*slot)->right);
            PUSH(stack, n_stack, cap_stack, &(*slot)->left);
            continue;
        }
        redirect_to_replacement(p, slot);
        if (is_zero_constant(*slot))
        {
            continue; /* the `total = 0` a loop starts from */
        }
        terms = (Chain_term *) grow(terms, n, &cap, sizeof(Chain_term));
        terms[n].key = info.sig;
        terms[n].sources = info.sources;
        terms[n].pos = n;
        terms[n++].node = *slot;
    }
    sp_free(stack);
    *n_terms = n;
    return terms;
}

/* Sort the terms into groups and set each term's group: the terms of one
   signature that read the same arrays, if there are enough of them, and the
   signature's other terms together. A group is named by the position of its
   first term, which keeps the order of the sum independent of hash values. */
static void group_terms(Chain_term *terms, int n)
{
    qsort(terms, n, sizeof(Chain_term), by_key_sources_pos);
    for (int sig_start = 0, sig_end; sig_start < n; sig_start = sig_end)
    {
        /* [sig_start, sig_end): the terms of one signature */
        sig_end = sig_start + 1;
        while (sig_end < n && terms[sig_end].key == terms[sig_start].key)
        {
            sig_end++;
        }
        int rest_pos = n; /* first position among the small runs */
        for (int src_start = sig_start, src_end; src_start < sig_end;
             src_start = src_end)
        {
            /* [src_start, src_end): those of them that read the same arrays */
            src_end = src_start + 1;
            while (src_end < sig_end &&
                   terms[src_end].sources == terms[src_start].sources)
            {
                src_end++;
            }
            bool own_group = src_end - src_start >= VECTORIZE_MIN_GROUP;
            if (!own_group && terms[src_start].pos < rest_pos)
            {
                rest_pos = terms[src_start].pos;
            }
            for (int i = src_start; i < src_end; i++)
            {
                terms[i].key =
                    own_group ? (uint64_t) terms[src_start].pos : (uint64_t) n;
            }
        }
        for (int i = sig_start; i < sig_end; i++)
        {
            if (terms[i].key == (uint64_t) n)
            {
                terms[i].key = (uint64_t) rest_pos;
            }
        }
    }
    qsort(terms, n, sizeof(Chain_term), by_key_sources_pos);
}

/* A chain of adds: every large enough group of isomorphic terms becomes the
   sum of its concatenation. Returns head when there is no such group. */
static expr *rewrite_chain(Pass *p, expr *head)
{
    int n;
    Chain_term *terms = collect_chain_terms(p, head, &n);
    if (n < VECTORIZE_MIN_GROUP)
    {
        sp_free(terms);
        return head;
    }
    group_terms(terms, n);
    expr **nodes = (expr **) sp_malloc(n * sizeof(expr *));
    uint64_t *group = (uint64_t *) sp_malloc(n * sizeof(uint64_t));
    for (int i = 0; i < n; i++)
    {
        nodes[i] = terms[i].node;
        group[i] = terms[i].key;
    }
    sp_free(terms);
    int n_out = vectorize_runs(p, nodes, group, n);
    sp_free(group);
    if (n_out == n)
    {
        sp_free(nodes);
        return head;
    }
    expr *sum = NULL;
    for (int i = 0; i < n_out; i++)
    {
        /* a term has the chain's size; a concatenation of k terms has k times that
         */
        expr *z = nodes[i];
        int k = z->size / head->size;
        if (k > 1 && head->size == 1)
        {
            z = new_sum(z, -1);
        }
        else if (k > 1)
        {
            /* the sum of the blocks, as a node of the blocks' shape */
            z = new_sum(as_shape(z, head->size, k), 1);
            z = as_shape(z, head->d1, head->d2);
        }
        sum = i > 0 ? new_add(sum, z) : z;
    }
    sp_free(nodes);
    return sum;
}

/* hstack: merge the runs of isomorphic args */
static expr *rewrite_hstack(Pass *p, expr *node)
{
    hstack_expr *hs = (hstack_expr *) node;
    int n = hs->n_args;
    uint64_t *sig = (uint64_t *) sp_malloc(n * sizeof(uint64_t));
    expr **pieces = (expr **) sp_malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        sig[i] = p->info[hs->args[i]->pass_id].sig;
        redirect_to_replacement(p, &hs->args[i]);
        pieces[i] = hs->args[i];
    }
    int n_out = vectorize_runs(p, pieces, sig, n);
    for (int i = 0; i < n_out && n_out < n; i++)
    {
        pieces[i] = as_shape(pieces[i], node->d1, pieces[i]->size / node->d1);
    }
    expr *replacement = node;
    if (n_out == 1)
    {
        replacement = pieces[0];
    }
    else if (n_out < n)
    {
        replacement = new_hstack(pieces, n_out, node->n_vars);
    }
    sp_free(pieces);
    sp_free(sig);
    return replacement;
}

int vectorize_exprs(expr **roots, int n_roots, int n_separate)
{
    Pass p = {0};
    for (int i = 0; i < n_roots; i++)
    {
        number_nodes(&p, roots[i]);
    }
    for (int i = 0; i < n_roots; i++)
    {
        p.info[roots[i]->pass_id].n_parents++;
    }
    /* an add whose only parent is an add belongs to that parent's chain; a
       shared add starts its own chain */
    for (int i = 1; i <= p.n_info; i++)
    {
        expr *node = p.info[i].node;
        if (node->type == ATOM_ADD)
        {
            Node_info *left = &p.info[node->left->pass_id];
            Node_info *right = &p.info[node->right->pass_id];
            left->in_parent_chain =
                left->node->type == ATOM_ADD && left->n_parents == 1;
            right->in_parent_chain =
                right->node->type == ATOM_ADD && right->n_parents == 1;
        }
    }

    /* children first: a node's children are final when it is rewritten */
    for (int i = 1; i <= p.n_info; i++)
    {
        Node_info *info = &p.info[i];
        expr *node = info->node;
        if (info->in_parent_chain)
        {
            continue; /* rewritten with its chain's head */
        }
        if (node->type == ATOM_ADD)
        {
            info->replacement = rewrite_chain(&p, node);
        }
        else if (node->type == ATOM_HSTACK)
        {
            info->replacement = rewrite_hstack(&p, node);
        }
        else
        {
            redirect_to_replacement(&p, &node->left);
            redirect_to_replacement(&p, &node->right);
        }
        if (info->replacement != node)
        {
            expr_retain(info->replacement);
        }
    }

    /* the roots; those after the first n_separate are a concatenation */
    uint64_t *sig =
        (uint64_t *) sp_malloc(((size_t) n_roots + 1) * sizeof(uint64_t));
    for (int i = 0; i < n_roots; i++)
    {
        sig[i] = p.info[roots[i]->pass_id].sig;
        roots[i] = p.info[roots[i]->pass_id].replacement;
    }
    int n_out = n_separate + vectorize_runs(&p, roots + n_separate, sig + n_separate,
                                            n_roots - n_separate);
    sp_free(sig);

    /* the caller's references to the new roots; then the pass drops its own,
       which frees what was replaced and what it built and did not use */
    for (int i = 0; i < n_out; i++)
    {
        expr_retain(roots[i]);
    }
    for (int i = 0; i < p.n_memo; i++)
    {
        free_expr(p.memo[i].concat);
        sp_free(p.memo[i].nodes);
    }
    for (int i = 1; i <= p.n_info; i++)
    {
        expr *node = p.info[i].node;
        node->pass_id = 0;
        if (p.info[i].replacement != node)
        {
            free_expr(p.info[i].replacement);
        }
        free_expr(node);
    }
    sp_free(p.memo);
    sp_free(p.info);
    return n_out;
}

expr *vectorize_expr(expr *root)
{
    vectorize_exprs(&root, 1, 1);
    return root;
}
