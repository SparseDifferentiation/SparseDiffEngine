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
#include "graph.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "utils.h"
#include <stdbool.h>
#include <stddef.h>

typedef struct
{
    expr *node; /* the graph record holds one reference */
    uint64_t sig;
    uint64_t sources;
    int first_child; /* where its child ids start in Graph.child */
    bool inner_add;  /* an add that belongs to the chain of its only parent */
} Node_info;

struct Graph
{
    Node_info *nodes; /* 1-based, children first; nodes[n + 1] ends the child
                         ids of node n */
    int n;
    int *child;      /* the child ids of all nodes; 0 for an empty slot */
    int *root;       /* root[i] is the id of roots[i] */
    int *term;       /* the term ids of all sums, stored like child */
    int *first_term; /* by id: where its terms start in term, -1 if the
                        node does not start a sum */
    int *n_terms;    /* by id: the number of its terms */
    int n_roots;
};

/* The arrays of a graph that grow while its nodes are numbered. */
typedef struct
{
    Graph *graph;
    int cap_nodes;
    int n_child;
    int cap_child;
} Builder;

/* Returns v with room for element n. */
static void *reserve(void *v, int n, int *cap, size_t size)
{
    if (n < *cap)
    {
        return v;
    }
    *cap = 2 * n + 64;
    return sp_realloc(v, (size_t) *cap * size);
}
#define PUSH(v, n, cap, x)                                                          \
    ((v) = reserve(v, n, &(cap), sizeof *(v)), (v)[(n)++] = (x))

/* Gives node, whose children are numbered, the next id and its Node_info. The
   sig hashes the atom, the shape and the sigs of the children. The sources
   hash the sources of the children; for an index node they are the id of the
   array it reads from. */
static void record_node(Builder *b, expr *node)
{
    Graph *graph = b->graph;
    uint64_t sig = hash_combine(0x243F6A8885A308D3ull, (uint64_t) node->type);
    sig = hash_combine(hash_combine(sig, (uint64_t) node->d1), (uint64_t) node->d2);
    uint64_t sources = 0;
    int first_child = b->n_child;
    int n_children = n_child_slots(node);
    for (int i = 0; i < n_children; i++)
    {
        const expr *child = *child_slot(node, i);
        int child_id = child != NULL ? child->pass_id : 0;
        PUSH(graph->child, b->n_child, b->cap_child, child_id);
        if (child_id != 0)
        {
            sig = hash_combine(sig, graph->nodes[child_id].sig);
            sources = hash_combine(sources, graph->nodes[child_id].sources);
        }
    }
    if (node->type == ATOM_INDEX)
    {
        sources = (uint64_t) node->left->pass_id;
    }

    graph->nodes = (Node_info *) reserve(graph->nodes, graph->n + 1, &b->cap_nodes,
                                         sizeof(Node_info));
    node->pass_id = ++graph->n;
    Node_info *info = &graph->nodes[node->pass_id];
    info->node = node;
    info->sig = sig;
    info->sources = sources;
    info->first_child = first_child;
    info->inner_add = false;
    expr_retain(node);
}

/* Records the nodes under root that are not recorded yet, children first. The
   walk keeps its own stack, because a chain of adds can be 1e5 deep.
   node->pass_id says how far a node is:
       0    not seen
      -1    on the stack, waiting for its children
      > 0   recorded (its id)
   The last child slot is on top of the stack, so it is numbered first. */
static void number_nodes(Builder *b, expr *root)
{
    expr **stack = NULL;
    int n = 0;
    int cap = 0;
    PUSH(stack, n, cap, root);
    while (n > 0)
    {
        expr *node = stack[n - 1];
        if (node->pass_id == 0)
        {
            /* first visit: it stays on the stack, below its children */
            node->pass_id = -1;
            int n_children = n_child_slots(node);
            for (int i = 0; i < n_children; i++)
            {
                expr *child = *child_slot(node, i);
                if (child != NULL && child->pass_id == 0)
                {
                    PUSH(stack, n, cap, child);
                }
            }
            continue;
        }
        /* second visit: its children are recorded */
        n--;
        if (node->pass_id == -1)
        {
            record_node(b, node);
        }
        /* else two parents pushed it, and the first pop recorded it */
    }
    sp_free(stack);
}

/* Sets inner_add: a child of an add is an inner add if it is an add with one
   parent. A parent is counted per child slot and per place in the roots. */
static void mark_inner_adds(Graph *graph, int n_child)
{
    int *n_parents = (int *) sp_calloc((size_t) graph->n + 1, sizeof(int));
    for (int i = 0; i < n_child; i++)
    {
        n_parents[graph->child[i]]++;
    }
    for (int i = 0; i < graph->n_roots; i++)
    {
        n_parents[graph->root[i]]++;
    }
    for (int id = 1; id <= graph->n; id++)
    {
        if (graph->nodes[id].node->type != ATOM_ADD)
        {
            continue;
        }
        for (int i = 0; i < 2; i++)
        {
            int child_id = graph->child[graph->nodes[id].first_child + i];
            Node_info *child = &graph->nodes[child_id];
            child->inner_add =
                child->node->type == ATOM_ADD && n_parents[child_id] == 1;
        }
    }
    sp_free(n_parents);
}

/* Stores the terms of every sum: for an add that is not an inner add, the
   nodes below it that are not inner adds, from left to right. */
static void collect_terms(Graph *graph)
{
    graph->first_term = (int *) sp_malloc(((size_t) graph->n + 1) * sizeof(int));
    graph->n_terms = (int *) sp_malloc(((size_t) graph->n + 1) * sizeof(int));
    int *stack = NULL;
    int cap_stack = 0;
    int n_term = 0;
    int cap_term = 0;
    for (int id = 1; id <= graph->n; id++)
    {
        const Node_info *info = &graph->nodes[id];
        graph->first_term[id] = -1;
        graph->n_terms[id] = 0;
        if (info->node->type != ATOM_ADD || info->inner_add)
        {
            continue;
        }
        graph->first_term[id] = n_term;
        int n_stack = 0;
        PUSH(stack, n_stack, cap_stack, id);
        while (n_stack > 0)
        {
            int top = stack[--n_stack];
            if (top != id && !graph->nodes[top].inner_add)
            {
                PUSH(graph->term, n_term, cap_term, top);
                continue;
            }
            /* an add of the sum: the left child goes on top, so it is next */
            const int *children = graph->child + graph->nodes[top].first_child;
            PUSH(stack, n_stack, cap_stack, children[1]);
            PUSH(stack, n_stack, cap_stack, children[0]);
        }
        graph->n_terms[id] = n_term - graph->first_term[id];
    }
    sp_free(stack);
}

Graph *new_graph(expr **roots, int n_roots)
{
    Graph *graph = (Graph *) sp_calloc(1, sizeof(Graph));
    Builder b = {0};
    b.graph = graph;
    for (int i = 0; i < n_roots; i++)
    {
        number_nodes(&b, roots[i]);
    }
    graph->nodes = (Node_info *) reserve(graph->nodes, graph->n + 1, &b.cap_nodes,
                                         sizeof(Node_info));
    graph->nodes[graph->n + 1].first_child = b.n_child;

    graph->n_roots = n_roots;
    graph->root = (int *) sp_malloc((size_t) n_roots * sizeof(int));
    for (int i = 0; i < n_roots; i++)
    {
        graph->root[i] = roots[i]->pass_id;
    }
    mark_inner_adds(graph, b.n_child);
    collect_terms(graph);

    for (int id = 1; id <= graph->n; id++)
    {
        graph->nodes[id].node->pass_id = 0;
    }
    return graph;
}

void free_graph(Graph *graph)
{
    if (graph == NULL)
    {
        return;
    }
    /* parents first: a node is still held by the graph when its parent goes,
       so no call frees more than one node */
    for (int id = graph->n; id >= 1; id--)
    {
        free_expr(graph->nodes[id].node);
    }
    sp_free(graph->nodes);
    sp_free(graph->child);
    sp_free(graph->root);
    sp_free(graph->term);
    sp_free(graph->first_term);
    sp_free(graph->n_terms);
    sp_free(graph);
}

int graph_n_nodes(const Graph *graph)
{
    return graph->n;
}

expr *graph_node(const Graph *graph, int id)
{
    return graph->nodes[id].node;
}

int graph_root_id(const Graph *graph, int i)
{
    return graph->root[i];
}

uint64_t graph_sig(const Graph *graph, int id)
{
    return graph->nodes[id].sig;
}

uint64_t graph_sources(const Graph *graph, int id)
{
    return graph->nodes[id].sources;
}

const int *graph_child_ids(const Graph *graph, int id, int *n_children)
{
    const Node_info *info = &graph->nodes[id];
    *n_children = info[1].first_child - info->first_child;
    return graph->child + info->first_child;
}

const int *graph_sum_term_ids(const Graph *graph, int id, int *n_terms)
{
    *n_terms = graph->n_terms[id];
    if (graph->first_term[id] == -1)
    {
        return NULL;
    }
    return graph->term + graph->first_term[id];
}
