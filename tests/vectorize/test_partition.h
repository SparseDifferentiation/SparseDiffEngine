#ifndef TEST_PARTITION_H
#define TEST_PARTITION_H

#include "minunit.h"
#include "vectorize/partition.h"
#include <stdint.h>
#include <string.h>

/* The lists below are written for a minimum group size of 8
   (VECTORIZE_MIN_GROUP). */

/* Returns 1 if the partition has exactly the groups of the given sizes, with
   the given items: those of the first group, then those of the second, and so
   on. */
static int partition_is(const Partition *partition, const int *items,
                        const int *sizes, int n_groups)
{
    if (partition_n_groups(partition) != n_groups)
    {
        return 0;
    }
    for (int g = 0; g < n_groups; g++)
    {
        int n_items;
        const int *group = partition_group(partition, g, &n_items);
        if (n_items != sizes[g] ||
            memcmp(group, items, (size_t) n_items * sizeof(int)) != 0)
        {
            return 0;
        }
        items += n_items;
    }
    return 1;
}

const char *test_partition_fixed_order_empty(void)
{
    uint64_t key[1] = {7};
    Partition *partition = new_partition_fixed_order(key, 0);
    mu_assert("an empty list has no groups", partition_n_groups(partition) == 0);
    free_partition(partition);
    return 0;
}

const char *test_partition_fixed_order_short_run(void)
{
    uint64_t key[7] = {7, 7, 7, 7, 7, 7, 7};
    int items[7] = {0, 1, 2, 3, 4, 5, 6};
    int sizes[7] = {1, 1, 1, 1, 1, 1, 1};
    Partition *partition = new_partition_fixed_order(key, 7);
    mu_assert("7 equal neighbours stay apart",
              partition_is(partition, items, sizes, 7));
    free_partition(partition);
    return 0;
}

const char *test_partition_fixed_order_exact_run(void)
{
    uint64_t key[8] = {7, 7, 7, 7, 7, 7, 7, 7};
    int items[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int sizes[1] = {8};
    Partition *partition = new_partition_fixed_order(key, 8);
    mu_assert("8 equal neighbours form a group",
              partition_is(partition, items, sizes, 1));
    free_partition(partition);
    return 0;
}

/* Items with the same key that are not neighbours do not count together. */
const char *test_partition_fixed_order_broken_run(void)
{
    uint64_t key[9] = {7, 7, 7, 7, 7, 7, 7, 9, 7};
    int items[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    int sizes[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    Partition *partition = new_partition_fixed_order(key, 9);
    mu_assert("a run broken by another key stays apart",
              partition_is(partition, items, sizes, 9));
    free_partition(partition);
    return 0;
}

/* A single item, a run of 9, a run of 8 right after it, a single item. */
const char *test_partition_fixed_order_runs_and_singles(void)
{
    uint64_t key[19] = {3, 7, 7, 7, 7, 7, 7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5, 3};
    int items[19] = {0,  1,  2,  3,  4,  5,  6,  7,  8, 9,
                     10, 11, 12, 13, 14, 15, 16, 17, 18};
    int sizes[4] = {1, 9, 8, 1};
    Partition *partition = new_partition_fixed_order(key, 19);
    mu_assert("runs and single items in list order",
              partition_is(partition, items, sizes, 4));
    free_partition(partition);
    return 0;
}

const char *test_partition_free_order_empty(void)
{
    uint64_t key[1] = {7};
    uint64_t subkey[1] = {1};
    Partition *partition = new_partition_free_order(key, subkey, 0);
    mu_assert("an empty list has no groups", partition_n_groups(partition) == 0);
    free_partition(partition);
    return 0;
}

/* Fewer than 8 items of every key: 7 9 7 9 7 9 5 is the example of
   partition.h, which merges with a minimum of 3. */
const char *test_partition_free_order_all_single(void)
{
    uint64_t key[7] = {7, 9, 7, 9, 7, 9, 5};
    uint64_t subkey[7] = {1, 1, 1, 1, 1, 1, 1};
    int items[7] = {0, 1, 2, 3, 4, 5, 6};
    int sizes[7] = {1, 1, 1, 1, 1, 1, 1};
    Partition *partition = new_partition_free_order(key, subkey, 7);
    mu_assert("small groups stay apart, in list order",
              partition_is(partition, items, sizes, 7));
    free_partition(partition);
    return 0;
}

/* Two keys that alternate, 8 items each, and a single item at the end. */
const char *test_partition_free_order_interleaved_keys(void)
{
    uint64_t key[17] = {7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 7, 9, 5};
    uint64_t subkey[17] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int items[17] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 16};
    int sizes[3] = {8, 8, 1};
    Partition *partition = new_partition_free_order(key, subkey, 17);
    mu_assert("items with the same key form a group wherever they are",
              partition_is(partition, items, sizes, 3));
    free_partition(partition);
    return 0;
}

/* One key and two subkeys that alternate, 8 items each. */
const char *test_partition_free_order_subkeys_separate(void)
{
    uint64_t key[16] = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    uint64_t subkey[16] = {2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1};
    int items[16] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
    int sizes[2] = {8, 8};
    Partition *partition = new_partition_free_order(key, subkey, 16);
    mu_assert("large groups of one key and two subkeys are not pooled",
              partition_is(partition, items, sizes, 2));
    free_partition(partition);
    return 0;
}

/* One key and two subkeys with 4 items each: too few for a group of their own,
   enough together. */
const char *test_partition_free_order_pool(void)
{
    uint64_t key[8] = {7, 7, 7, 7, 7, 7, 7, 7};
    uint64_t subkey[8] = {2, 2, 1, 2, 1, 1, 2, 1};
    int items[8] = {2, 4, 5, 7, 0, 1, 3, 6};
    int sizes[1] = {8};
    Partition *partition = new_partition_free_order(key, subkey, 8);
    mu_assert("a pool is ordered by subkey, then by position",
              partition_is(partition, items, sizes, 1));
    free_partition(partition);
    return 0;
}

/* One key. The items at even places share a subkey; the 8 others have a subkey
   each, decreasing along the list. */
const char *test_partition_free_order_group_and_pool(void)
{
    uint64_t key[16] = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    uint64_t subkey[16] = {1, 28, 1, 27, 1, 26, 1, 25, 1, 24, 1, 23, 1, 22, 1, 21};
    int items[16] = {0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1};
    int sizes[2] = {8, 8};
    Partition *partition = new_partition_free_order(key, subkey, 16);
    mu_assert("a large group stays out of the pool of its key",
              partition_is(partition, items, sizes, 2));
    free_partition(partition);
    return 0;
}

/* The two items of key 7 are too few for a pool, so each stays at its own
   place (the old pass put them next to each other). */
const char *test_partition_free_order_left_over(void)
{
    uint64_t key[10] = {7, 5, 5, 5, 5, 5, 5, 5, 5, 7};
    uint64_t subkey[10] = {9, 1, 1, 1, 1, 1, 1, 1, 1, 3};
    int items[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    int sizes[3] = {1, 8, 1};
    Partition *partition = new_partition_free_order(key, subkey, 10);
    mu_assert("an item left alone is a group at its own place",
              partition_is(partition, items, sizes, 3));
    free_partition(partition);
    return 0;
}

/* The pool of key 7 contains item 0, which has its largest subkey and so comes
   last in it. The pool still comes before the group that starts at item 1. */
const char *test_partition_free_order_group_order(void)
{
    uint64_t key[16] = {7, 5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7};
    uint64_t subkey[16] = {9, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8};
    int items[16] = {9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8};
    int sizes[2] = {8, 8};
    Partition *partition = new_partition_free_order(key, subkey, 16);
    mu_assert("groups are ordered by their smallest item",
              partition_is(partition, items, sizes, 2));
    free_partition(partition);
    return 0;
}

#endif /* TEST_PARTITION_H */
