/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>
extern "C" {
#include <ucs/arch/atomic.h>
#include <ucs/sys/math.h>
#include <ucs/stats/stats.h>
#include <ucs/memory/rcache.h>
#include <ucs/memory/rcache.inl>
#include <ucs/memory/rcache_int.h>
#include <ucs/sys/sys.h>
#include <ucm/api/ucm.h>
}
#include <set>

static ucs_rcache_params_t
get_default_rcache_params(void *context, const ucs_rcache_ops_t *ops)
{
    ucs_rcache_params_t params = {sizeof(ucs_rcache_region_t),
                                  UCM_EVENT_VM_UNMAPPED,
                                  1000,
                                  ops,
                                  context,
                                  0,
                                  ULONG_MAX,
                                  SIZE_MAX};

    return params;
}

class test_rcache_basic : public ucs::test {
};

UCS_TEST_F(test_rcache_basic, create_fail) {
    static const ucs_rcache_ops_t ops = {
        NULL, NULL, NULL
    };
    ucs_rcache_params_t params        = get_default_rcache_params(this, &ops);
    params.ucm_events                 = UCS_BIT(30); /* non-existing event */
    params.context                    = NULL;

    ucs_rcache_t *rcache;
    ucs_status_t status = ucs_rcache_create(&params, "test",
                                            ucs_stats_get_root(), &rcache);
    EXPECT_NE(UCS_OK, status); /* should fail */
    if (status == UCS_OK) {
        ucs_rcache_destroy(rcache);
    }
}

UCS_TEST_F(test_rcache_basic, create_destroy) {
    static const ucs_rcache_ops_t ops = {NULL, NULL, NULL};
    ucs_rcache_params_t params        = get_default_rcache_params(this, &ops);

    ucs_rcache_t *rcache;
    ucs_status_t status = ucs_rcache_create(&params, "test",
                                            ucs_stats_get_root(), &rcache);
    EXPECT_EQ(UCS_OK, status);
    if (status == UCS_OK) {
        ucs_rcache_destroy(rcache);
    }
}


class test_rcache : public ucs::test {
protected:

    struct region {
        ucs_rcache_region_t super;
        uint32_t            magic;
        uint32_t            id;
    };

    test_rcache() : m_reg_count(0), m_ptr(NULL), m_comp_count(0)
    {
    }

    virtual void init() {
        ucs::test::init();
        ucs_rcache_params params = rcache_params();
        UCS_TEST_CREATE_HANDLE_IF_SUPPORTED(ucs_rcache_t*, m_rcache, ucs_rcache_destroy,
                                            ucs_rcache_create, &params, "test", ucs_stats_get_root());
    }

    virtual void cleanup() {
        m_rcache.reset();
        EXPECT_EQ(0u, m_reg_count);
        ucs::test::cleanup();
    }

    virtual ucs_rcache_params_t rcache_params()
    {
        static const ucs_rcache_ops_t ops = {mem_reg_cb, mem_dereg_cb, merge_cb,
                                             dump_region_cb, can_merge_cb};
        ucs_rcache_params_t params        = get_default_rcache_params(this, &ops);
        params.region_struct_size         = sizeof(region);
        return params;
    }

    region *get(void *address, size_t length, int prot = PROT_READ | PROT_WRITE,
                size_t alignment = UCS_PGT_ADDR_ALIGN)
    {
        ucs_status_t status;
        ucs_rcache_region_t *r;
        status = ucs_rcache_get(m_rcache, address, length, alignment, prot,
                                NULL, &r);
        ASSERT_UCS_OK(status);
        EXPECT_TRUE(r != NULL);
        struct region *region = ucs_derived_of(r, struct region);
        EXPECT_EQ(uint32_t(MAGIC), region->magic);
        EXPECT_TRUE(ucs_test_all_flags(region->super.prot, prot));
        return region;
    }

    void put(region *r) {
        ucs_rcache_region_put(m_rcache, &r->super);
    }

    virtual ucs_status_t mem_reg(region *region)
    {
        int mem_prot = ucs_get_mem_prot(region->super.super.start, region->super.super.end);
        if (!ucs_test_all_flags(mem_prot, region->super.prot)) {
            ucs_debug("protection error mem_prot " UCS_RCACHE_PROT_FMT " wanted " UCS_RCACHE_PROT_FMT,
                      UCS_RCACHE_PROT_ARG(mem_prot),
                      UCS_RCACHE_PROT_ARG(region->super.prot));
            return UCS_ERR_IO_ERROR;
        }

        mlock((const void*)region->super.super.start,
              region->super.super.end - region->super.super.start);
        EXPECT_NE(uint32_t(MAGIC), region->magic);
        region->magic = MAGIC;
        region->id    = ucs_atomic_fadd32(&next_id, 1);

        ucs_atomic_add32(&m_reg_count, +1);
        return UCS_OK;
    }

    virtual void mem_dereg(region *region)
    {
        munlock((const void*)region->super.super.start,
                region->super.super.end - region->super.super.start);
        EXPECT_EQ(uint32_t(MAGIC), region->magic);
        region->magic = 0;
        uint32_t prev = ucs_atomic_fsub32(&m_reg_count, 1);
        EXPECT_GT(prev, 0u);
    }

    virtual void dump_region(region *region, char *buf, size_t max)
    {
        snprintf(buf, max, "magic 0x%x id %u", region->magic, region->id);
    }

    void* shared_malloc(size_t size)
    {
        if (barrier()) {
            m_ptr = malloc(size);
        }
        barrier();
        return m_ptr;
    }

    void shared_free(void *ptr)
    {
        if (barrier()) {
            free(ptr);
        }
    }

    static void* alloc_pages(size_t size, int prot)
    {
        void *ptr = mmap(NULL, size, prot, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        EXPECT_NE(MAP_FAILED, ptr) << strerror(errno);
        return ptr;
    }

    static void completion_cb(void *arg)
    {
        test_rcache *test = (test_rcache*)arg;

        test->m_comp_count++;
    }

    static const uint32_t MAGIC = 0x05e905e9;
    static volatile uint32_t next_id;
    volatile uint32_t m_reg_count;
    ucs::handle<ucs_rcache_t*> m_rcache;
    void * volatile m_ptr;
    size_t m_comp_count;

private:

    static ucs_status_t mem_reg_cb(void *context, ucs_rcache_t *rcache,
                                   void *arg, ucs_rcache_region_t *r,
                                   uint16_t rcache_mem_reg_flags)
    {
        return reinterpret_cast<test_rcache*>(context)->mem_reg(
                        ucs_derived_of(r, struct region));
    }

    static void mem_dereg_cb(void *context, ucs_rcache_t *rcache,
                             ucs_rcache_region_t *r)
    {
        reinterpret_cast<test_rcache*>(context)->mem_dereg(
                        ucs_derived_of(r, struct region));
    }

    static void merge_cb(void *context, ucs_rcache_t *rcache, void *arg,
                         ucs_rcache_region_t *r)
    {
    }

    static void dump_region_cb(void *context, ucs_rcache_t *rcache,
                               ucs_rcache_region_t *r, char *buf, size_t max)
    {
        reinterpret_cast<test_rcache*>(context)->dump_region(
                        ucs_derived_of(r, struct region), buf, max);
    }

    static int can_merge_cb(void *arg, ucs_rcache_region_t *rg)
    {
        return 1;
    }
};

volatile uint32_t test_rcache::next_id = 1;


static uintptr_t virt_to_phys(uintptr_t address)
{
    static const char *pagemap_file = "/proc/self/pagemap";
    const size_t page_size = ucs_get_page_size();
    uint64_t entry, pfn;
    ssize_t offset, ret;
    uintptr_t pa;
    int fd;

    /* See https://www.kernel.org/doc/Documentation/vm/pagemap.txt */
    fd = open(pagemap_file, O_RDONLY);
    if (fd < 0) {
        ucs_error("failed to open %s: %m", pagemap_file);
        pa = std::numeric_limits<uintptr_t>::max();
        goto out;
    }

    offset = (address / page_size) * sizeof(entry);
    ret = lseek(fd, offset, SEEK_SET);
    if (ret != offset) {
        ucs_error("failed to seek in %s to offset %zu: %m", pagemap_file, offset);
        pa = std::numeric_limits<uintptr_t>::max();
        goto out_close;
    }

    ret = read(fd, &entry, sizeof(entry));
    if (ret != sizeof(entry)) {
        ucs_error("read from %s at offset %zu returned %ld: %m", pagemap_file,
                  offset, ret);
        pa = std::numeric_limits<uintptr_t>::max();
        goto out_close;
    }

    if (entry & (1ULL << 63)) {
        pfn = entry & ((1ULL << 54) - 1);
        pa = (pfn * page_size) | (address & (page_size - 1));
    } else {
        pa = std::numeric_limits<uintptr_t>::max(); /* Page not present */
    }

out_close:
    close(fd);
out:
    return pa;
}

UCS_MT_TEST_F(test_rcache, basic, 10) {
    static const size_t size = 1 * 1024 * 1024;
    void *ptr = malloc(size);
    region *region = get(ptr, size);
    put(region);
    free(ptr);
}

UCS_MT_TEST_F(test_rcache, get_unmapped, 6) {
    /*
     *  - allocate, get, put, get again -> should be same id
     *  - release, get again -> should be different id
     */
    static const size_t size = 1 * 1024 * 1024;
    region *region;
    uintptr_t pa, new_pa;
    uint32_t id;
    void *ptr;

    ptr = malloc(size);
    region = get(ptr, size);
    id = region->id;
    pa = virt_to_phys(region->super.super.start);
    put(region);

    region = get(ptr, size);
    put(region);
    free(ptr);

    ptr = malloc(size);
    region = get(ptr, size);
    ucs_debug("got region id %d", region->id);
    new_pa = virt_to_phys(region->super.super.start);
    if (pa != new_pa) {
        ucs_debug("physical address changed (0x%lx->0x%lx)",
                  pa, new_pa);
        ucs_debug("id=%d region->id=%d", id, region->id);
        EXPECT_NE(id, region->id);
    } else {
        ucs_debug("physical address not changed (0x%lx)", pa);
    }
    put(region);
    free(ptr);
}

/* This test gets region N times and later puts it N times and invalidates N/2
 * times - mix multiple put and invalidate calls */
UCS_MT_TEST_F(test_rcache, put_and_invalidate, 1)
{
    static const size_t size = 1 * UCS_MBYTE;
    std::vector<region*> regions;
    region *reg;
    void *ptr;
    size_t region_get_count; /* how many get operation to apply */
    size_t iter;
    size_t comp_count;

    ptr = malloc(size);
    for (region_get_count = 1; region_get_count < 100; region_get_count++) {
        comp_count   = (region_get_count + 1) / 2;
        m_comp_count = 0;
        for (iter = 0; iter < region_get_count; iter++) {
            regions.push_back(get(ptr, size));
        }

        for (iter = 0; iter < region_get_count; iter++) {
            /* mix region put and invalidate operations on same region */
            ASSERT_EQ(0, m_comp_count);
            region *region = regions.back();
            if ((iter & 1) == 0) { /* on even iteration invalidate region */
                ucs_rcache_region_invalidate(m_rcache, &region->super,
                                             &completion_cb, this);
                /* after invalidation region should not be acquired again */
                reg = get(ptr, size);
                EXPECT_NE(reg, region);
                put(reg);
            }

            put(region);
            regions.pop_back();
        }

        ASSERT_TRUE(regions.empty());
        EXPECT_EQ(comp_count, m_comp_count);
    }

    free(ptr);
}

UCS_MT_TEST_F(test_rcache, merge, 6) {
    /*
     * +---------+-----+---------+
     * | region1 | pad | region2 |
     * +---+-----+-----+----+----+
     *     |   region3      |
     *     +----------------+
     */
    static const size_t size1 = 256 * ucs_get_page_size();
    static const size_t size2 = 512 * ucs_get_page_size();
    static const size_t pad   = 64 * ucs_get_page_size();
    region *region1, *region2, *region3, *region1_2;
    void *ptr1, *ptr2, *ptr3, *mem;
    size_t size3;

    mem = alloc_pages(size1 + pad + size2, PROT_READ|PROT_WRITE);

    /* Create region1 */
    ptr1 = (char*)mem;
    region1 = get(ptr1, size1);

    /* Get same region as region1 - should be same one */
    region1_2 = get(ptr1, size1);
    EXPECT_EQ(region1, region1_2);
    put(region1_2);

    /* Create region2 */
    ptr2 = (char*)mem + pad + size1;
    region2 = get(ptr2, size2);

    /* Create region3 which should merge region1 and region2 */
    ptr3 = (char*)mem + pad;
    size3 = size1 + size2 - pad;
    region3 = get(ptr3, size3);

    /* Get the same area as region1 - should be a different region now */
    region1_2 = get(ptr1, size1);
    EXPECT_NE(region1, region1_2); /* should be different region because was merged */
    EXPECT_EQ(region3, region1_2); /* it should be the merged region */
    put(region1_2);

    put(region1);
    put(region2);
    put(region3);

    munmap(mem, size1 + pad + size2);
}

UCS_TEST_F(test_rcache, merge_aligned)
{
    /*
     * 0         4     5         9
     * +---------+-----+---------+
     * | region1 | pad | region2 |         13
     * +---+-----+-----+----+----+----------+
     *                           |  region3 |
     * +--------------------+----+----------+----+
     * |     merged         |      aligned       |
     * +--------------------+--------------------+
     * 0                    8                   16
     */
    static const size_t size       = 4 * ucs_get_page_size();
    static const size_t align      = 8 * ucs_get_page_size();
    static const size_t total_size = 16 * ucs_get_page_size();
    void *mem                      = NULL;

    region *region1, *region2, *region3, *region1_2, *region2_2, *region3_2;
    void *ptr1, *ptr2, *ptr3;

    EXPECT_EQ(posix_memalign(&mem, align, total_size), 0);
    memset(mem, 0, total_size);

    /* Create region1 */
    ptr1    = (char*)mem;
    region1 = get(ptr1, size);

    /* Create region2 */
    ptr2    = (char*)mem + 5 * ucs_get_page_size();
    region2 = get(ptr2, size);

    /* Create region3 which should merge region1 and region2 */
    ptr3    = (char*)mem + 9 * ucs_get_page_size();
    region3 = get(ptr3, size);

    region3_2 = get(ptr3, size, PROT_READ | PROT_WRITE, align);
    EXPECT_NE(region3, region3_2) << /* should be different */
        "region3 0x" << std::hex << region3->super.super.start << "..0x" <<
        region3->super.super.end << " region3_2 0x" <<
        region3_2->super.super.start << "..0x" << region3_2->super.super.end;

    EXPECT_EQ(region3_2->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(region3_2->super.super.end, (uintptr_t)mem + total_size);

    region1_2 = get(ptr1, size);
    region2_2 = get(ptr2, size);
    EXPECT_EQ(region3_2, region2_2); /* should be merged */
    EXPECT_EQ(region3_2, region1_2); /* should be merged too */

    put(region1_2);
    put(region2_2);
    put(region3_2);
    put(region1);
    put(region2);
    put(region3);

    free(mem);
}

UCS_MT_TEST_F(test_rcache, merge_inv, 6) {
    /*
     * Merge with another region which causes immediate invalidation of the
     * other region.
     * +---------+
     * | region1 |
     * +---+-----+----------+
     *     |   region2      |
     *     +----------------+
     */
    static const size_t size1 = 256 * 1024;
    static const size_t size2 = 512 * 1024;
    static const size_t pad   = 64 * 1024;
    region *region1, *region2;
    void *ptr1, *ptr2, *mem;
    uint32_t id1;

    mem = alloc_pages(pad + size2, PROT_READ|PROT_WRITE);

    /* Create region1 */
    ptr1 = (char*)mem;
    region1 = get(ptr1, size1);
    id1 = region1->id;
    put(region1);

    /* Create overlapping region - should destroy region1 */
    ptr2 = (char*)mem + pad;
    region2 = get(ptr2, size2);
    EXPECT_NE(id1, region2->id);
    put(region2);

    munmap(mem, pad + size2);
}

UCS_MT_TEST_F(test_rcache, release_inuse, 6) {
    static const size_t size = 1 * 1024 * 1024;

    void *ptr1 = malloc(size);
    region *region1 = get(ptr1, size);
    free(ptr1);

    void *ptr2 = malloc(size);
    region *region2 = get(ptr2, size);
    put(region2);
    free(ptr2);

    /* key should still be valid */
    EXPECT_EQ(uint32_t(MAGIC), region1->magic);

    put(region1);
}

/*
 * +-------------+-------------+
 * | region1 -r  | region2 -w  |
 * +---+---------+------+------+
 *     |   region3 r    |
 *     +----------------+
 *
 * don't merge with inaccessible pages
 */
UCS_MT_TEST_F(test_rcache, merge_with_unwritable, 6) {
    static const size_t size1 = 10 * ucs_get_page_size();
    static const size_t size2 =  8 * ucs_get_page_size();

    void *mem = alloc_pages(size1 + size2, PROT_READ);
    void *ptr1 = mem;

    /* Set region1 to map all of 1-st part of the 2-nd */
    region *region1 = get(ptr1, size1 + size2 / 2, PROT_READ);
    EXPECT_EQ(PROT_READ, region1->super.prot);

    /* Set 2-nd part as write-only */
    void *ptr2 = (char*)mem + size1;
    int ret = mprotect(ptr2, size2, PROT_WRITE);
    ASSERT_EQ(0, ret) << strerror(errno);

    /* Get 2-nd part - should not merge with region1 */
    region *region2 = get(ptr2, size2, PROT_WRITE);
    EXPECT_GE(region2->super.super.start, (uintptr_t)ptr2);
    EXPECT_EQ(PROT_WRITE, region2->super.prot);

    EXPECT_TRUE(!(region1->super.flags & UCS_RCACHE_REGION_FLAG_PGTABLE));
    put(region1);

    put(region2);
    munmap(mem, size1 + size2);
}

/* don't expand prot of our region if our pages can't support it */
UCS_MT_TEST_F(test_rcache, merge_merge_unwritable, 6) {
    static const size_t size1 = 10 * ucs_get_page_size();
    static const size_t size2 =  8 * ucs_get_page_size();

    void *mem = alloc_pages(size1 + size2, PROT_READ|PROT_WRITE);
    ASSERT_NE(MAP_FAILED, mem) << strerror(errno);

    void *ptr1 = mem;

    /* Set region1 to map all of 1-st part of the 2-nd */
    region *region1 = get(ptr1, size1 + size2 / 2, PROT_READ|PROT_WRITE);
    EXPECT_EQ(PROT_READ|PROT_WRITE, region1->super.prot);

    /* Set 2-nd part as read-only */
    void *ptr2 = (char*)mem + size1;
    int ret = mprotect(ptr2, size2, PROT_READ);
    ASSERT_EQ(0, ret) << strerror(errno);

    /* Get 2-nd part - should not merge because we are read-only */
    region *region2 = get(ptr2, size2, PROT_READ);
    EXPECT_GE(region2->super.super.start, (uintptr_t)ptr2);
    EXPECT_EQ(PROT_READ, region2->super.prot);

    put(region1);
    put(region2);
    munmap(mem, size1 + size2);
}

/* expand prot of new region to support existing regions */
UCS_MT_TEST_F(test_rcache, merge_expand_prot, 6) {
    static const size_t size1 = 10 * ucs_get_page_size();
    static const size_t size2 =  8 * ucs_get_page_size();

    void *mem = alloc_pages(size1 + size2, PROT_READ|PROT_WRITE);
    ASSERT_NE(MAP_FAILED, mem) << strerror(errno);

    void *ptr1 = mem;

    /* Set region1 to map all of 1-st part of the 2-nd */
    region *region1 = get(ptr1, size1 + size2 / 2, PROT_READ);
    EXPECT_EQ(PROT_READ, region1->super.prot);

    /* Get 2-nd part - should merge with region1 with full protection */
    void *ptr2 = (char*)mem + size1;
    region *region2 = get(ptr2, size2, PROT_WRITE);
    if (region1->super.flags & UCS_RCACHE_REGION_FLAG_PGTABLE) {
        EXPECT_LE(region2->super.super.start, (uintptr_t)ptr1);
        EXPECT_TRUE(region2->super.prot & PROT_READ);
    }
    EXPECT_TRUE(region2->super.prot & PROT_WRITE);
    EXPECT_GE(region2->super.super.end, (uintptr_t)ptr2 + size2);

    put(region1);
    put(region2);
    munmap(mem, size1 + size2);
}

/*
 * Test flow:
 * +---------------------+
 * |       r+w           |  1. memory allocated with R+W prot
 * +---------+-----------+
 * | region1 |           |  2. region1 is created in part of the memory
 * +-----+---+-----------+
 * | r   |     r+w       |  3. region1 is freed, some of the region memory changed to R
 * +-----+---------------+
 * |     |    region2    |  4. region2 is created. region1 must be invalidated and
 * +-----+---------------+     kicked out of pagetable.
 */
UCS_MT_TEST_F(test_rcache, merge_invalid_prot, 6)
{
    static const size_t size1 = 10 * ucs_get_page_size();
    static const size_t size2 =  8 * ucs_get_page_size();
    int ret;

    void *mem = alloc_pages(size1+size2, PROT_READ|PROT_WRITE);
    void *ptr1 = mem;

    region *region1 = get(ptr1, size1, PROT_READ|PROT_WRITE);
    EXPECT_EQ(PROT_READ|PROT_WRITE, region1->super.prot);
    put(region1);

    ret = mprotect(ptr1, ucs_get_page_size(), PROT_READ);
    ASSERT_EQ(0, ret) << strerror(errno);

    void *ptr2 = (char*)mem+size1 - 1024 ;
    region *region2 = get(ptr2, size2, PROT_READ|PROT_WRITE);

    /* check permissions and that the region is not merged */
    EXPECT_EQ(PROT_READ|PROT_WRITE, region2->super.prot);
    EXPECT_EQ(region2->super.super.start, (uintptr_t)ptr2);

    barrier();
    EXPECT_EQ(6u, m_reg_count);
    barrier();
    put(region2);
    munmap(mem, size1+size2);
}

UCS_MT_TEST_F(test_rcache, shared_region, 6) {
    static const size_t size = 1 * 1024 * 1024;

    void *mem = shared_malloc(size);

    void *ptr1 = mem;
    size_t size1 = size * 2 / 3;

    void *ptr2 = (char*)mem + size - size1;
    size_t size2 = size1;

    region *region1 = get(ptr1, size1);
    usleep(100);
    put(region1);

    region *region2 = get(ptr2, size2);
    usleep(100);
    put(region2);

    shared_free(mem);
}

UCS_MT_TEST_F(test_rcache, lookup_shared_region, 6) {
    static const size_t size = 64 * 1024;
    const int count          = 100000 / ucs::test_time_multiplier();
    void *mem                = shared_malloc(size);
    region *region1          = get(mem, size);
    int hits                 = 0;
    ucs_rcache_region_t *rregion;

    for (int i = 0; i < count; ++i) {
        rregion = ucs_rcache_lookup(m_rcache, mem, size, UCS_PGT_ADDR_ALIGN,
                                    PROT_READ | PROT_WRITE);
        if (rregion != NULL) {
            EXPECT_EQ(&region1->super, rregion);
            ++hits;
            ucs_rcache_region_put(m_rcache, rregion);
        }
    }

    EXPECT_GT(hits, 0);
    barrier();
    EXPECT_EQ(1u + num_threads(), region1->super.refcount);
    barrier();
    put(region1);
    shared_free(mem);
}

class test_rcache_lru_lock : public test_rcache {
protected:
    virtual ucs_rcache_params_t rcache_params()
    {
        ucs_rcache_params_t params = test_rcache::rcache_params();
        params.flags              |= UCS_RCACHE_FLAG_NEED_LRU_LOCK;
        /* Enable the LRU without evicting any region of the test */
        params.max_regions         = 1000;
        return params;
    }

    void check_lru_list(const std::vector<region*> &regions)
    {
        ucs_list_link_t *head = &m_rcache.get()->lru.list;
        size_t count          = 0;
        ucs_list_link_t *elem;
        ucs_rcache_region_t *rregion;

        /* A corrupted list may never return to its head */
        for (elem = head->next; (elem != head) && (count <= regions.size());
             elem = elem->next) {
            EXPECT_EQ(elem, elem->prev->next);
            rregion = ucs_container_of(elem, ucs_rcache_region_t, lru_list);
            EXPECT_TRUE(rregion->lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU);
            ++count;
        }

        EXPECT_EQ(head, head->prev->next);
        /* The last LRU operation on every region was a put */
        EXPECT_EQ(regions.size(), count);
        for (auto r : regions) {
            EXPECT_TRUE(r->super.lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU);
        }

        if (HasFailure()) {
            /* Let the rcache cleanup skip the corrupted list */
            ucs_list_head_init(head);
            for (auto r : regions) {
                r->super.lru_flags = 0;
            }
        }
    }
};

UCS_MT_TEST_F(test_rcache_lru_lock, lookup_shared_region, 6) {
    static const size_t size        = 4 * 1024;
    static const size_t num_regions = 4;
    const int count                 = 100000 / ucs::test_time_multiplier();
    void *mem                       = shared_malloc(2 * num_regions * size);
    std::vector<void*> ptrs;
    std::vector<region*> regions;
    ucs_rcache_region_t *rregion;

    for (size_t i = 0; i < num_regions; ++i) {
        /* Leave a gap after each region to prevent merging */
        ptrs.push_back(UCS_PTR_BYTE_OFFSET(mem, 2 * i * size));
        regions.push_back(get(ptrs.back(), size));
    }

    for (int i = 0; i < count; ++i) {
        rregion = ucs_rcache_lookup(m_rcache, ptrs[0], size,
                                    UCS_PGT_ADDR_ALIGN, PROT_READ | PROT_WRITE);
        if (rregion != NULL) {
            ucs_rcache_region_put(m_rcache, rregion);
        }

        put(get(ptrs[0], size));
        /* Move the LRU neighbors of the shared region */
        put(get(ptrs[1 + (i % (num_regions - 1))], size));
    }

    if (barrier()) {
        check_lru_list(regions);
    }

    barrier();
    for (auto r : regions) {
        put(r);
    }

    shared_free(mem);
}

class test_rcache_no_register : public test_rcache {
protected:
    bool m_fail_reg;
    virtual ucs_status_t mem_reg(region *region) {
        if (m_fail_reg) {
            return UCS_ERR_IO_ERROR;
        }
        return test_rcache::mem_reg(region);
    }

    virtual void init() {
        test_rcache::init();
        ucs_log_push_handler(log_handler);
        m_fail_reg = true;
    }

    virtual void cleanup() {
        ucs_log_pop_handler();
        test_rcache::cleanup();
    }

    static ucs_log_func_rc_t
    log_handler(const char *file, unsigned line, const char *function,
                ucs_log_level_t level,
                const ucs_log_component_config_t *comp_conf,
                const char *message, va_list ap)
    {
        /* Ignore warnings about empty memory pool */
        if ((level == UCS_LOG_LEVEL_WARN) && strstr(message, "failed to register")) {
            UCS_TEST_MESSAGE << format_message(message, ap);
            return UCS_LOG_FUNC_RC_STOP;
        }

        return UCS_LOG_FUNC_RC_CONTINUE;
    }
};

UCS_MT_TEST_F(test_rcache_no_register, register_failure, 10) {
    static const size_t size = 1 * 1024 * 1024;
    void *ptr = malloc(size);

    ucs_status_t status;
    ucs_rcache_region_t *r;
    status = ucs_rcache_get(m_rcache, ptr, size, UCS_PGT_ADDR_ALIGN,
                            PROT_READ | PROT_WRITE, NULL, &r);
    EXPECT_EQ(UCS_ERR_IO_ERROR, status);
    EXPECT_EQ(0u, m_reg_count);

    free(ptr);
}

/* The region overlaps an old region with different
 * protection and memory protection does not fit one of
 * the region.
 * This should trigger an error during merge.
 *
 * Test flow:
 * +---------------------+
 * |       r+w           |  1. memory allocated with R+W prot
 * +---------+-----------+
 * | region1 |           |  2. region1 is created in part of the memory
 * +-----+---+-----------+
 * | r                   |  3. region1 is freed, all memory changed to R
 * +-----+---------------+
 * |     |    region2(w) |  4. region2 is created. region1 must be invalidated and
 * +-----+---------------+     kicked out of pagetable. Creation of region2
 *                             must fail.
 */
UCS_MT_TEST_F(test_rcache_no_register, merge_invalid_prot_slow, 5)
{
    static const size_t size1 = 10 * ucs_get_page_size();
    static const size_t size2 =  8 * ucs_get_page_size();
    int ret;

    void *mem = alloc_pages(size1+size2, PROT_READ|PROT_WRITE);
    void *ptr1 = mem;

    m_fail_reg = false;
    region *region1 = get(ptr1, size1, PROT_READ|PROT_WRITE);
    EXPECT_EQ(PROT_READ|PROT_WRITE, region1->super.prot);
    put(region1);

    void *ptr2 = (char*)mem+size1 - 1024 ;
    ret = mprotect(mem, size1, PROT_READ);
    ASSERT_EQ(0, ret) << strerror(errno);


    ucs_status_t status;
    ucs_rcache_region_t *r;

    status = ucs_rcache_get(m_rcache, ptr2, size2, UCS_PGT_ADDR_ALIGN,
                            PROT_WRITE, NULL, &r);
    EXPECT_EQ(UCS_ERR_IO_ERROR, status);

    barrier();
    EXPECT_EQ(0u, m_reg_count);

    munmap(mem, size1+size2);
}

class test_rcache_with_limit : public test_rcache {
protected:
    virtual ucs_rcache_params_t rcache_params()
    {
        ucs_rcache_params_t params = test_rcache::rcache_params();
        params.max_regions         = 2;
        params.max_size            = 1000;
        return params;
    }

    uint32_t get_put(void *ptr, size_t size)
    {
        region *region = get(ptr, size);
        uint32_t id    = region->id;
        put(region);
        return id;
    }
};

UCS_TEST_F(test_rcache_with_limit, by_count) {
    static const size_t size = 32;

    /* First region will be added */
    void *ptr1          = malloc(size);
    uint32_t region1_id = get_put(ptr1, size);
    EXPECT_EQ(1, m_rcache.get()->num_regions);

    /* Second region will be added as well */
    void *ptr2          = malloc(size);
    uint32_t region2_id = get_put(ptr2, size);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    /* This time, something must be removed */
    void *ptr3          = malloc(size);
    uint32_t region3_id = get_put(ptr3, size);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    /* Second region should be kept by lru policy */
    uint32_t region2_new_id = get_put(ptr2, size);
    EXPECT_EQ(region2_id, region2_new_id);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    /* Third region should be also kept limit policy */
    uint32_t region3_new_id = get_put(ptr3, size);
    EXPECT_EQ(region3_new_id, region3_id);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    /* First region should be removed by lru policy */
    uint32_t region1_new_id = get_put(ptr1, size);
    EXPECT_NE(region1_new_id, region1_id);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    free(ptr3);
    free(ptr2);
    free(ptr1);
}

UCS_TEST_F(test_rcache_with_limit, by_size) {
    static const size_t size = 600;

    /* First region will be added */
    void *ptr1 = malloc(size);
    get_put(ptr1, size);
    EXPECT_EQ(1, m_rcache.get()->num_regions);

    /* Second region will cause removing of first region */
    void *ptr2 = malloc(size);
    get_put(ptr2, size);
    EXPECT_EQ(1, m_rcache.get()->num_regions);

    free(ptr2);
    free(ptr1);
}

UCS_TEST_F(test_rcache_with_limit, by_size_inuse) {
    static const size_t size = 600;

    /* First region will be added */
    void *ptr1      = malloc(size);
    region *region1 = get(ptr1, size);
    EXPECT_EQ(1, m_rcache.get()->num_regions);

    /* Second region will NOT cause removing of first region since it's still in
     * use */
    void *ptr2 = malloc(size);
    get_put(ptr2, size);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    put(region1);

    free(ptr2);
    free(ptr1);
}

class test_rcache_with_limit_no_pfn_check : public test_rcache_with_limit {
protected:
    virtual ucs_rcache_params_t rcache_params()
    {
        ucs_rcache_params_t params = test_rcache_with_limit::rcache_params();
        params.flags              |= UCS_RCACHE_FLAG_NO_PFN_CHECK;
        return params;
    }
};

UCS_TEST_F(test_rcache_with_limit_no_pfn_check, by_count) {
    static const size_t size = 32;
    std::vector<void*> ptrs;

    for (int i = 0; i < 3; ++i) {
        ptrs.push_back(malloc(size));
        get_put(ptrs.back(), size);
    }

    EXPECT_EQ(2, m_rcache.get()->num_regions);

    for (auto ptr : ptrs) {
        free(ptr);
    }
}

class test_rcache_merge_adjacent : public test_rcache {
protected:
    virtual ucs_rcache_params_t rcache_params()
    {
        ucs_rcache_params_t params = test_rcache::rcache_params();
        params.flags              |= UCS_RCACHE_FLAG_MERGE_ADJACENT;
        return params;
    }

    /*
     * Adjacent merge absorbs a neighbor only if the new region is at
     * least as large. After every chunk is registered, the worst-case
     * pgtable layout is a size pyramid that grows toward the center.
     *
     *   +---+-----+-------+---------+-------+-----+---+
     *   | 1 |  2  |   3   |    4    |   3   |  2  | 1 |
     *   +---+-----+-------+---------+-------+-----+---+
     *
     * Work from outside inward to determine the maximum number of regions
     * that can be generated from a given number of chunks in the worst case
     * merge.
     */
    size_t max_merged_regions(size_t chunks)
    {
        size_t width            = 1;
        size_t regions          = 0;
        size_t chunks_remaining = chunks;

        while (true) {
            if (chunks_remaining >= 2 * width + 1) {
                /* Add step on left and right sides */
                regions          += 2;
                chunks_remaining -= 2 * width;
                ++width;
            } else {
                /* No room for two equal steps on left and right */
                /* Check if there is room for a final center region */
                if (chunks_remaining >= width) {
                    ++regions;
                }
                return regions;
            }
        }
    }
};

UCS_TEST_F(test_rcache_merge_adjacent, merge_adjacent_ascending) {
    /*
     * 0          1          2              256 pages
     * +----------+----------+-------------+-----------+
     * | region0  | region1  |     ...     | region255 |
     * +----------+----------+-------------+-----------+
     *
     * Add 256 regions in ascending order and verify that they are merged
     * into a single region.
     */
    static const size_t region_count = 256;
    static const size_t size         = ucs_get_page_size();
    static const size_t total_size   = region_count * size;
    void *mem                        = NULL;

    std::vector<void*> ptrs;
    std::vector<region*> regions;

    EXPECT_EQ(posix_memalign(&mem, ucs_get_page_size(), total_size), 0);
    memset(mem, 0, total_size);

    /* Create regions 0 - 255 */
    for (size_t i = 0; i < region_count; ++i) {
        void *ptr = (char*)mem + i * size;
        ptrs.push_back(ptr);
        regions.push_back(get(ptrs[i], size));
    }

    region *last = regions.back();

    /* Expect last region to encompass entire memory range */
    EXPECT_EQ(last->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(last->super.super.end, (uintptr_t)mem + total_size);

    for (size_t i = 0; i < region_count - 1; ++i) {
        /* Get the same area as original region - should be a different region now */
        region *region = get(ptrs[i], size);
        EXPECT_NE(region, regions[i]);
        EXPECT_EQ(region, last);

        put(region);
    }

    for (region *region : regions) {
        put(region);
    }

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, merge_adjacent_descending) {
    /*
     * 0          1          2              256 pages
     * +----------+----------+-------------+-----------+
     * | region0  | region1  |     ...     | region255 |
     * +----------+----------+-------------+-----------+
     *
     * Add 256 regions in descending order and verify that they are merged
     * into a single region.
     */
    static const size_t region_count = 256;
    static const size_t size         = ucs_get_page_size();
    static const size_t total_size   = region_count * size;
    void *mem                        = NULL;

    std::vector<void*> ptrs;
    std::vector<region*> regions;

    EXPECT_EQ(posix_memalign(&mem, ucs_get_page_size(), total_size), 0);
    memset(mem, 0, total_size);

    /* Create regions 0 - 255 */
    for (size_t i = region_count; i > 0; --i) {
        ptrs.push_back((char*)mem + (i - 1) * size);
        regions.push_back(get(ptrs.back(), size));
    }

    region *last = regions.back();

    /* Expect last region to encompass entire memory range */
    EXPECT_EQ(last->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(last->super.super.end, (uintptr_t)mem + total_size);

    for (size_t i = 0; i < region_count - 1; ++i) {
        /* Get the same area as original region - should be a different region now */
        region *region = get(ptrs[i], size);
        EXPECT_NE(region, regions[i]);
        EXPECT_EQ(region, last);

        put(region);
        put(regions[i]);
    }
    put(last);

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, fill_gap_merge) {
    /*
     * +----------+          +----------+
     * | region1  |          | region2  |
     * +----------+----------+----------+
     *            | region3  |
     * +----------+----------+----------+
     * |            merged              |
     * +--------------------------------+
     *
     * Register two regions with a one-page gap, then fill the gap and
     * verify all three merge into a single region.
     */
    static const size_t size       = ucs_get_page_size();
    static const size_t total_size = size * 3;
    void *mem                      = NULL;

    region *region1, *region2, *region3, *region1_2, *region2_2, *region3_2;
    void *ptr1, *ptr2, *ptr3;

    EXPECT_EQ(posix_memalign(&mem, ucs_get_page_size(), total_size), 0);
    memset(mem, 0, total_size);

    ptr1 = (char*)mem;
    ptr2 = (char*)mem + size * 2;
    ptr3 = (char*)mem + size;

    region1 = get(ptr1, size);
    region2 = get(ptr2, size);
    EXPECT_NE(region1, region2);

    region3 = get(ptr3, size);
    /* Expect region3 to encompass entire memory range after merge */
    EXPECT_EQ(region3->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(region3->super.super.end, (uintptr_t)mem + total_size);

    /* Get the same area as region1 - should be a different region now */
    region1_2 = get(ptr1, size);
    EXPECT_NE(region1_2, region1);
    EXPECT_EQ(region1_2, region3);

    /* Get the same area as region2 - should be a different region now */
    region2_2 = get(ptr2, size);
    EXPECT_NE(region2, region2_2);
    EXPECT_EQ(region2_2, region3);

    /* Get the same area as region3 - should be the same */
    region3_2 = get(ptr3, size);
    EXPECT_EQ(region3_2, region3);

    put(region1);
    put(region2);
    put(region3);
    put(region1_2);
    put(region2_2);
    put(region3_2);

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, fill_gap_merge_expand) {
    /*
     *             16B gap
     *            |
     * +----------+  +---------------------+----------+
     * | region1  |  |       region3       | region2  |
     * +----------+--+---------------------+----------+
     * |                  merged                      |
     * +----------------------------------------------+
     *
     * Register two page-sized regions with a two-page gap, then a third
     * region that fills the gap except for its first 16 bytes and is
     * adjacent to region2. Merging region3 with region2 takes region2's
     * page alignment, which expands the merged start back over the
     * 16-byte gap until it is adjacent to region1 and joins all three
     * regions.
     */
    static const size_t size       = ucs_get_page_size();
    static const size_t total_size = size * 4;
    static const size_t offset     = 16;
    const int prot                 = PROT_READ | PROT_WRITE;
    void *mem                      = NULL;

    region *region1, *region2, *region3, *region1_2, *region2_2, *region3_2;
    void *ptr1, *ptr2, *ptr3;

    EXPECT_EQ(posix_memalign(&mem, ucs_get_page_size(), total_size), 0);
    memset(mem, 0, total_size);

    ptr1 = (char*)mem;
    ptr2 = (char*)mem + size * 3;
    ptr3 = (char*)mem + size + offset;

    /* Create region1 */
    region1 = get(ptr1, size, prot, ucs_get_page_size());
    /* Create region2. 2 page gap between end of region1 and start of region2 */
    region2 = get(ptr2, size, prot, ucs_get_page_size());
    EXPECT_NE(region1, region2);

    /* Create region3. 16 byte gap between end of region1 and start of region3 */
    /* End of region3 is adjacent to start of region2 */
    region3 = get(ptr3, size * 2 - offset, prot, offset);
    /* Expect region3 to encompass entire memory range after merge */
    /* 16 byte gap disappears after region3 takes on region2's larger alignment */
    EXPECT_EQ(region3->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(region3->super.super.end, (uintptr_t)mem + total_size);

    /* Get the same area as region1 - should be a different region now */
    region1_2 = get(ptr1, size);
    EXPECT_NE(region1_2, region1);
    EXPECT_EQ(region1_2, region3);

    /* Get the same area as region2 - should be a different region now */
    region2_2 = get(ptr2, size);
    EXPECT_NE(region2, region2_2);
    EXPECT_EQ(region2_2, region3);

    /* Get the same area as region3 - should be the same */
    region3_2 = get(ptr3, size);
    EXPECT_EQ(region3_2, region3);

    put(region1);
    put(region2);
    put(region3);
    put(region1_2);
    put(region2_2);
    put(region3_2);

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, merge_adjacent_smaller) {
    /*
     * 0                     3           5           7 pages
     * +---------------------+-----------+-----------+
     * |       region1       |  region2  |  region3  |
     * +---------------------+-----------+-----------+
     * |                   merged                    |
     * +---------------------------------------------+
     *
     * An adjacent neighbor is absorbed only if the new region is at least
     * as large as that neighbor. region2 is smaller than its neighbor
     * region1, so it is not merged. region3 is the same size as its
     * neighbor region2, so it absorbs it, and the resulting 4-page region
     * is larger than region1 and absorbs it as well.
     */
    static const size_t size       = ucs_get_page_size();
    static const size_t total_size = size * 7;
    void *mem                      = NULL;

    region *region1, *region2, *region3, *region1_2, *region1_3, *region2_2;
    void *ptr1, *ptr2, *ptr3;

    EXPECT_EQ(posix_memalign(&mem, ucs_get_page_size(), total_size), 0);
    memset(mem, 0, total_size);

    ptr1 = (char*)mem;
    ptr2 = (char*)mem + size * 3;
    ptr3 = (char*)mem + size * 5;

    /* Create 3-page region1 */
    region1 = get(ptr1, size * 3);
    EXPECT_EQ(region1->super.super.start, (uintptr_t)ptr1);
    EXPECT_EQ(region1->super.super.end, (uintptr_t)ptr1 + size * 3);

    /* Create 2-page region2, adjacent to region1 - should not merge because
     * it is smaller than region1 */
    region2 = get(ptr2, size * 2);
    EXPECT_NE(region1, region2);
    EXPECT_EQ(region2->super.super.start, (uintptr_t)ptr2);
    EXPECT_EQ(region2->super.super.end, (uintptr_t)ptr2 + size * 2);
    EXPECT_EQ(2, m_rcache.get()->num_regions);

    /* Get the same area as region1 - should be unchanged */
    region1_2 = get(ptr1, size);
    EXPECT_EQ(region1_2, region1);

    /* Create 2-page region3, adjacent to region2 */
    region3 = get(ptr3, size * 2);
    /* Expect region3 to encompass entire memory range after merge */
    EXPECT_EQ(region3->super.super.start, (uintptr_t)mem);
    EXPECT_EQ(region3->super.super.end, (uintptr_t)mem + total_size);

    /* Get the same area as region1 - should be a different region now */
    region1_3 = get(ptr1, size);
    EXPECT_NE(region1_3, region1);
    EXPECT_EQ(region1_3, region3);

    /* Get the same area as region2 - should be a different region now */
    region2_2 = get(ptr2, size);
    EXPECT_NE(region2_2, region2);
    EXPECT_EQ(region2_2, region3);

    put(region1);
    put(region2);
    put(region3);
    put(region1_2);
    put(region1_3);
    put(region2_2);

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, random_merge) {
    /*
     * 0          1          2              256 pages
     * +----------+----------+-------------+-----------+
     * | region0  | region1  |     ...     | region255 |
     * +----------+----------+-------------+-----------+
     *
     * Add 256 adjacent page-sized regions in random order and verify that
     * the number of merged regions is less than or equal to the worst case
     * merge scenario.
     */
    static const size_t region_count = 256;
    static const size_t size         = ucs_get_page_size();
    static const size_t total_size   = size * region_count;
    void *mem                        = NULL;
    std::vector<void*> ptrs;
    std::vector<region*> regions;

    EXPECT_EQ(posix_memalign(&mem, size, total_size), 0);

    for (size_t i = 0; i < region_count; ++i) {
        void *ptr = (char*)mem + i * size;
        ptrs.push_back(ptr);
    }

    std::random_shuffle(ptrs.begin(), ptrs.end(), ucs::rand_range);
    for (void *ptr : ptrs) {
        region *region;
        region = get(ptr, size);
        regions.push_back(region);
    }

    size_t regions_in_use = ucs_pgtable_num_regions(&m_rcache.get()->pgtable);
    size_t regions_max    = max_merged_regions(region_count);
    EXPECT_LE(regions_in_use, regions_max);

    for (region *region : regions) {
        put(region);
    }

    free(mem);
}

UCS_TEST_F(test_rcache_merge_adjacent, random_overlap_merge) {
    /*
     * 0          1          2          3              255
     * +----------+----------+----------+-------------+---+
     * | region0  | region1  | region2  |     ...     |   |
     * +----------+----------+----------+-------------+---+
     *            |     overlap (2-4 pages)     |
     *            +-----------------------------+
     *
     * Add page-sized regions together with 10 overlapping 2-4 page regions
     * in random order and verify that number of merged regions is less than or
     * equal to the worst case merge scenario.
     */
    static const size_t overlap_count = 10;
    static const size_t region_count  = 256;
    static const size_t size          = ucs_get_page_size();
    static const size_t total_size    = size * region_count;
    void *mem                         = NULL;
    std::vector<std::pair<void*, size_t>> ranges;
    std::vector<region*> regions;

    EXPECT_EQ(posix_memalign(&mem, size, total_size), 0);

    for (size_t i = 0; i < region_count; ++i) {
        ranges.push_back(std::make_pair((char*)mem + i * size, size));
    }

    for (size_t i = 0; i < overlap_count; ++i) {
        size_t pages = 2 + ucs::rand_range(3);
        size_t start = ucs::rand_range(region_count - pages + 1);
        ranges.push_back(
                std::make_pair((char*)mem + start * size, pages * size));
    }

    std::random_shuffle(ranges.begin(), ranges.end(), ucs::rand_range);
    for (const auto &range : ranges) {
        regions.push_back(get(range.first, range.second));
    }

    size_t regions_in_use = ucs_pgtable_num_regions(&m_rcache.get()->pgtable);
    size_t regions_max    = max_merged_regions(region_count);
    EXPECT_LE(regions_in_use, regions_max);

    for (region *region : regions) {
        put(region);
    }

    free(mem);
}

#ifdef ENABLE_STATS
class test_rcache_stats : public test_rcache {
protected:
    test_rcache_stats()
    {
        stats_activate();
    }

    ~test_rcache_stats()
    {
        stats_restore();
    }

    int get_counter(int stat) {
        return (int)UCS_STATS_GET_COUNTER(m_rcache->stats, stat);
    }

    /* a helper function for stats tests debugging */
    void dump_stats() {
        printf("gets %d hf %d hs %d misses %d merges %d unmaps %d"
               " unmaps_inv %d puts %d regs %d deregs %d\n",
               get_counter(UCS_RCACHE_GETS),
               get_counter(UCS_RCACHE_HITS_FAST),
               get_counter(UCS_RCACHE_HITS_SLOW),
               get_counter(UCS_RCACHE_MISSES),
               get_counter(UCS_RCACHE_MERGES),
               get_counter(UCS_RCACHE_UNMAPS),
               get_counter(UCS_RCACHE_UNMAP_INVALIDATES),
               get_counter(UCS_RCACHE_PUTS),
               get_counter(UCS_RCACHE_REGS),
               get_counter(UCS_RCACHE_DEREGS));
    }
};

UCS_TEST_F(test_rcache_stats, basic) {
    static const size_t size = 4096;
    void *ptr = malloc(size);
    region *r1, *r2;

    r1 = get(ptr, size);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_MISSES));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_REGS));

    r2 = get(ptr, size);
    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_HITS_FAST));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_MISSES));

    put(r1);
    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_PUTS));

    put(r2);
    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(2, get_counter(UCS_RCACHE_PUTS));

    free(ptr);
    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(2, get_counter(UCS_RCACHE_PUTS));
    EXPECT_EQ(0, get_counter(UCS_RCACHE_DEREGS));
    EXPECT_EQ(0, get_counter(UCS_RCACHE_UNMAPS));
}

UCS_TEST_F(test_rcache_stats, unmap_dereg) {
    static const size_t size1 = 1024 * 1024;
    void *mem = alloc_pages(size1, PROT_READ|PROT_WRITE);
    region *r1;

    r1 = get(mem, size1);
    put(r1);

    /* Should generate umap event and invalidate the memory */
    munmap(mem, size1);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_UNMAP_INVALIDATES));

    /* when doing another rcache operation, the region is actually destroyed */
    mem = alloc_pages(size1, PROT_READ|PROT_WRITE);
    r1 = get(mem, size1);
    put(r1);
    EXPECT_GE(get_counter(UCS_RCACHE_UNMAPS), 1);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_DEREGS));

    /* cleanup */
    munmap(mem, size1);
}

UCS_TEST_F(test_rcache_stats, unmap_dereg_with_lock) {
    static const size_t size1 = 1024 * 1024;
    void *mem = alloc_pages(size1, PROT_READ|PROT_WRITE);
    region *r1;

    r1 = get(mem, size1);
    put(r1);

    /* Should generate umap event but no dereg or unmap invalidation.
     * We can have more unmap events if releasing the region structure triggers
     * releasing memory back to the OS.
     */
    ucs_rw_spinlock_write_lock(&m_rcache->pgt_lock);
    munmap(mem, size1);
    ucs_rw_spinlock_write_unlock(&m_rcache->pgt_lock);

    EXPECT_GE(get_counter(UCS_RCACHE_UNMAPS), 1);
    EXPECT_EQ(0, get_counter(UCS_RCACHE_UNMAP_INVALIDATES));
    EXPECT_EQ(0, get_counter(UCS_RCACHE_DEREGS));

    mem = alloc_pages(size1, PROT_READ|PROT_WRITE);

    /*
     * Adding a new region shall force a processing of invalidation queue and dereg
     */
    r1 = get(mem, size1);
    EXPECT_GE(get_counter(UCS_RCACHE_UNMAPS), 1);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_UNMAP_INVALIDATES));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_DEREGS));

    /* cleanup */
    put(r1);
    munmap(mem, size1);
}

UCS_TEST_F(test_rcache_stats, merge) {
    static const size_t size1 = 1024 * 1024;
    void *mem = alloc_pages(size1, PROT_READ|PROT_WRITE);
    region *r1, *r2;

    r1 = get(mem, 8192);
    /* should trigger merge of the two regions */
    r2 = get((char *)mem + 4096, 8192);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_MERGES));

    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(2, get_counter(UCS_RCACHE_MISSES));

    put(r1);
    put(r2);
    munmap(mem, size1);
}

UCS_TEST_F(test_rcache_stats, hits_slow) {
    static const size_t size1 = 1024 * 1024;
    region *r1, *r2;
    void *mem1, *mem2;

    mem1 = alloc_pages(size1, PROT_READ|PROT_WRITE);
    r1 = get(mem1, size1);
    put(r1);

    mem2 = alloc_pages(size1, PROT_READ|PROT_WRITE);
    r1 = get(mem2, size1);

    /* generate unmap event under lock, to roce using invalidation queue */
    ucs_rw_spinlock_read_lock(&m_rcache->pgt_lock);
    munmap(mem1, size1);
    ucs_rw_spinlock_read_unlock(&m_rcache->pgt_lock);

    EXPECT_EQ(1, get_counter(UCS_RCACHE_UNMAPS));

    EXPECT_EQ(2, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_PUTS));
    EXPECT_EQ(2, get_counter(UCS_RCACHE_MISSES));
    EXPECT_EQ(0, get_counter(UCS_RCACHE_UNMAP_INVALIDATES));
    EXPECT_EQ(0, get_counter(UCS_RCACHE_DEREGS));
    /* it should produce a slow hit because there is
     * a pending unmap event
     */
    r2 = get(mem2, size1);
    EXPECT_EQ(1, get_counter(UCS_RCACHE_HITS_SLOW));

    EXPECT_EQ(3, get_counter(UCS_RCACHE_GETS));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_PUTS));
    EXPECT_EQ(2, get_counter(UCS_RCACHE_MISSES));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_UNMAPS));
    /* unmap event processed */
    EXPECT_EQ(1, get_counter(UCS_RCACHE_UNMAP_INVALIDATES));
    EXPECT_EQ(1, get_counter(UCS_RCACHE_DEREGS));

    put(r1);
    put(r2);
    munmap(mem2, size1);
}
#endif


class test_rcache_inv_q_growth : public test_rcache {
protected:
    virtual ucs_rcache_params_t rcache_params()
    {
        ucs_rcache_params_t params = test_rcache::rcache_params();
        /* Match UCP's real configuration: SYNC_EVENTS forces every munmap event
         * to go through inv_q instead of attempting immediate invalidation.
         * This is the configuration under which the vLLM memory leak was
         * observed. */
        params.flags          |= UCS_RCACHE_FLAG_SYNC_EVENTS;
        /* Set max_unreleased to infinity so async cleanup is never triggered,
         * matching the UCX default that caused the leak. */
        params.max_unreleased  = SIZE_MAX;
        return params;
    }

    size_t inv_q_length()
    {
        ucs_spin_lock(&m_rcache->lock);
        size_t len = ucs_interval_tree_count(&m_rcache->inv_tree);
        ucs_spin_unlock(&m_rcache->lock);
        return len;
    }
};


/*
 * Regression test for the vLLM/NIXL memory leak (inv_q unbounded growth).
 *
 * With SYNC_EVENTS set (UCP's default), every munmap goes to inv_q.
 * With max_unreleased=SIZE_MAX (UCX default), no async cleanup is triggered.
 *
 * Before the interval-tree fix, each munmap pushed a separate entry into
 * inv_q (a plain linked list), causing unbounded mpool growth and RSS leak.
 *
 * With the interval-tree fix, overlapping/adjacent ranges are merged, so
 * inv_q stays compact regardless of how many munmaps occur. Each iteration
 * immediately re-mmaps a page after munmapping so that net user-mapped
 * memory stays constant throughout the measurement window.
 */
UCS_TEST_F(test_rcache_inv_q_growth, inv_q_bounded_with_interval_tree) {
    static const size_t region_size = ucs_get_page_size();
    static const int    num_iters   = 40000;
    /* The tree merges overlapping/adjacent ranges, so its size should stay
     * far below the number of munmap operations. Allow a small margin for
     * non-adjacent ranges that the kernel may hand out. */
    static const size_t max_expected_nodes = 100;
    static const ssize_t max_rss_growth_kb = 512;

    void *ptr = alloc_pages(region_size, PROT_READ | PROT_WRITE);
    region *r = get(ptr, region_size);
    put(r);

    size_t q_before = inv_q_length();
    ssize_t rss_before = ucs::get_proc_self_status_field("VmRSS");
    ASSERT_NE(-1, rss_before);

    for (int i = 0; i < num_iters; i++) {
        munmap(ptr, region_size);
        ptr = alloc_pages(region_size, PROT_READ | PROT_WRITE);
    }

    size_t q_after = inv_q_length();
    size_t q_delta = q_after - q_before;
    EXPECT_LE(q_delta, max_expected_nodes);

    ssize_t rss_after = ucs::get_proc_self_status_field("VmRSS");
    ASSERT_NE(-1, rss_after);

    ssize_t rss_delta = rss_after - rss_before;
    EXPECT_LE(rss_delta, max_rss_growth_kb);

    /* A single rcache_get drains the inv_q. */
    r = get(ptr, region_size);
    put(r);
    EXPECT_EQ(0u, inv_q_length());

    munmap(ptr, region_size);
}


class test_rcache_pfn : public ucs::test {
public:
    void test_pfn(void *address, unsigned page_num)
    {
        pfn_enum_t ctx;
        ucs_status_t status;

        ctx.page_num = page_num;
        status       = ucs_sys_enum_pfn((uintptr_t)address,
                                        page_num, enum_pfn_cb, &ctx);
        ASSERT_UCS_OK(status);
        /* we expect that we got exact page_num PFN calls */
        ASSERT_EQ(page_num, ctx.page.size());
        ASSERT_EQ(page_num, ctx.pfn.size());
    }

protected:
    typedef std::set<unsigned> page_set_t;
    typedef std::set<unsigned long> pfn_set_t;
    typedef struct {
        unsigned   page_num;
        page_set_t page;
        pfn_set_t  pfn;
    } pfn_enum_t;

    static void enum_pfn_cb(unsigned page_num, unsigned long pfn, void *ctx)
    {
        pfn_enum_t *data = (pfn_enum_t*)ctx;

        EXPECT_LT(page_num, data->page_num);
        /* we expect that every page will have a unique page_num and a
         * unique PFN */
        EXPECT_EQ(data->pfn.end(), data->pfn.find(pfn));
        EXPECT_EQ(data->page.end(), data->page.find(page_num));
        data->pfn.insert(pfn);
        data->page.insert(page_num);
    }
};

UCS_TEST_F(test_rcache_pfn, enum_pfn) {
    const size_t page_size = ucs_get_page_size();
    const int MAX_PAGE_NUM = RUNNING_ON_VALGRIND ? 16 :
                             /* 400Mb max buffer */
                             (400 * UCS_MBYTE / page_size);
    void *region;
    unsigned i;
    size_t len;
    unsigned long pfn;
    ucs_status_t status;

    /* stack page could not be mapped into zero region, if we get 0 here it
     * means the kernel does not provide PFNs */
    status = ucs_sys_get_pfn((uintptr_t)&pfn, 1, &pfn);
    ASSERT_UCS_OK(status);
    if (pfn == 0) {
        /* stack page could not be mapped into zero region */
        UCS_TEST_SKIP_R("PFN is not supported");
    }

    /* initialize stream here to avoid incorrect debug output */
    ucs::detail::message_stream ms("PAGES");

    for (i = 1; i <= MAX_PAGE_NUM; i *= 2) {
        len = page_size * i;
        ms << i << " ";
        region = mmap(NULL, len, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_TRUE(region != MAP_FAILED);
        memset(region, 0, len); /* ensure that pages are mapped */
        /* test region aligned by page size */
        test_pfn(region, i);
        if (i > 1) { /* test pfn on mid-of-page address */
            test_pfn(UCS_PTR_BYTE_OFFSET(region, page_size / 2), i - 1);
        }

        munmap(region, len);
    }
}
