/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>
#include <algorithm>

#include "ucp_datatype.h"

extern "C" {
#include <ucp/dt/dt.h>
#include <ucp/dt/datatype_iter.inl>
#include <ucp/core/ucp_rkey.h>
}

class test_ucp_dt_iov : public ucs::test {
protected:
    size_t calc_iov_offset(const ucp_dt_iov_t *iov, size_t iov_indx, size_t iov_offs) {
        size_t offset = iov_offs;
        for (size_t i = 0; i < iov_indx; ++i) {
            offset += iov[i].length;
        }
        return offset;
   }
};

UCS_TEST_F(test_ucp_dt_iov, seek)
{
    for (int count = 0; count < 100; ++count) {
        size_t iovcnt = (ucs::rand() % 20) + 1;
        std::vector<ucp_dt_iov_t> iov(iovcnt);

        size_t total_size = 0;
        for (size_t i = 0; i < iovcnt; ++i) {
            iov[i].length = (ucs::rand() % 1000) + 1;
            total_size   += iov[i].length;
        }

        ASSERT_EQ(total_size, calc_iov_offset(&iov[0], iovcnt, 0));

        size_t offset = 0;
        size_t iov_offs = 0, iov_indx = 0;
        for (int j = 0; j < 100; ++j) {
            size_t new_offset = ucs::rand() % total_size;
            ucp_dt_iov_seek(&iov[0], iovcnt,
                            (ptrdiff_t)new_offset - (ptrdiff_t)offset,
                            &iov_offs, &iov_indx);
            EXPECT_EQ(new_offset, calc_iov_offset(&iov[0], iov_indx, iov_offs));
            offset = new_offset;
        }
    }
};

class test_ucp_dt_iter : public ucs::test_with_param<ucp_datatype_t> {
protected:
    virtual void init() {
        ucp_params_t ctx_params;
        ctx_params.field_mask = UCP_PARAM_FIELD_FEATURES;
        ctx_params.features   = UCP_FEATURE_TAG;
        UCS_TEST_CREATE_HANDLE(ucp_context_h, m_ucph, ucp_cleanup, ucp_init,
                               &ctx_params, NULL);
    }

    virtual void cleanup() {
        m_ucph.reset();
    }

    void init_dt_iter(size_t size, bool is_pack)
    {
        m_dt_buffer.resize(size, 0);
        ucs::fill_random(m_dt_buffer);

        m_packed_buffer.resize(size, 0);
        ucs::fill_random(m_packed_buffer);

        size_t iovcnt;
        if (GetParam() == UCP_DATATYPE_IOV) {
            if (size == 0) {
                iovcnt = 0;
            } else {
                iovcnt = std::min(static_cast<size_t>((ucs::rand() % 20) + 1),
                                  m_dt_buffer.size());
            }
        } else {
            iovcnt = 1;
        }

        m_dt_desc.make(GetParam(), &m_dt_buffer[0], m_dt_buffer.size(), iovcnt);

        uint8_t sg_count;
        /* Pass empty param argument to disable memh initialization */
        ucp_request_param_t param = {};

        ucs_status_t status = ucp_datatype_iter_init(
                m_ucph.get(), m_dt_desc.buf(), m_dt_desc.count(),
                m_dt_desc.dt(), m_dt_buffer.size(), is_pack, &m_dt_iter,
                &sg_count, &param);
        ASSERT_UCS_OK(status);
        if (!UCP_DT_IS_GENERIC(GetParam())) {
            EXPECT_EQ(iovcnt, sg_count);
        }

        ucp_md_map_t md_map = m_ucph->reg_md_map[UCS_MEMORY_TYPE_HOST] &
                              m_ucph->cache_md_map[UCS_MEMORY_TYPE_HOST];
        status = ucp_datatype_iter_mem_reg(m_ucph, &m_dt_iter, md_map, 0,
                                           UINT_MAX);
        ASSERT_UCS_OK(status);

        UCS_STRING_BUFFER_ONSTACK(strb, 64);
        ucp_datatype_iter_str(&m_dt_iter, &strb);
        UCS_TEST_MESSAGE << ucs_string_buffer_cstr(&strb);
    }

    void finalize_dt_iter()
    {
        EXPECT_EQ(m_dt_buffer, m_packed_buffer);
        ucp_datatype_iter_cleanup(&m_dt_iter, 1, UINT_MAX);
    }

    size_t random_seg_size() const
    {
        return ucs::rand() % (m_dt_buffer.size() / 2);
    }

    void test_pack(size_t size)
    {
        init_dt_iter(size, true);

        while (!ucp_datatype_iter_is_end(&m_dt_iter)) {
            EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));
            size_t seg_size  = random_seg_size();
            void *packed_ptr = UCS_PTR_BYTE_OFFSET(&m_packed_buffer[0],
                                                   m_dt_iter.offset);
            /* TODO create non-NULL worker when using memtype */
            ucp_datatype_iter_t next_iter;
            ucp_datatype_iter_next_pack(&m_dt_iter, NULL, seg_size, &next_iter,
                                        packed_ptr);
            ucp_datatype_iter_copy_position(&m_dt_iter, &next_iter, UINT_MAX);
        }

        finalize_dt_iter();
    }

    void test_unpack(size_t size)
    {
        init_dt_iter(size, false);

        typedef std::vector< std::pair<size_t, size_t> > segment_vector_t;
        segment_vector_t segments;
        size_t offset = 0;
        while (offset < m_dt_buffer.size()) {
            size_t seg_size = ucs_min(random_seg_size(),
                                      m_dt_buffer.size() - offset);
            segments.push_back(std::make_pair(offset, seg_size));
            offset += seg_size;
        }
        std::random_shuffle(segments.begin(), segments.end(), ucs::rand_range);

        for (segment_vector_t::iterator it = segments.begin();
             it != segments.end(); ++it) {
            size_t offset    = it->first;
            void *packed_ptr = UCS_PTR_BYTE_OFFSET(&m_packed_buffer[0], offset);
            /* TODO create non-NULL worker when using memtype */
            ucp_datatype_iter_unpack(&m_dt_iter, NULL, it->second, offset,
                                     packed_ptr);
        }

        finalize_dt_iter();
    }

public:
    static std::vector<ucp_datatype_t> enum_dt_generic_params() {
        ucp_datatype_t datatype;
        ucs_status_t status;

        if (dt_gen == 0) {
            status = ucp_dt_create_generic(&ucp::test_dt_copy_ops, NULL, &datatype);
            if (status != UCS_OK) {
                return std::vector<ucp_datatype_t>();
            }

            /* keep global pointer to dt_gen to silence valgrind leak checker */
            dt_gen = ucp_dt_to_generic(datatype);
        }

        return std::vector<ucp_datatype_t>(1, ucp_dt_from_generic(dt_gen));
    }

private:
    static ucp_dt_generic_t   *dt_gen;
    ucs::handle<ucp_context_h> m_ucph;
    std::string                m_dt_buffer;
    std::string                m_packed_buffer;
    ucp::data_type_desc_t      m_dt_desc;
    ucp_datatype_iter_t        m_dt_iter;
};

ucp_dt_generic_t* test_ucp_dt_iter::dt_gen = 0;

UCS_TEST_P(test_ucp_dt_iter, datatype_query) {
    ucs_status_t status;
    ucp_datatype_t datatype           = GetParam();
    ucp_datatype_attr_t datatype_attr = {};
    datatype_attr.field_mask          = UCP_DATATYPE_ATTR_FIELD_PACKED_SIZE;

    switch (datatype & UCP_DATATYPE_CLASS_MASK) {
    case UCP_DATATYPE_CONTIG:
        status = ucp_dt_query(datatype, &datatype_attr);
        ASSERT_EQ(UCS_OK, status);
        EXPECT_GT(datatype_attr.packed_size, 0);
        break;
    case UCP_DATATYPE_GENERIC:
    {
        const size_t count        = 2;
        datatype_attr.count       = count;
        datatype_attr.field_mask |= UCP_DATATYPE_ATTR_FIELD_COUNT;

        int32_t buf[count]        = {1, 2};
        datatype_attr.buffer      = buf;
        datatype_attr.field_mask |= UCP_DATATYPE_ATTR_FIELD_BUFFER;

        status = ucp_dt_query(datatype, &datatype_attr);
        ASSERT_EQ(UCS_OK, status);
        EXPECT_GT(datatype_attr.packed_size, 0);
        break;
    }
    case UCP_DATATYPE_IOV:
    {
        const size_t count        = 2;
        datatype_attr.count       = count;
        datatype_attr.field_mask |= UCP_DATATYPE_ATTR_FIELD_COUNT;

        ucp_dt_iov_t buf[count]   = {{NULL, 8}, {NULL, 4}};
        datatype_attr.buffer      = buf;
        datatype_attr.field_mask |= UCP_DATATYPE_ATTR_FIELD_BUFFER;

        status = ucp_dt_query(datatype, &datatype_attr);
        ASSERT_EQ(UCS_OK, status);
        EXPECT_EQ(12, datatype_attr.packed_size);
        break;
    }
    default:
        break;
    }
}

UCS_TEST_P(test_ucp_dt_iter, pack_100b) {
    test_pack(100);
}

UCS_TEST_P(test_ucp_dt_iter, pack_0) {
    test_pack(0);
}

UCS_TEST_P(test_ucp_dt_iter, pack_1MB) {
    test_pack(UCS_MBYTE + (ucs::rand() % UCS_KBYTE));
}

UCS_TEST_P(test_ucp_dt_iter, unpack_100b) {
    test_unpack(100);
}

UCS_TEST_P(test_ucp_dt_iter, unpack_0) {
    test_unpack(0);
}

UCS_TEST_P(test_ucp_dt_iter, unpack_1MB) {
    test_unpack(UCS_MBYTE + (ucs::rand() % UCS_KBYTE));
}

INSTANTIATE_TEST_SUITE_P(contig, test_ucp_dt_iter,
                        testing::Values(ucp_dt_make_contig(1),
                                        ucp_dt_make_contig(8),
                                        ucp_dt_make_contig(39)));

INSTANTIATE_TEST_SUITE_P(iov, test_ucp_dt_iter,
                        testing::Values(ucp_dt_make_iov()));

INSTANTIATE_TEST_SUITE_P(generic, test_ucp_dt_iter,
                        testing::ValuesIn(test_ucp_dt_iter::enum_dt_generic_params()));

class test_ucp_dt_sgl : public ucs::test {
protected:
    virtual void init() {
        ucp_params_t ctx_params;
        ctx_params.field_mask = UCP_PARAM_FIELD_FEATURES;
        ctx_params.features   = UCP_FEATURE_RMA;
        UCS_TEST_CREATE_HANDLE(ucp_context_h, m_ucph, ucp_cleanup, ucp_init,
                               &ctx_params, NULL);
    }

    virtual void cleanup() {
        m_ucph.reset();
    }

    void init_sgl_iter(size_t count,
                       const std::vector<size_t> &lengths = {},
                       const std::vector<size_t> &counts  = {},
                       const std::vector<size_t> &strides = {})
    {
        ASSERT_TRUE(lengths.empty() || (lengths.size() == count));
        ASSERT_EQ(counts.size(), strides.size());

        m_buffers.resize(count);
        m_lengths.resize(count);
        m_remote_lengths.resize(count);
        m_remote_addrs.resize(count);
        m_rkeys.resize(count);
        m_counts  = counts;
        m_strides = strides;

        m_dummy_rkey           = {};
        m_dummy_rkey.cfg_index = 0;
#if ENABLE_PARAMS_CHECK
        m_dummy_rkey.ep        = nullptr;
#endif

        for (size_t i = 0; i < count; i++) {
            m_buffers[i]        = &m_buffers[i];
            m_lengths[i]        = lengths.empty() ? (i + 1) * 64 : lengths[i];
            m_remote_lengths[i] = m_lengths[i] *
                                  (counts.empty() ? 1 : counts[i]);
            m_remote_addrs[i]   = 0x1000 + i * 0x100;
            m_rkeys[i]          = &m_dummy_rkey;
        }

        m_local            = {};
        m_local.field_mask = UCP_DT_LOCAL_SGL_FIELD_BUFFERS |
                             UCP_DT_LOCAL_SGL_FIELD_LENGTHS;
        m_local.buffers    = m_buffers.data();
        m_local.lengths    = m_lengths.data();
        if (!counts.empty()) {
            m_local.field_mask |= UCP_DT_LOCAL_SGL_FIELD_COUNTS |
                                  UCP_DT_LOCAL_SGL_FIELD_STRIDES;
            m_local.counts      = m_counts.data();
            m_local.strides     = m_strides.data();
        }
        m_blocks = ucp_dt_sgl_local_blocks(&m_local);

        m_remote              = {};
        m_remote.field_mask   = UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                                UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                                UCP_DT_REMOTE_SGL_FIELD_RKEYS;
        m_remote.remote_addrs = m_remote_addrs.data();
        m_remote.lengths      = m_remote_lengths.data();
        m_remote.rkeys        = m_rkeys.data();

        ucp_request_param_t param = {};
        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE |
                             UCP_OP_ATTR_FIELD_REMOTE;
        param.datatype     = ucp_dt_make_sgl();
        param.remote       = &m_remote;

        ASSERT_UCS_OK(ucp_datatype_iter_sgl_init(m_ucph.get(), &m_dt_iter,
                                                 &m_local, &m_remote, count,
                                                 &param));

        m_next_iter   = {};
        m_buffer      = NULL;
        m_length      = 0;
        m_remote_addr = 0;
        m_elem_index  = 0;
    }

    size_t next_frags(size_t max_frag_count, size_t max_frag_length,
                      void **buffers, size_t *lengths, uint64_t *remote_addrs,
                      size_t *elem_indices, size_t min_frag = 0)
    {
        m_next_iter = {};
        return ucp_datatype_iter_next_sgl_frags(&m_dt_iter,
                                                m_remote_addrs.data(),
                                                &m_blocks, max_frag_count,
                                                max_frag_length, min_frag,
                                                &m_next_iter, buffers, lengths,
                                                remote_addrs, elem_indices);
    }

    size_t next_frag(size_t max_frag_length, size_t min_frag = 0)
    {
        return next_frags(1, max_frag_length, &m_buffer, &m_length,
                          &m_remote_addr, &m_elem_index, min_frag);
    }

    size_t next_batch(size_t max_frag_count, size_t max_frag_length)
    {
        m_desc_buffers.resize(max_frag_count);
        m_desc_lengths.resize(max_frag_count);
        m_desc_remote_addrs.resize(max_frag_count);
        m_desc_elem_indices.resize(max_frag_count);

        return next_frags(max_frag_count, max_frag_length,
                          m_desc_buffers.data(), m_desc_lengths.data(),
                          m_desc_remote_addrs.data(),
                          m_desc_elem_indices.data());
    }

    void check_next_iter(size_t next_offset, size_t next_frag_offset)
    {
        EXPECT_EQ(next_offset, m_next_iter.offset);
        EXPECT_EQ(next_frag_offset, m_next_iter.type.sgl.frag_offset);
    }

    void check_position(size_t offset, size_t frag_offset)
    {
        EXPECT_EQ(offset, m_dt_iter.offset);
        EXPECT_EQ(frag_offset, m_dt_iter.type.sgl.frag_offset);
        EXPECT_EQ((offset == 0) && (frag_offset == 0),
                  !!ucp_datatype_iter_is_begin(&m_dt_iter));
    }

    void start_partial_elem(size_t max_frag_length)
    {
        ASSERT_EQ(1u, next_frag(max_frag_length));
        advance();
        check_position(0, max_frag_length);
    }

    void check_frag(size_t elem_index, size_t frag_offset, size_t length,
                    size_t next_offset, size_t next_frag_offset)
    {
        EXPECT_EQ(elem_index, m_elem_index);
        EXPECT_EQ(length, m_length);
        EXPECT_EQ(UCS_PTR_BYTE_OFFSET(m_buffers[elem_index], frag_offset),
                  m_buffer);
        EXPECT_EQ(m_remote_addrs[elem_index] + frag_offset, m_remote_addr);
        check_next_iter(next_offset, next_frag_offset);
    }

    void check_desc(size_t desc_index, size_t elem_index, size_t frag_offset,
                    size_t length, size_t local_offset)
    {
        EXPECT_EQ(elem_index, m_desc_elem_indices[desc_index]);
        EXPECT_EQ(length, m_desc_lengths[desc_index]);
        EXPECT_EQ(UCS_PTR_BYTE_OFFSET(m_buffers[elem_index], local_offset),
                  m_desc_buffers[desc_index]);
        EXPECT_EQ(m_remote_addrs[elem_index] + frag_offset,
                  m_desc_remote_addrs[desc_index]);
    }

    void check_desc(size_t desc_index, size_t elem_index, size_t frag_offset,
                    size_t length)
    {
        check_desc(desc_index, elem_index, frag_offset, length, frag_offset);
    }

    void advance()
    {
        ucp_datatype_iter_copy_position(&m_dt_iter, &m_next_iter,
                                        UCS_BIT(UCP_DATATYPE_SGL));
    }

private:
    std::vector<ucp_rkey_h>    m_rkeys;
    ucp_rkey_t                 m_dummy_rkey;
    ucp_dt_local_sgl_t         m_local;
    ucp_dt_remote_sgl_t        m_remote;

protected:
    ucs::handle<ucp_context_h> m_ucph;
    std::vector<void*>         m_buffers;
    std::vector<size_t>        m_lengths;
    std::vector<size_t>        m_remote_lengths;
    std::vector<size_t>        m_counts;
    std::vector<size_t>        m_strides;
    ucp_dt_sgl_blocks_t        m_blocks;
    std::vector<uint64_t>      m_remote_addrs;
    ucp_datatype_iter_t        m_dt_iter;
    ucp_datatype_iter_t        m_next_iter;
    void                       *m_buffer;
    size_t                     m_length;
    uint64_t                   m_remote_addr;
    size_t                     m_elem_index;
    std::vector<void*>         m_desc_buffers;
    std::vector<size_t>        m_desc_lengths;
    std::vector<uint64_t>      m_desc_remote_addrs;
    std::vector<size_t>        m_desc_elem_indices;
};

UCS_TEST_F(test_ucp_dt_sgl, mem_reg_provided_memh_missing_md) {
    static constexpr size_t NUM_ELEMS = 2;
    static constexpr size_t LENGTH    = UCS_KBYTE;
    static constexpr unsigned FLAGS   = UCT_MD_MEM_ACCESS_RMA;

    ucp_md_map_t cache_md_map = m_ucph->cache_md_map[UCS_MEMORY_TYPE_HOST];
    if (ucs_popcount(cache_md_map) < 2) {
        UCS_TEST_SKIP_R("need at least 2 cacheable memory domains");
    }

    /* Restricting md_map requires ucp_memh_get(), so these aren't user memhs */
    ucp_md_index_t md_index = ucs_ffs64(cache_md_map);
    ucp_md_map_t reg_md_map = cache_md_map & ~UCS_BIT(md_index);
    std::vector<std::vector<uint8_t>> data(NUM_ELEMS,
                                           std::vector<uint8_t>(LENGTH));
    std::vector<void*> buffers(NUM_ELEMS);
    std::vector<size_t> lengths(NUM_ELEMS, LENGTH);
    std::vector<ucp_mem_h> memhs(NUM_ELEMS);

    for (size_t i = 0; i < NUM_ELEMS; ++i) {
        buffers[i] = data[i].data();
        ASSERT_UCS_OK(ucp_memh_get(m_ucph, buffers[i], LENGTH,
                                   UCS_MEMORY_TYPE_HOST, reg_md_map, FLAGS,
                                   "test_sgl_memh", &memhs[i]));
        ASSERT_FALSE(memhs[i]->md_map & UCS_BIT(md_index));
    }

    ucp_datatype_iter_t dt_iter  = {};
    dt_iter.dt_class             = UCP_DATATYPE_SGL;
    dt_iter.length               = NUM_ELEMS;
    dt_iter.offset               = 0;
    dt_iter.type.sgl.buffers     = buffers.data();
    dt_iter.type.sgl.lengths     = lengths.data();
    dt_iter.type.sgl.memhs       = memhs.data();
    dt_iter.type.sgl.frag_offset = 0;
    ucp_memory_info_set_host(&dt_iter.mem_info);

    EXPECT_UCS_OK(ucp_datatype_iter_sgl_mem_reg(m_ucph, &dt_iter, NULL,
                                                UCS_BIT(md_index), FLAGS));

    for (size_t i = 0; i < NUM_ELEMS; ++i) {
        EXPECT_TRUE(memhs[i]->md_map & UCS_BIT(md_index));
        EXPECT_TRUE(memhs[i]->uct[md_index] != UCT_MEM_HANDLE_NULL);
        ucp_memh_put(memhs[i]);
    }
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_chunked) {
    static constexpr size_t NUM_ELEMS    = 10;
    static constexpr size_t MAX_PER_STEP = 3;

    init_sgl_iter(NUM_ELEMS);

    size_t total_advanced = 0;
    while (!ucp_datatype_iter_is_end(&m_dt_iter)) {
        size_t advanced = next_batch(MAX_PER_STEP, SIZE_MAX);
        EXPECT_LE(advanced, MAX_PER_STEP);
        EXPECT_GT(advanced, 0u);
        total_advanced += advanced;
        advance();
    }

    EXPECT_EQ(NUM_ELEMS, total_advanced);
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_single_step) {
    static constexpr size_t counts[] = {1, 5, 10};
    for (size_t count : counts) {
        init_sgl_iter(count);

        EXPECT_EQ(count, next_batch(count, SIZE_MAX));
        advance();
        EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
    }
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_one_by_one) {
    static constexpr size_t NUM_ELEMS = 5;

    init_sgl_iter(NUM_ELEMS);

    for (size_t i = 0; i < NUM_ELEMS; i++) {
        EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));
        EXPECT_EQ(1u, next_frag(SIZE_MAX));
        check_frag(i, 0, m_lengths[i], i + 1, 0);
        advance();
        check_position(i + 1, 0);
    }

    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag) {
    static constexpr size_t NUM_ELEMS = 5;
    static constexpr size_t MAX_FRAG  = 64;
    static constexpr size_t MAX_COUNT = 3;

    init_sgl_iter(NUM_ELEMS);

    std::vector<size_t> elem_progress(NUM_ELEMS);

    while (!ucp_datatype_iter_is_end(&m_dt_iter)) {
        size_t desc_count = next_batch(MAX_COUNT, MAX_FRAG);

        EXPECT_GT(desc_count, 0u);
        EXPECT_LE(desc_count, MAX_COUNT);

        for (size_t n = 0; n < desc_count; n++) {
            size_t idx = m_desc_elem_indices[n];
            ASSERT_LT(idx, NUM_ELEMS);

            EXPECT_LE(m_desc_lengths[n], MAX_FRAG);
            EXPECT_GT(m_desc_lengths[n], 0u);
            check_desc(n, idx, elem_progress[idx], m_desc_lengths[n]);

            elem_progress[idx] += m_desc_lengths[n];
            EXPECT_LE(elem_progress[idx], m_lengths[idx]);
        }

        advance();
    }

    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));

    for (size_t i = 0; i < NUM_ELEMS; i++) {
        EXPECT_EQ(m_lengths[i], elem_progress[i]);
    }
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_offset) {
    static constexpr size_t MAX_FRAG = 32;

    init_sgl_iter(1, {96});

    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(0, 0, MAX_FRAG, 0, MAX_FRAG);

    advance();
    check_position(0, MAX_FRAG);

    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(0, MAX_FRAG, MAX_FRAG, 0, 2 * MAX_FRAG);

    advance();
    check_position(0, 2 * MAX_FRAG);

    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(0, 2 * MAX_FRAG, MAX_FRAG, 1, 0);

    advance();
    check_position(1, 0);
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_min_frag) {
    static constexpr size_t MIN_FRAG = 65;

    init_sgl_iter(1, {300});

    EXPECT_EQ(1u, next_frag(256, MIN_FRAG));
    check_frag(0, 0, 300 - MIN_FRAG, 0, 300 - MIN_FRAG);
    advance();

    EXPECT_EQ(1u, next_frag(256, MIN_FRAG));
    check_frag(0, 300 - MIN_FRAG, MIN_FRAG, 1, 0);
    advance();
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_min_frag_limit) {
    static constexpr size_t MIN_FRAG = 65;

    init_sgl_iter(1, {1000});

    EXPECT_EQ(1u, next_frag(10, MIN_FRAG));
    check_frag(0, 0, MIN_FRAG, 0, MIN_FRAG);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_min_frag_no_cut) {
    static constexpr size_t MIN_FRAG = 65;

    init_sgl_iter(1, {100});

    EXPECT_EQ(1u, next_frag(50, MIN_FRAG));
    check_frag(0, 0, 100, 1, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_skip_zero_length) {
    init_sgl_iter(3, {64, 0, 32});

    EXPECT_EQ(1u, next_frag(SIZE_MAX));
    check_frag(0, 0, 64, 1, 0);
    advance();

    EXPECT_EQ(1u, next_frag(SIZE_MAX));
    check_frag(2, 0, 32, 3, 0);
    advance();
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_zero_length) {
    static constexpr size_t MAX_FRAG = 32;

    init_sgl_iter(5, {0, 96, 0, 32, 0});

    /* Leading zero-length element is skipped */
    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(1, 0, MAX_FRAG, 1, MAX_FRAG);
    advance();

    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(1, MAX_FRAG, MAX_FRAG, 1, 2 * MAX_FRAG);
    advance();

    /* The last fragment leaves the iterator on the zero-length element */
    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(1, 2 * MAX_FRAG, MAX_FRAG, 2, 0);
    advance();
    EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));

    /* Zero-length element between fragmented and whole elements is skipped */
    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(3, 0, MAX_FRAG, 4, 0);
    advance();
    EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));

    /* Trailing zero-length element produces no descriptor */
    EXPECT_EQ(0u, next_frag(MAX_FRAG));
    check_next_iter(5, 0);
    advance();
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_next_frag_mixed_lengths) {
    static constexpr size_t MAX_TOTAL = 32;
    static constexpr size_t MAX_COUNT = 2;

    init_sgl_iter(3, {16, 80, 16});

    /* A whole element is batched with a part of the next one */
    ASSERT_EQ(2u, next_batch(MAX_COUNT, MAX_TOTAL));
    check_desc(0, 0, 0, 16);
    check_desc(1, 1, 0, 16);
    check_next_iter(1, 16);
    advance();

    ASSERT_EQ(1u, next_batch(MAX_COUNT, MAX_TOTAL));
    check_desc(0, 1, 16, MAX_TOTAL);
    check_next_iter(1, 16 + MAX_TOTAL);
    advance();

    /* The fragment ends exactly at the end of the element */
    ASSERT_EQ(1u, next_batch(MAX_COUNT, MAX_TOTAL));
    check_desc(0, 1, 48, MAX_TOTAL);
    check_next_iter(2, 0);
    advance();

    ASSERT_EQ(1u, next_batch(MAX_COUNT, MAX_TOTAL));
    check_desc(0, 2, 0, 16);
    check_next_iter(3, 0);
    advance();
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_blocks) {
    static constexpr size_t LENGTH = 64;
    static constexpr size_t COUNT  = 4;
    static constexpr size_t STRIDE = 256;

    init_sgl_iter(1, {LENGTH}, {COUNT}, {STRIDE});

    ASSERT_EQ(COUNT, next_batch(2 * COUNT, SIZE_MAX));
    for (size_t i = 0; i < COUNT; i++) {
        check_desc(i, 0, i * LENGTH, LENGTH, i * STRIDE);
    }
    check_next_iter(1, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_max_count) {
    init_sgl_iter(1, {64}, {4}, {256});

    ASSERT_EQ(3u, next_batch(3, SIZE_MAX));
    check_desc(2, 0, 128, 64, 512);
    check_next_iter(0, 192);
    advance();

    ASSERT_EQ(1u, next_batch(3, SIZE_MAX));
    check_desc(0, 0, 192, 64, 768);
    check_next_iter(1, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_frag_in_block) {
    static constexpr size_t MAX_TOTAL = 96;

    init_sgl_iter(1, {64}, {3}, {256});

    ASSERT_EQ(2u, next_batch(4, MAX_TOTAL));
    check_desc(0, 0, 0, 64, 0);
    check_desc(1, 0, 64, 32, 256);
    check_next_iter(0, MAX_TOTAL);
    advance();

    ASSERT_EQ(2u, next_batch(4, MAX_TOTAL));
    check_desc(0, 0, 96, 32, 288);
    check_desc(1, 0, 128, 64, 512);
    check_next_iter(1, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_min_frag) {
    static constexpr size_t MIN_FRAG = 65;

    init_sgl_iter(1, {300}, {2}, {512});

    EXPECT_EQ(1u, next_frag(256, MIN_FRAG));
    check_frag(0, 0, 300 - MIN_FRAG, 0, 300 - MIN_FRAG);
    advance();

    /* The rest of the first block is not merged with the second block */
    ASSERT_EQ(1u, next_frag(256, MIN_FRAG));
    check_frag(0, 300 - MIN_FRAG, MIN_FRAG, 0, 300);
    advance();

    ASSERT_EQ(1u, next_frag(256, MIN_FRAG));
    EXPECT_EQ(UCS_PTR_BYTE_OFFSET(m_buffers[0], 512), m_buffer);
    EXPECT_EQ(m_remote_addrs[0] + 300, m_remote_addr);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_after_empty) {
    init_sgl_iter(4, {0, 64, 32, 16}, {1, 0, 2, 1}, {0, 64, 100, 0});

    ASSERT_EQ(3u, next_batch(4, SIZE_MAX));
    check_desc(0, 2, 0, 32, 0);
    check_desc(1, 2, 32, 32, 100);
    check_desc(2, 3, 0, 16);
    check_next_iter(4, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, iter_strided_tight) {
    init_sgl_iter(1, {64}, {4}, {64});

    ASSERT_EQ(1u, next_batch(4, SIZE_MAX));
    check_desc(0, 0, 0, 256);
    check_next_iter(1, 0);
}

UCS_TEST_F(test_ucp_dt_sgl, mem_reg_strided) {
    static constexpr size_t LENGTH = 64;
    static constexpr size_t COUNT  = 4;
    static constexpr size_t STRIDE = 64 * UCS_KBYTE;
    static constexpr size_t SPAN   = ((COUNT - 1) * STRIDE) + LENGTH;

    ucp_md_map_t md_map = m_ucph->cache_md_map[UCS_MEMORY_TYPE_HOST];
    if (md_map == 0) {
        UCS_TEST_SKIP_R("no cacheable memory domain");
    }

    std::vector<uint8_t> data(SPAN);
    init_sgl_iter(1, {LENGTH}, {COUNT}, {STRIDE});
    m_buffers[0] = data.data();

    ASSERT_UCS_OK(ucp_datatype_iter_sgl_mem_reg(m_ucph, &m_dt_iter, &m_blocks,
                                                md_map, UCT_MD_MEM_ACCESS_RMA));
    EXPECT_TRUE(ucp_memh_is_buffer_in_range(m_dt_iter.type.sgl.memhs[0],
                                            data.data(), SPAN));
    ucp_datatype_iter_mem_dereg(&m_dt_iter, UCS_BIT(UCP_DATATYPE_SGL));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_seek) {
    static constexpr size_t MAX_FRAG = 32;

    init_sgl_iter(2, {96, 64});
    start_partial_elem(MAX_FRAG);

    ucp_datatype_iter_seek(&m_dt_iter, 1, UCS_BIT(UCP_DATATYPE_SGL));
    check_position(1, 0);
    EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));

    EXPECT_EQ(1u, next_frag(MAX_FRAG));
    check_frag(1, 0, MAX_FRAG, 1, MAX_FRAG);

    ucp_datatype_iter_seek(&m_dt_iter, 2, UCS_BIT(UCP_DATATYPE_SGL));
    check_position(2, 0);
    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
}

UCS_TEST_F(test_ucp_dt_sgl, iter_rewind) {
    static constexpr size_t MAX_FRAG = 32;

    init_sgl_iter(2, {96, 64});
    start_partial_elem(MAX_FRAG);

    ucp_datatype_iter_rewind(&m_dt_iter, UCS_BIT(UCP_DATATYPE_SGL));
    check_position(0, 0);
    EXPECT_FALSE(ucp_datatype_iter_is_end(&m_dt_iter));

    std::vector<size_t> elem_progress(2);
    while (!ucp_datatype_iter_is_end(&m_dt_iter)) {
        ASSERT_EQ(1u, next_frag(MAX_FRAG));
        ASSERT_LT(m_elem_index, m_buffers.size());
        EXPECT_EQ(UCS_PTR_BYTE_OFFSET(m_buffers[m_elem_index],
                                      elem_progress[m_elem_index]),
                  m_buffer);
        elem_progress[m_elem_index] += m_length;
        advance();
    }

    EXPECT_EQ(96u, elem_progress[0]);
    EXPECT_EQ(64u, elem_progress[1]);
}

UCS_TEST_F(test_ucp_dt_sgl, init_zero_count) {
    init_sgl_iter(0);

    EXPECT_TRUE(ucp_datatype_iter_is_end(&m_dt_iter));
    EXPECT_EQ(UCS_MEMORY_TYPE_HOST, m_dt_iter.mem_info.type);
    EXPECT_EQ(UCS_SYS_DEVICE_ID_UNKNOWN, m_dt_iter.mem_info.sys_dev);
}
