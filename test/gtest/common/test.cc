/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (c) Devin Huang, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include "test.h"
#include "mem_buffer.h"

#include <ucs/config/parser.h>
#include <ucs/config/global_opts.h>
#include <ucs/stats/stats.h>
#include <ucs/sys/sys.h>

#include <fnmatch.h>

namespace ucs {

constexpr size_t TOTAL_FD_INCREASE_THRESHOLD = 2;

pthread_mutex_t test_base::m_logger_mutex = PTHREAD_MUTEX_INITIALIZER;
unsigned test_base::m_total_warnings = 0;
unsigned test_base::m_total_errors   = 0;
std::vector<std::string> test_base::m_errors;
std::vector<std::string> test_base::m_warnings;
std::vector<std::string> test_base::m_first_warns_and_errors;
std::set<int> test_base::m_prev_open_fds;
size_t test_base::m_total_fd_increases = 0;

/* Probe both calls before tests that require a working pidfd import path. */
bool test_base::has_pidfd_getfd()
{
#ifdef UCS_SYS_PIDFD_GETFD
    int pidfd = syscall(UCS_SYS_PIDFD_OPEN, getpid(), 0);
    int fd, err;

    if (pidfd < 0) {
        if (errno == ENOSYS) {
            return false;
        }
        if (errno == EPERM) {
            UCS_TEST_SKIP_R(std::string("pidfd_open: ") + strerror(errno));
        }
        UCS_TEST_ABORT("pidfd_open: " << strerror(errno));
    }

    fd  = syscall(UCS_SYS_PIDFD_GETFD, pidfd, pidfd, 0);
    err = errno;
    close(pidfd);
    if (fd < 0) {
        if (err == ENOSYS) {
            return false;
        }
        if (err == EPERM) {
            UCS_TEST_SKIP_R(std::string("pidfd_getfd: ") + strerror(err));
        }
        UCS_TEST_ABORT("pidfd_getfd: " << strerror(err));
    }
    close(fd);
    return true;
#else
    return false;
#endif
}

test_base::test_base() :
    m_state(NEW),
    m_initialized(false),
    m_num_threads(1),
    m_num_valgrind_errors_before(0),
    m_num_errors_before(0),
    m_num_warnings_before(0),
    m_num_log_handlers_before(0)
{
    push_config();
}

test_base::~test_base() {
    while (!m_config_stack.empty()) {
        pop_config();
    }

    check_fd_leaks();

    ucs_assertv_always(m_state == FINISHED ||
                       m_state == SKIPPED ||
                       m_state == NEW ||
                       m_state == INITIALIZING ||
                       m_state == ABORTED,
                       "state=%d", m_state);
}

static bool is_path_matched(const std::string &path,
                            const std::vector<std::string> &patterns)
{
    for (const auto &pattern : patterns) {
        if (fnmatch(pattern.c_str(), path.c_str(), 0) == 0) {
            return true;
        }
    }
    return false;
}

bool test_base::is_open_file_whitelisted(const std::string &path) const
{
    /* fd targets for external libraries (rdma-core, CUDA driver, etc.) */
    static const std::vector<std::string> targets_whitelist = {
        "/dev/infiniband/uverbs*",
        "*anon_inode:\\[infinibandevent\\]",
        "/dev/nvidia*",
        "/proc/*/pagemap",
    };

    return is_path_matched(path, targets_whitelist);
}

bool test_base::is_cuda_ctx_file(const std::string &path) const
{
    /* Besides /dev/nvidia*, the CUDA driver opens eventfds and pipes when it
     * creates a context, and keeps them open until the context is destroyed */
    static const std::vector<std::string> targets = {
        "anon_inode:\\[eventfd\\]",
        "pipe:*",
    };

    return is_path_matched(path, targets);
}

/* Compare open file descriptors against the previous test's post-cleanup
 * state via set-difference. New fds whose targets match the whitelist
 * (e.g. from external libraries) are logged but not counted as leaks, as
 * well as new eventfds and pipes when the test also opened new /dev/nvidia*
 * fds, as the CUDA driver does when it creates a context. Other new fds
 * increment a total-increase counter and trigger a failure once
 * TOTAL_FD_INCREASE_THRESHOLD is reached. */
void test_base::check_fd_leaks()
{
    std::set<int> open_fds = get_open_fds();

    if (!m_prev_open_fds.empty()) {
        std::vector<std::pair<int, std::string>> new_fds;
        std::stringstream ss;
        size_t num_leaked      = 0;
        size_t num_whitelisted = 0;
        bool new_cuda_ctx      = false;
        const std::string padding(13, ' ');

        for (const int fd : open_fds) {
            if (m_prev_open_fds.find(fd) == m_prev_open_fds.end()) {
                new_fds.emplace_back(fd, readlink_proc_fd(fd));
                if (is_path_matched(new_fds.back().second, {"/dev/nvidia*"})) {
                    new_cuda_ctx = true;
                }
            }
        }

        for (const auto &new_fd : new_fds) {
            ss << "\n" << padding << "  fd " << new_fd.first << " -> "
               << new_fd.second;
            if (is_open_file_whitelisted(new_fd.second)) {
                ss << " (whitelisted)";
                ++num_whitelisted;
            } else if (new_cuda_ctx && is_cuda_ctx_file(new_fd.second)) {
                ss << " (new CUDA context)";
                ++num_whitelisted;
            } else {
                ++num_leaked;
            }
        }

        if (num_leaked > 0) {
            ++m_total_fd_increases;

            ss << "\n"
               << padding << "total open fds: " << open_fds.size() << "\n"
               << padding << "total fd increases: " << m_total_fd_increases
               << "\n";

            UCS_TEST_MESSAGE << "new open fds (" << num_leaked << " leaked, "
                             << num_whitelisted << " whitelisted):" << ss.str();

            if (m_total_fd_increases >= TOTAL_FD_INCREASE_THRESHOLD) {
                ADD_FAILURE()
                        << "fd leaks detected in " << m_total_fd_increases
                        << " tests (threshold: " << TOTAL_FD_INCREASE_THRESHOLD
                        << ")";
            }
        }
    }

    m_prev_open_fds = std::move(open_fds);
}

void test_base::set_num_threads(unsigned num_threads) {
    if (m_state == SKIPPED) {
        return;
    } else if (m_state != NEW) {
        GTEST_FAIL() << "Cannot modify number of threads after test is started, "
                     << "it must be done in the constructor.";
    }
    m_num_threads = num_threads;
}

unsigned test_base::num_threads() const {
    return m_num_threads;
}

void test_base::set_config(const std::string& config_str)
{
    std::string::size_type pos = config_str.find("=");
    modify_config_mode_t mode;
    std::string name, value;

    if (config_str == "") {
        return;
    }

    if (pos == std::string::npos) {
        name  = config_str;
        value = "";
    } else {
        name  = config_str.substr(0, pos);
        value = config_str.substr(pos + 1);
    }

    mode = FAIL_IF_NOT_EXIST;

    /*
     * What happens if NAME is not a valid configuration key?
     * - "NAME=VALUE"   : fail the test
     * - "NAME?=VALUE"  : set UCX_NAME environment variable
     * - "NAME~=VALUE"  : skip the test
     */
    if (name.length() > 0) {
        char modifier = name.at(name.length() - 1);
        bool valid_modifier;
        switch (modifier) {
        case '?':
            mode           = SETENV_IF_NOT_EXIST;
            valid_modifier = true;
            break;
        case '~':
            mode           = SKIP_IF_NOT_EXIST;
            valid_modifier = true;
            break;
        default:
            valid_modifier = false;
            break;
        }
        if (valid_modifier) {
            name = name.substr(0, name.length() - 1);
        }
    }

    modify_config(name, value, mode);
}

void test_base::modify_config(const std::string& name,
                              const std::string& value,
                              modify_config_mode_t mode)
{
    ucs_status_t status = ucs_global_opts_set_value(name.c_str(),
                                                    value.c_str());
    if (status == UCS_ERR_NO_ELEM) {
        switch (mode) {
        case FAIL_IF_NOT_EXIST:
            UCS_TEST_ABORT("Invalid UCS configuration for " << name << " : "
                    << value << ", error message: "
                    << ucs_status_string(status) << "(" << status << ")");
        case SETENV_IF_NOT_EXIST:
            m_env_stack.push_back(new scoped_setenv(("UCX_" + name).c_str(),
                                                    value.c_str()));
            break;
        case SKIP_IF_NOT_EXIST:
            UCS_TEST_SKIP_R(name + " is not a valid configuration");
        case IGNORE_IF_NOT_EXIST:
            break;
        }
    } else {
        ASSERT_UCS_OK(status);
    }
}

void test_base::push_config()
{
    ucs_global_opts_t new_opts;
    /* save current options to the vector
     * it is important to keep the first original global options at the first
     * vector element to release it at the end. Otherwise, memtrack will not work
     */
    m_config_stack.push_back(ucs_global_opts);
    ucs_global_opts_clone(&new_opts);
    ucs_global_opts = new_opts;
}

void test_base::pop_config()
{
    ucs_global_opts_release();
    ucs_global_opts = m_config_stack.back();
    m_config_stack.pop_back();
}

void test_base::stats_activate()
{
#ifdef ENABLE_STATS
    ucs_stats_cleanup();
    push_config();
    modify_config("STATS_DEST",    "file:/dev/null");
    modify_config("STATS_TRIGGER", "exit");
    ucs_stats_init();
    ASSERT_TRUE(ucs_stats_is_active());
#endif
}

void test_base::stats_restore()
{
#ifdef ENABLE_STATS
    ucs_stats_cleanup();
    pop_config();
    ucs_stats_init();
#endif
}

ucs_log_func_rc_t
test_base::count_warns_logger(const char *file, unsigned line, const char *function,
                              ucs_log_level_t level,
                              const ucs_log_component_config_t *comp_conf,
                              const char *message, va_list ap)
{
    pthread_mutex_lock(&m_logger_mutex);
    if (level == UCS_LOG_LEVEL_ERROR) {
        ++m_total_errors;
    } else if (level == UCS_LOG_LEVEL_WARN) {
        ++m_total_warnings;
    }
    if ((level <= UCS_LOG_LEVEL_WARN) &&
        (m_first_warns_and_errors.size() < 5)) {
        /* Save the first few errors/warnings which cause the test to fail */
        va_list ap2;
        va_copy(ap2, ap);
        std::stringstream ss;
        ss << file << ":" << line << " " << format_message(message, ap2);
        va_end(ap2);
        m_first_warns_and_errors.push_back(ss.str());
    }
    pthread_mutex_unlock(&m_logger_mutex);
    return UCS_LOG_FUNC_RC_CONTINUE;
}

std::string test_base::format_message(const char *message, va_list ap)
{
    const size_t buffer_size = ucs_log_get_buffer_size();
    std::string buf(buffer_size, '\0');
    vsnprintf(&buf[0], buffer_size, message, ap);
    buf.resize(strlen(buf.c_str()));
    return buf;
}

void test_base::push_debug_message_with_limit(std::vector<std::string>& vec,
                                              const std::string& message,
                                              const size_t limit) {
    if (vec.size() >= limit) {
        UCS_TEST_ABORT("aborting after " + ucs::to_string(vec.size()) +
                       " error messages (" + message + ")");
    }

    vec.push_back(message);
}

ucs_log_func_rc_t
test_base::common_logger(ucs_log_level_t log_level_to_handle, bool print,
                         std::vector<std::string> &messages_vec, size_t limit,
                         const char *file, unsigned line, const char *function,
                         ucs_log_level_t level,
                         const ucs_log_component_config_t *comp_conf,
                         const char *message, va_list ap)
{
    if (level != log_level_to_handle) {
        return UCS_LOG_FUNC_RC_CONTINUE;
    }

    // dump the formatted message to a stringstream
    va_list ap2;
    va_copy(ap2, ap);
    std::istringstream iss(format_message(message, ap2));
    va_end(ap2);

    // save each line of the message to messages_vec, and print it if reqeusted
    pthread_mutex_lock(&m_logger_mutex);
    std::string message_line;
    while (getline(iss, message_line, '\n')) {
        push_debug_message_with_limit(messages_vec, message_line, limit);
        if (print) {
            UCS_TEST_MESSAGE << "< " << message_line << " >";
        }
    }
    pthread_mutex_unlock(&m_logger_mutex);

    // if the message was not printed, pass it to default handler in debug level
    if (!print) {
        ucs_log_default_handler(file, line, function, UCS_LOG_LEVEL_DEBUG,
                                comp_conf, message, ap);
    }

    return UCS_LOG_FUNC_RC_STOP;
}

ucs_log_func_rc_t
test_base::hide_errors_logger(const char *file, unsigned line,
                              const char *function, ucs_log_level_t level,
                              const ucs_log_component_config_t *comp_conf,
                              const char *message, va_list ap)
{
    return common_logger(UCS_LOG_LEVEL_ERROR, false, m_errors,
                         std::numeric_limits<size_t>::max(), file, line,
                         function, level, comp_conf, message, ap);
}

ucs_log_func_rc_t
test_base::hide_warns_logger(const char *file, unsigned line,
                             const char *function, ucs_log_level_t level,
                             const ucs_log_component_config_t *comp_conf,
                             const char *message, va_list ap)
{
    return common_logger(UCS_LOG_LEVEL_WARN, false, m_warnings,
                         std::numeric_limits<size_t>::max(), file, line,
                         function, level, comp_conf, message, ap);
}

ucs_log_func_rc_t
test_base::wrap_errors_logger(const char *file, unsigned line,
                              const char *function, ucs_log_level_t level,
                              const ucs_log_component_config_t *comp_conf,
                              const char *message, va_list ap)
{
    return common_logger(UCS_LOG_LEVEL_ERROR, true, m_errors, 1000, file, line,
                         function, level, comp_conf, message, ap);
}

ucs_log_func_rc_t
test_base::wrap_warns_logger(const char *file, unsigned line,
                             const char *function, ucs_log_level_t level,
                             const ucs_log_component_config_t *comp_conf,
                             const char *message, va_list ap)
{
    return common_logger(UCS_LOG_LEVEL_WARN, true, m_warnings, 1000, file, line,
                         function, level, comp_conf, message, ap);
}


unsigned test_base::num_errors()
{
    return m_total_errors - m_num_errors_before;
}

unsigned test_base::num_warnings()
{
    return m_total_warnings - m_num_warnings_before;
}

void test_base::SetUpProxy() {
    m_num_valgrind_errors_before = VALGRIND_COUNT_ERRORS;
    m_num_warnings_before        = m_total_warnings;
    m_num_errors_before          = m_total_errors;

    m_errors.clear();
    m_warnings.clear();
    m_first_warns_and_errors.clear();
    m_num_log_handlers_before = ucs_log_num_handlers();

    ucs_log_push_handler(count_warns_logger);

    if (m_state == SKIPPED) {
        return;
    }

    ucs_assert(m_state == NEW);
    try {
        check_skip_test();
        m_state = INITIALIZING;
        init();
        m_initialized = true;
        m_state       = RUNNING;
    } catch (test_skip_exception& e) {
        skipped(e);
    } catch (test_abort_exception&) {
        m_state = ABORTED;
    }
}

void test_base::TearDownProxy() {
    ucs_assertv_always(m_state == FINISHED ||
                       m_state == SKIPPED ||
                       m_state == ABORTED,
                       "state=%d", m_state);

    watchdog_signal();

    if (m_initialized) {
        cleanup();
    }

    /* A device left current by this test would silently change the behavior
     * of later tests, so restore it and fail this test instead */
    mem_buffer::check_and_restore_device_context();

    m_errors.clear();

    ucs_assert(ucs_log_get_current_indent() == 0);
    if (ucs_log_num_handlers() > m_num_log_handlers_before) {
        ucs_log_pop_handler();
    }

    unsigned num_not_removed = ucs_log_num_handlers() - m_num_log_handlers_before;
    if (num_not_removed != 0) {
         ADD_FAILURE() << num_not_removed << " log handlers were not removed";
    }

    int num_valgrind_errors = VALGRIND_COUNT_ERRORS - m_num_valgrind_errors_before;
    if (num_valgrind_errors > 0) {
        ADD_FAILURE() << "Got " << num_valgrind_errors << " valgrind errors during the test";
    }
    if ((num_errors() > 0) || (num_warnings() > 0)) {
        ADD_FAILURE() << "Got " << num_errors() << " errors "
                      << "and " << num_warnings() << " warnings "
                      << "during the test";
        for (size_t i = 0; i < m_first_warns_and_errors.size(); ++i) {
            UCS_TEST_MESSAGE << "< " << m_first_warns_and_errors[i] << " >";
        }
    }
}

void test_base::run()
{
    if (num_threads() == 1) {
        test_body();
    } else {
        pthread_t threads[num_threads()];
        pthread_barrier_init(&m_barrier, NULL, num_threads());
        for (unsigned i = 0; i < num_threads(); ++i) {
            pthread_create(&threads[i], NULL, thread_func, reinterpret_cast<void*>(this));
        }
        for (unsigned i = 0; i < num_threads(); ++i) {
            void *retval;
            pthread_join(threads[i], &retval);
        }
        pthread_barrier_destroy(&m_barrier);
    }
}

void *test_base::thread_func(void *arg)
{
    test_base *self = reinterpret_cast<test_base*>(arg);
    self->barrier(); /* Let all threads start in the same time */
    self->test_body();
    return NULL;
}

void test_base::TestBodyProxy() {
    if (m_state == RUNNING) {
        try {
            run();
            m_state = FINISHED;
        } catch (test_skip_exception& e) {
            skipped(e);
        } catch (test_abort_exception&) {
            m_state = ABORTED;
        } catch (exit_exception& e) {
            if (RUNNING_ON_VALGRIND) {
                /* When running with valgrind, exec true/false instead of just
                 * exiting, to avoid warnings about memory leaks of objects
                 * allocated inside gtest run loop.
                 */
                const char *program = e.failed() ? "false" : "true";
                execlp(program, program, NULL);
            }

            /* If not running on valgrind / execp failed, use exit() */
            exit(e.failed() ? 1 : 0);
        } catch (...) {
            m_state = ABORTED;
            throw;
        }
    }
}

void test_base::skipped(const test_skip_exception& e) {
    skipped(e.what());
}

void test_base::skipped(const std::string& reason) {
    if (reason.empty()) {
        detail::message_stream("SKIP");
    } else {
        detail::message_stream("SKIP") << "(" << reason << ")";
    }
    m_state = SKIPPED;
    skipped_tests.insert(::testing::UnitTest::
                         GetInstance()->current_test_info());
}

void test_base::init() {
}

void test_base::cleanup() {
}

bool test_base::barrier() {
    if (num_threads() <= 1) {
        return true;
    }

    int ret = pthread_barrier_wait(&m_barrier);
    if (ret == 0) {
        return false;
    } else if (ret == PTHREAD_BARRIER_SERIAL_THREAD) {
        return true;
    } else {
        UCS_TEST_ABORT("pthread_barrier_wait() failed");
    }
}

void test_base::test_skip(const std::string& reason) {
    if (m_state == NEW) {
        skipped(reason); // Do not throw exception from the constructor
    } else if (m_state != SKIPPED) {
        throw test_skip_exception(reason);
    }
}

static void clear_dontcopy_regions_vma_cb(ucs_sys_vma_info_t *info, void *ctx) {
    int ret;

    if (info->flags & UCS_SYS_VMA_FLAG_DONTCOPY) {
        ret = madvise((void*)info->start, info->end - info->start, MADV_DOFORK);
        if (ret != 0) {
            UCS_TEST_MESSAGE << "madvise(DOFORK) failed, errno: " << errno
                             << std::hex << " 0x" << info->start
                             << "-0x" << info->end;
        }
    }
}

clear_dontcopy_regions::clear_dontcopy_regions() {
    ucs_sys_iterate_vm(NULL, SIZE_MAX, clear_dontcopy_regions_vma_cb, NULL);
}

}
