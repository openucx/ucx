/*
 * Copyright (C) Devin Huang, 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCS_SYS_PIDFD_DEF_H
#define UCS_SYS_PIDFD_DEF_H

#if defined(__linux__)
#  include <sys/syscall.h>

#  if defined(SYS_pidfd_open)
#    define UCS_SYS_PIDFD_OPEN SYS_pidfd_open
#  elif defined(__NR_pidfd_open)
#    define UCS_SYS_PIDFD_OPEN __NR_pidfd_open
#  endif

#  if defined(SYS_pidfd_getfd)
#    define UCS_SYS_PIDFD_GETFD SYS_pidfd_getfd
#  elif defined(__NR_pidfd_getfd)
#    define UCS_SYS_PIDFD_GETFD __NR_pidfd_getfd
#  endif

/* Old headers can omit these numbers even when the kernel supports pidfd.
 * Only supply the Linux UAPI numbers for the x86-64 and AArch64 LP64 ABIs. */
#  if defined(__LP64__) && (defined(__x86_64__) || defined(__aarch64__))
#    ifndef UCS_SYS_PIDFD_OPEN
#      define UCS_SYS_PIDFD_OPEN 434
#    endif
#    ifndef UCS_SYS_PIDFD_GETFD
#      define UCS_SYS_PIDFD_GETFD 438
#    endif
#  endif
#endif

#if defined(UCS_SYS_PIDFD_OPEN) && defined(UCS_SYS_PIDFD_GETFD)
#  define UCS_SYS_HAVE_PIDFD 1
#else
#  define UCS_SYS_HAVE_PIDFD 0
#endif

#endif
