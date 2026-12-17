#
# Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#

AC_DEFUN([UCX_CHECK_MUSA],[
    AS_IF([test "x$musa_checked" != "xyes"], [
        AC_ARG_WITH([musa],
                    [AS_HELP_STRING([--with-musa=(DIR)],
                                    [Enable MUSA support (default is guess).])],
                    [],
                    [with_musa=guess])

        musa_happy=no
        AS_IF([test "x$with_musa" != "xno"], [
            AS_CASE(["x$with_musa"],
                    [xyes|xguess], [musa_root=/usr/local/musa],
                    [musa_root="$with_musa"])
            MUSA_CPPFLAGS="-I$musa_root/include"
            MUSA_LDFLAGS="-L$musa_root/lib -L$musa_root/lib64"

            save_CPPFLAGS="$CPPFLAGS"
            save_LDFLAGS="$LDFLAGS"

            CPPFLAGS="$MUSA_CPPFLAGS $CPPFLAGS"
            LDFLAGS="$MUSA_LDFLAGS $LDFLAGS"
            AC_CHECK_HEADER([musa_runtime_api.h],
                            [AC_CHECK_LIB([musart], [musaGetDeviceCount],
                                          [AC_CHECK_LIB([musart],
                                              [musaDeviceGetPCIBusId],
                                              [musa_happy=yes])])])

            CPPFLAGS="$save_CPPFLAGS"
            LDFLAGS="$save_LDFLAGS"

            AS_IF([test "x$musa_happy" = "xyes"], [
                AC_DEFINE([HAVE_MUSA], [1], [Enable MUSA support])
                AC_SUBST([MUSA_CPPFLAGS])
                AC_SUBST([MUSA_LDFLAGS])
                AC_SUBST([MUSA_LIBS], [-lmusart])
            ], [
                AS_IF([test "x$with_musa" != "xguess"], [
                    AC_MSG_ERROR([MUSA support requested but MUSA runtime was not found])
                ], [
                    AC_MSG_WARN([MUSA runtime not found])
                ])
            ])
        ])

        musa_checked=yes
        AM_CONDITIONAL([HAVE_MUSA], [test "x$musa_happy" = "xyes"])
    ])
])
