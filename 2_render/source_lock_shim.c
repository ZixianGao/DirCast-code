#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

__attribute__((constructor)) static void shim_loaded(void) {
    const char msg[] = "[source_lock_shim] loaded\\n";
    write(2, msg, sizeof(msg) - 1);
}

static int is_source_engine_lock(int fd) {
    char proc[64], path[512];
    snprintf(proc, sizeof(proc), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(proc, path, sizeof(path) - 1);
    if (n < 0) return 0;
    path[n] = '\0';
    return strstr(path, "/tmp/source_engine_") != NULL && strstr(path, ".lock") != NULL;
}

int fcntl(int fd, int cmd, ...) {
    static int (*real_fcntl)(int, int, ...) = NULL;
    if (!real_fcntl) real_fcntl = dlsym(RTLD_NEXT, "fcntl");
    va_list ap;
    va_start(ap, cmd);
    long arg = 0;
    if (cmd != F_GETFD && cmd != F_GETFL && cmd != F_GETOWN) arg = va_arg(ap, long);
    va_end(ap);
    if ((cmd == F_SETLK || cmd == F_SETLKW) && is_source_engine_lock(fd)) return 0;
    if (cmd == F_GETFD || cmd == F_GETFL || cmd == F_GETOWN) return real_fcntl(fd, cmd);
    return real_fcntl(fd, cmd, arg);
}

/* glibc may resolve the 64-bit entry point directly on some Steam runtimes. */
int fcntl64(int fd, int cmd, ...) {
    static int (*real_fcntl64)(int, int, ...) = NULL;
    if (!real_fcntl64) real_fcntl64 = dlsym(RTLD_NEXT, "fcntl64");
    va_list ap;
    va_start(ap, cmd);
    long arg = 0;
    if (cmd != F_GETFD && cmd != F_GETFL && cmd != F_GETOWN) arg = va_arg(ap, long);
    va_end(ap);
    if ((cmd == F_SETLK || cmd == F_SETLKW) && is_source_engine_lock(fd)) return 0;
    if (cmd == F_GETFD || cmd == F_GETFL || cmd == F_GETOWN) return real_fcntl64(fd, cmd);
    return real_fcntl64(fd, cmd, arg);
}

int flock(int fd, int operation) {
    static int (*real_flock)(int, int) = NULL;
    if (!real_flock) real_flock = dlsym(RTLD_NEXT, "flock");
    if (is_source_engine_lock(fd)) return 0;
    return real_flock(fd, operation);
}
