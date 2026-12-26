// Who sent a signal (B-605). macOS delivers the sender in siginfo_t; Python's signal module hides it. This installs a
// SA_SIGINFO handler that writes one line about the sender and then runs whatever handler was there before.
// Only calls that are safe in a signal handler (write, open, sysctl) are used; arguments and environments are never
// read: a command line can hold a key.
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static char log_path[1024];
static struct sigaction previous[NSIG];

static size_t put_text(char *out, size_t at, size_t cap, const char *text) {
    while (*text && at + 1 < cap) out[at++] = *text++;
    return at;
}

static size_t put_number(char *out, size_t at, size_t cap, long long value) {
    char digits[24];
    int n = 0;
    if (value < 0) {
        at = put_text(out, at, cap, "-");
        value = -value;
    }
    do {
        digits[n++] = (char)('0' + value % 10);
        value /= 10;
    } while (value && n < 23);
    while (n && at + 1 < cap) out[at++] = digits[--n];
    return at;
}

// the program name (at most 16 characters, no arguments) and the parent of ``pid``; 0 when it is gone already
static int process_of(pid_t pid, char *name, size_t cap, pid_t *parent) {
    struct kinfo_proc info;
    size_t size = sizeof info;
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    if (sysctl(mib, 4, &info, &size, NULL, 0) != 0 || size == 0) return 0;
    size_t n = put_text(name, 0, cap, info.kp_proc.p_comm);
    name[n] = 0;
    *parent = info.kp_eproc.e_ppid;
    return 1;
}

static void record(int signo, const siginfo_t *info) {
    int saved = errno;
    char line[512], name[32];
    size_t at = 0, cap = sizeof line;
    pid_t sender = info ? info->si_pid : 0, parent = 0;
    at = put_text(line, at, cap, "time=");
    at = put_number(line, at, cap, (long long)time(NULL));
    at = put_text(line, at, cap, " pid=");
    at = put_number(line, at, cap, getpid());
    at = put_text(line, at, cap, " signal=");
    at = put_number(line, at, cap, signo);
    at = put_text(line, at, cap, " sender=");
    at = put_number(line, at, cap, sender);
    at = put_text(line, at, cap, " uid=");
    at = put_number(line, at, cap, info ? (long long)info->si_uid : -1);
    // the sender and its parents, up to launchd
    for (int depth = 0; depth < 4 && sender > 1; depth++) {
        if (!process_of(sender, name, sizeof name, &parent)) {
            at = put_text(line, at, cap, " (gone)");
            break;
        }
        at = put_text(line, at, cap, depth ? " <- " : " ");
        at = put_number(line, at, cap, sender);
        at = put_text(line, at, cap, ":");
        at = put_text(line, at, cap, name);
        sender = parent;
    }
    at = put_text(line, at, cap, "\n");
    int fd = open(log_path, O_WRONLY | O_APPEND | O_CREAT, 0600);
    if (fd >= 0) {
        ssize_t written = write(fd, line, at);
        (void)written;
        close(fd);
    }
    errno = saved;
}

static void handler(int signo, siginfo_t *info, void *context) {
    record(signo, info);
    struct sigaction *old = &previous[signo];
    if (old->sa_flags & SA_SIGINFO) {
        if (old->sa_sigaction) old->sa_sigaction(signo, info, context);
    } else if (old->sa_handler == SIG_DFL) {
        signal(signo, SIG_DFL);  // die as the process would have
        raise(signo);
    } else if (old->sa_handler != SIG_IGN) {
        old->sa_handler(signo);
    }
}

// 0 on success. Call after the program's own handlers are installed: they are chained, not replaced.
int yunshu_watch_signal(int signo, const char *path) {
    if (signo <= 0 || signo >= NSIG || strlen(path) >= sizeof log_path) return -1;
    strcpy(log_path, path);
    struct sigaction action, old;
    memset(&action, 0, sizeof action);
    action.sa_sigaction = handler;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(signo, NULL, &old) != 0) return -1;
    if ((old.sa_flags & SA_SIGINFO) && old.sa_sigaction == handler) return 0;
    previous[signo] = old;
    return sigaction(signo, &action, NULL);
}
