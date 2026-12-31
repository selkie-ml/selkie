#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

namespace selkie_ane {
inline bool validIdentifier(const char *name) noexcept {
    if (!name) return false;
    bool digit = false;
    for (; *name; ++name) {
        if (*name == '_' && digit) digit = false;
        else if (std::strchr("0123456789abcdefABCDEF", *name)) digit = true;
        else return false;
    }
    return digit;
}

// BEGIN POSIX WIPE
inline bool sameEntry(const struct stat &a, const struct stat &b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && b.st_uid == getuid();
}

[[nodiscard]] inline int wipeRegularFileAndUnlink(
    const char *path, size_t *wipedFiles, size_t *wipedBytes,
    int parent = AT_FDCWD, const struct stat *expected = nullptr) noexcept {
    struct stat before{};
    if (fstatat(parent, path, &before, AT_SYMLINK_NOFOLLOW) != 0)
        return !expected && errno == ENOENT ? 0 : errno;
    if (!S_ISREG(before.st_mode) || before.st_nlink != 1 || before.st_uid != getuid()
        || (expected && !sameEntry(*expected, before))) return EINVAL;
    const int fd = openat(parent, path, O_RDWR | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno;
    auto finish = [fd](int status) {
        if (close(fd) != 0 && !status) return errno ? errno : EIO;
        return status;
    };
    struct stat st{};
    if (fstat(fd, &st) != 0) return finish(errno ? errno : EIO);
    if (!sameEntry(before, st) || st.st_nlink != 1) return finish(EINVAL);
    uint8_t block[4096]{};
    for (off_t offset = 0; offset < st.st_size;) {
        const off_t left = st.st_size - offset;
        const size_t n = left < off_t(sizeof block) ? size_t(left) : sizeof block;
        const ssize_t written = pwrite(fd, block, n, offset);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return finish(written < 0 && errno ? errno : EIO);
        offset += written;
    }
    while (fsync(fd) != 0) {
        if (errno != EINTR) return finish(errno ? errno : EIO);
    }
    volatile uint8_t diff = 0;
    for (off_t offset = 0; offset < st.st_size;) {
        const off_t left = st.st_size - offset;
        const size_t n = left < off_t(sizeof block) ? size_t(left) : sizeof block;
        const ssize_t got = pread(fd, block, n, offset);
        if (got < 0 && errno == EINTR) continue;
        if (got != ssize_t(n)) return finish(got < 0 && errno ? errno : EIO);
        for (size_t i = 0; i < n; ++i) diff = uint8_t(diff | block[i]);
        offset += got;
    }
    struct stat after{};
    if (diff || fstatat(parent, path, &after, AT_SYMLINK_NOFOLLOW) ||
        !sameEntry(st, after) || st.st_size != after.st_size || after.st_nlink != 1)
        return finish(EIO);
    if ((parent == AT_FDCWD ? unlink(path) : unlinkat(parent, path, 0)) != 0) return finish(errno);
    if (int status = finish(0)) return status;
    if (wipedFiles) ++*wipedFiles;
    if (wipedBytes) *wipedBytes += size_t(st.st_size);
    return 0;
}

[[nodiscard]] inline int wipeDirectoryContentsAndRemove(
    const char *dirPath, size_t *wipedFiles, size_t *wipedBytes,
    const struct stat *expected = nullptr, int parent = AT_FDCWD, bool strict = false) noexcept {
    struct stat before{};
    if (fstatat(parent, dirPath, &before, AT_SYMLINK_NOFOLLOW) != 0)
        return !expected && errno == ENOENT ? 0 : errno;
    if (!S_ISDIR(before.st_mode) || before.st_uid != getuid() ||
        (expected && !sameEntry(*expected, before))) return EINVAL;
    int fd = openat(parent, dirPath, O_DIRECTORY | O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return errno;
    DIR *dir = fdopendir(fd);
    if (!dir) { int rc = errno; close(fd); return rc; }
    int first = 0;
    struct stat opened{};
    if (fstat(dirfd(dir), &opened) != 0) first = errno ? errno : EIO;
    else if (!sameEntry(before, opened)) first = EIO;
    if (first) {
        closedir(dir);
        return first;
    }
    auto record = [&](int status) {
        if (!first) first = status;
    };
    while (true) {
        errno = 0;
        dirent *entry = readdir(dir);
        if (!entry) {
            record(errno);
            break;
        }
        const char *name = entry->d_name;
        if (!std::strcmp(name, ".") || !std::strcmp(name, "..")) continue;
        struct stat st{};
        if (fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            record(errno);
        } else if (S_ISLNK(st.st_mode) && !strict) {
            if (unlinkat(fd, name, 0)) record(errno);
        } else if (S_ISDIR(st.st_mode) && st.st_dev == opened.st_dev) {
            record(wipeDirectoryContentsAndRemove(name, wipedFiles, wipedBytes, &st, fd, strict));
        } else if (S_ISREG(st.st_mode)) {
            record(wipeRegularFileAndUnlink(name, wipedFiles, wipedBytes, fd, &st));
        } else {
            record(EINVAL);
        }
    }
    struct stat after{};
    if (fstatat(parent, dirPath, &after, AT_SYMLINK_NOFOLLOW) || !sameEntry(opened, after))
        record(EIO);
    if (!first && unlinkat(parent, dirPath, AT_REMOVEDIR)) record(errno);
    if (closedir(dir) != 0) record(errno ? errno : EIO);
    return first;
}
// END POSIX WIPE
} // namespace selkie_ane
