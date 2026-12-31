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
// BEGIN POSIX WIPE
[[nodiscard]] inline int wipeRegularFileAndUnlink(
    const char *path, size_t *wipedFiles, size_t *wipedBytes) noexcept {
    const int fd = ::open(path, O_RDWR | O_NOFOLLOW);
    if (fd < 0) return errno == ENOENT ? 0 : (errno ? errno : EIO);
    auto finish = [fd](int status) {
        if (close(fd) != 0 && !status) return errno ? errno : EIO;
        return status;
    };
    struct stat st{};
    if (fstat(fd, &st) != 0) return finish(errno ? errno : EIO);
    if (!S_ISREG(st.st_mode)) return finish(EINVAL);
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
    if (int status = finish(diff ? EIO : 0)) return status;
    if (unlink(path) != 0 && errno != ENOENT) return errno ? errno : EIO;
    if (wipedFiles) ++*wipedFiles;
    if (wipedBytes) *wipedBytes += size_t(st.st_size);
    return 0;
}

[[nodiscard]] inline int wipeDirectoryContentsAndRemove(
    const char *dirPath, size_t *wipedFiles, size_t *wipedBytes) noexcept {
    struct stat before{};
    if (lstat(dirPath, &before) != 0) return errno == ENOENT ? 0 : (errno ? errno : EIO);
    if (S_ISLNK(before.st_mode)) {
        if (unlink(dirPath) != 0 && errno != ENOENT) return errno ? errno : EIO;
        return 0;
    }
    if (!S_ISDIR(before.st_mode)) return EINVAL;
    DIR *dir = opendir(dirPath);
    if (!dir) return errno == ENOENT ? 0 : (errno ? errno : EIO);
    int first = 0;
    struct stat opened{};
    if (fstat(dirfd(dir), &opened) != 0) first = errno ? errno : EIO;
    else if (before.st_dev != opened.st_dev || before.st_ino != opened.st_ino) first = EIO;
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
        char path[PATH_MAX];
        const int len = std::snprintf(path, sizeof path, "%s/%s", dirPath, name);
        if (len < 0 || size_t(len) >= sizeof path) {
            record(ENAMETOOLONG);
            continue;
        }
        struct stat st{};
        if (lstat(path, &st) != 0) {
            if (errno != ENOENT) record(errno ? errno : EIO);
        } else if (S_ISLNK(st.st_mode)) {
            if (unlink(path) != 0 && errno != ENOENT) record(errno ? errno : EIO);
        } else if (S_ISDIR(st.st_mode)) {
            record(wipeDirectoryContentsAndRemove(path, wipedFiles, wipedBytes));
        } else if (S_ISREG(st.st_mode)) {
            record(wipeRegularFileAndUnlink(path, wipedFiles, wipedBytes));
        } else {
            record(EINVAL);
        }
    }
    if (closedir(dir) != 0) record(errno ? errno : EIO);
    if (rmdir(dirPath) != 0 && errno != ENOENT) record(errno ? errno : EIO);
    return first;
}
// END POSIX WIPE
} // namespace selkie_ane
