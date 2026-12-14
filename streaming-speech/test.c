#define WORKER_TEST
#define main streaming_worker_main
#include "worker.c"
#undef main
#include <time.h>

static int non_reading_client_does_not_hold_the_decoder_lock(void) {
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) return 10;
    int size = 4096;
    setsockopt(sockets[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size));
    unsigned char fill[4096] = {0};
    ssize_t count;
    while ((count = send(sockets[0], fill, sizeof(fill), MSG_DONTWAIT)) > 0 ||
           (count < 0 && errno == EINTR)) {}
    if (count >= 0 || errno != EAGAIN) return 11;
    pthread_mutex_lock(&decoder_lock);
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    int result = send_event(sockets[0], "partial", "blocked client");
    clock_gettime(CLOCK_MONOTONIC, &end);
    pthread_mutex_unlock(&decoder_lock);
    double elapsed = (double)(end.tv_sec - start.tv_sec) +
                     (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
    if (result >= 0 || elapsed > 0.1) return 12;
    int next = send_event(sockets[1], "partial", "next client");
    close(sockets[0]);
    close(sockets[1]);
    return next < 0 ? 13 : 0;
}

int main(void) {
    const size_t samples = FRAME * 3 + 37;
    unsigned char *pcm = calloc(samples, sizeof(int16_t));
    if (!pcm) return 3;
    memset(test_offsets, 0xff, sizeof(test_offsets));
    test_samples = 0;
    if (feed_pcm(pcm, samples * sizeof(int16_t), NULL, 0, -1, NULL) != 0) return 4;
    if (test_samples != samples) return 1;
    for (size_t offset = 0, frame = 0; offset < samples * sizeof(int16_t); ++frame, offset += sizeof(int16_t[FRAME])) {
        if (test_offsets[frame] != offset) return 2;
    }
    free(pcm);
    return non_reading_client_does_not_hold_the_decoder_lock();
}
