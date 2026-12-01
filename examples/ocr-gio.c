// SPDX-License-Identifier: MIT
// Recognize text in an image with org.enzimos.AI1 using GIO.
//
//   cc -o ocr-gio ocr-gio.c $(pkg-config --cflags --libs gio-unix-2.0)
//   ./ocr-gio scan.png
//
// The image goes to the service as a sealed memfd. The program subscribes
// to the request's predicted path before calling, so no signal is missed,
// and prints the recognized text or the error name.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <gio/gio.h>
#include <gio/gunixfdlist.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define BUS_NAME "org.enzimos.AI1"
#define OBJECT "/org/enzimos/AI1"
#define TOKEN "ocr_gio"

static GMainLoop *loop;
static int status = 1;

static int sealed_memfd(const char *path) {
  gchar *data = NULL;
  gsize len = 0;
  GError *error = NULL;
  if (!g_file_get_contents(path, &data, &len, &error)) {
    fprintf(stderr, "%s\n", error->message);
    g_error_free(error);
    return -1;
  }
  int fd = memfd_create("image", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  gsize done = 0;
  while (fd >= 0 && done < len) {
    ssize_t n = write(fd, data + done, len - done);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      close(fd);
      fd = -1;
      break;
    }
    done += (gsize)n;
  }
  g_free(data);
  if (fd >= 0 &&
      fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL) < 0) {
    close(fd);
    fd = -1;
  }
  return fd;
}

static void print_result(guint32 code, GVariant *results) {
  if (code == 0) {
    const gchar *text = NULL;
    if (g_variant_lookup(results, "text", "&s", &text))
      printf("%s\n", text);
    status = 0;
  } else if (code == 1) {
    fprintf(stderr, "cancelled\n");
  } else {
    const gchar *name = "Internal", *message = "";
    g_variant_lookup(results, "error", "&s", &name);
    g_variant_lookup(results, "message", "&s", &message);
    fprintf(stderr, "org.enzimos.AI1.Error.%s: %s\n", name, message);
  }
}

static void on_signal(GDBusConnection *bus, const gchar *sender, const gchar *path,
                      const gchar *iface, const gchar *signal, GVariant *params,
                      gpointer user_data) {
  (void)bus, (void)sender, (void)path, (void)iface, (void)user_data;
  if (g_strcmp0(signal, "Progress") == 0) {
    const gchar *phase;
    gdouble fraction;
    g_variant_get(params, "(&sd)", &phase, &fraction);
    fprintf(stderr, "%s\n", phase);
  } else if (g_strcmp0(signal, "Response") == 0) {
    guint32 code;
    GVariant *results;
    g_variant_get(params, "(u@a{sv})", &code, &results);
    print_result(code, results);
    g_variant_unref(results);
    g_main_loop_quit(loop);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s IMAGE\n", argv[0]);
    return 2;
  }
  GError *error = NULL;
  GDBusConnection *bus = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, &error);
  if (!bus) {
    fprintf(stderr, "%s\n", error->message);
    return 1;
  }
  int fd = sealed_memfd(argv[1]);
  if (fd < 0) {
    fprintf(stderr, "could not read %s\n", argv[1]);
    return 1;
  }

  // The predicted request path: our unique name without ':' and '.' -> '_'.
  gchar *sender = g_strdup(g_dbus_connection_get_unique_name(bus) + 1);
  g_strdelimit(sender, ".", '_');
  gchar *predicted = g_strdup_printf("%s/request/%s/%s", OBJECT, sender, TOKEN);
  g_dbus_connection_signal_subscribe(bus, BUS_NAME, "org.enzimos.AI1.Request", NULL,
                                     predicted, NULL, G_DBUS_SIGNAL_FLAGS_NONE, on_signal,
                                     NULL, NULL);

  GUnixFDList *fds = g_unix_fd_list_new_from_array(&fd, 1);  // takes ownership
  GVariantBuilder options;
  g_variant_builder_init(&options, G_VARIANT_TYPE_VARDICT);
  g_variant_builder_add(&options, "{sv}", "handle_token", g_variant_new_string(TOKEN));
  GVariant *reply = g_dbus_connection_call_with_unix_fd_list_sync(
      bus, BUS_NAME, OBJECT, "org.enzimos.AI1.OCR", "Recognize",
      g_variant_new("(ha{sv})", 0, &options), G_VARIANT_TYPE("(o)"),
      G_DBUS_CALL_FLAGS_NONE, -1, fds, NULL, NULL, &error);
  g_object_unref(fds);
  if (!reply) {
    // Refused up front: org.enzimos.AI1.Error.* (unknown option, quota, ...).
    gchar *remote = g_dbus_error_get_remote_error(error);
    fprintf(stderr, "%s: %s\n", remote ? remote : "error", error->message);
    g_free(remote);
    return 1;
  }
  const gchar *path;
  g_variant_get(reply, "(&o)", &path);
  if (g_strcmp0(path, predicted) != 0)
    fprintf(stderr, "unexpected request path %s\n", path);

  loop = g_main_loop_new(NULL, FALSE);
  g_main_loop_run(loop);
  g_variant_unref(reply);
  g_free(predicted);
  g_free(sender);
  g_object_unref(bus);
  return status;
}
