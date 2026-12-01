# Flatpak example

`org.example.AiOcr.yml` builds [`../ocr-gio.c`](../ocr-gio.c) into a
Flatpak that may talk to `org.enzimos.AI1`. Without
`--talk-name=org.enzimos.AI1` the sandbox's bus proxy hides the service and
calls fail with `org.freedesktop.DBus.Error.ServiceUnknown`.

The broker identifies the app from the `.flatpak-info` that Flatpak mounts
into the bus proxy, never from anything the app says, and asks the user
before each request. `parent_window` (`wayland:HANDLE` from xdg-foreign)
places the prompt over the app's window.
