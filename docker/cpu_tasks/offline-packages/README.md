# offline-packages

This directory is empty on purpose, and every build copies it.

`tasr26.Dockerfile` installs `g++` and `make` from a package mirror, which is what the build
command in its header does and what anybody rebuilding the image should use. It also carries a
second path, `--build-arg OFFLINE=1`, which installs those from this directory instead and runs no
apt at all. Docker cannot make a `COPY` conditional, so the directory has to exist for both paths;
the Dockerfile removes it again in the same `RUN`, and neither path ships it in the image.

The offline path covers apt only. numpy and networkx still come from pip over the network on both
paths, because the fault that was measured is in apt's archive fetch and what pip does through that
proxy has not been measured -- asking for wheels here would be fixing something nobody has seen.

Use the offline path only where the networked one cannot work. One deployment's proxy could not
deliver this image's archives: a large archive fetch failed, apt retried it, and the retry drove
the builder past a 3 GiB memory cap -- three times, on a different package each time. Fetching each
archive separately, with a byte cap and apt's own hash, is what that deployment does instead.

To fill it, on the machine that will build:

    apt-get install -d --print-uris -y --no-install-recommends g++ make

gives a URL, filename, size and hash per archive. Fetch each one, verify its hash against what apt
declared, and put the `.deb` files here. The build refuses if it finds none, rather than produce an
image without a compiler. Do not commit the archives: they are a property of one machine's apt
state, not of this repository, and `.gitignore` keeps everything here but this README out.
